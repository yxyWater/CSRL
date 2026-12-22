#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段1 MetaSRM 四卡 NPU DDP 训练。

默认保留 ProtoNet 全局原型路径；``dual`` 启用 layer3 Pyramid Grid
image-to-class 密集分支。四卡示例：

    torchrun --nproc_per_node=4 train_stage1_ddp.py \
        --data_root ../data/external_ocular_lesions --out_dir ../runs/stage1 --model_variant dual
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import models, transforms

from episode_feature_cache import EpisodeFeatureCache


def set_seed(seed, rank=0):
    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_distributed():
    """初始化 torchrun 环境；多进程 NPU 固定使用 HCCL。"""
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:
        if world_size > 1:
            raise RuntimeError("NPU DDP 需要安装 torch_npu") from exc

    if world_size > 1:
        torch.npu.set_device(local_rank)
        dist.init_process_group(backend="hccl", init_method="env://")
        device = torch.device(f"npu:{local_rank}")
    elif hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.set_device(local_rank)
        device = torch.device(f"npu:{local_rank}")
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, local_rank, world_size, device


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


class MetaSRM(nn.Module):
    """阶段1：ResNet 全局原型 + Pyramid Grid image-to-class 双分支。"""

    def __init__(self, arch="resnet18", pretrained=True, model_variant="proto",
                 grid_sizes=(1, 2, 3), fusion_init=0.5):
        super().__init__()
        if model_variant not in {"proto", "dual"}:
            raise ValueError(f"未知 model_variant: {model_variant}")
        if not grid_sizes or any(int(g) < 1 for g in grid_sizes):
            raise ValueError("grid_sizes 必须是非空正整数序列")
        if not 0.0 < fusion_init < 1.0:
            raise ValueError("fusion_init 必须位于 (0, 1)")
        if arch == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
        elif arch == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet34(weights=weights)
        else:
            raise ValueError(f"未知 arch: {arch}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2)
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.model_variant = model_variant
        self.grid_sizes = tuple(int(g) for g in grid_sizes)
        self.fusion_logit = nn.Parameter(
            torch.tensor(math.log(fusion_init / (1.0 - fusion_init))))
        self.scale = nn.Parameter(torch.tensor(10.0))

    def encode_maps(self, x):
        x = self.stem(x)
        dense_map = self.layer3(x)
        global_map = self.layer4(dense_map)
        return dense_map, global_map

    def encode(self, x):
        return F.adaptive_avg_pool2d(self.encode_maps(x)[1], 1).flatten(1)

    def pyramid_tokens(self, fmap):
        tokens = []
        for grid in self.grid_sizes:
            pooled = F.adaptive_avg_pool2d(fmap, (grid, grid))
            tokens.append(pooled.flatten(2).transpose(1, 2))
        return torch.cat(tokens, dim=1)

    @staticmethod
    def dense_image_to_class(query_tokens, support_tokens, n_way, k_shot):
        """每个 query 局部块匹配同类全部 support 图的所有局部块。"""
        query_tokens = F.normalize(query_tokens, dim=-1)
        support_tokens = F.normalize(support_tokens, dim=-1)
        local_count, channels = support_tokens.shape[1:]
        class_tokens = support_tokens.view(n_way, k_shot * local_count, channels)
        relation = torch.einsum("qlc,nmc->qnlm", query_tokens, class_tokens)
        return relation.max(dim=-1).values.mean(dim=-1)

    def forward(self, support, query, n_way, k_shot):
        if support.size(0) != n_way * k_shot:
            raise ValueError("support 数量必须等于 n_way * k_shot")
        return self.score_maps(self.encode_maps(support), self.encode_maps(query), n_way, k_shot)

    def score_maps(self, support_maps, query_maps, n_way, k_shot):
        fs_dense, fs_global = support_maps
        fq_dense, fq_global = query_maps
        fs = F.adaptive_avg_pool2d(fs_global, 1).flatten(1)
        fq = F.adaptive_avg_pool2d(fq_global, 1).flatten(1)
        channels = fs.size(1)
        proto = fs.view(n_way, k_shot, channels).mean(1)
        global_score = torch.mm(F.normalize(fq, dim=1), F.normalize(proto, dim=1).t())
        if self.model_variant == "proto":
            return global_score * self.scale
        support_tokens = self.pyramid_tokens(fs_dense)
        query_tokens = self.pyramid_tokens(fq_dense)
        dense_score = self.dense_image_to_class(
            query_tokens, support_tokens, n_way, k_shot)
        dense_weight = torch.sigmoid(self.fusion_logit)
        return ((1.0 - dense_weight) * global_score +
                dense_weight * dense_score) * self.scale


TF_NORM = transforms.Normalize([0.485, 0.456, 0.406],
                               [0.229, 0.224, 0.225])


class EpisodeBank:
    """启动时缓存 split 中的全部图像 tensor。"""

    def __init__(self, root, split, rank=0):
        self.cls2tensor = {}
        base_tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), TF_NORM])
        split_dir = Path(root) / split
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            images = sorted(
                path for path in class_dir.iterdir()
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                and not path.name.startswith("._"))
            if images:
                tensors = [base_tf(Image.open(path).convert("RGB"))
                           for path in images]
                self.cls2tensor[class_dir.name] = torch.stack(tensors)
        self.classes = sorted(self.cls2tensor)
        if rank == 0:
            count = sum(value.size(0) for value in self.cls2tensor.values())
            print(f"[data] {split}: {len(self.classes)}类 {count}图 (cached tensor)",
                  flush=True)

    def sample(self, n_way, k_shot, n_query, strict=False, rng=None,
               generator=None):
        rng = rng or random
        chosen = rng.sample(self.classes, n_way)
        supports, queries, labels = [], [], []
        for label, class_name in enumerate(chosen):
            pool = self.cls2tensor[class_name]
            count = pool.size(0)
            need = k_shot + n_query
            if strict and count < need:
                raise ValueError(f"类别 {class_name} 需要 {need} 张，但仅有 {count} 张")
            indices = (torch.randperm(count, generator=generator)[:need]
                       if count >= need else
                       torch.randint(0, count, (need,), generator=generator))
            picked = pool[indices]
            supports.append(picked[:k_shot])
            queries.append(picked[k_shot:])
            labels += [label] * n_query
        return (torch.cat(supports, 0), torch.cat(queries, 0),
                torch.tensor(labels, dtype=torch.long))


def npu_augment(x):
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    return x


@torch.no_grad()
def evaluate(model, bank, device, n_way, k_shot, n_query, n_ep, rank,
             world_size, seed=20000, strict=True):
    """各 rank 分摊 episode，并通过 HCCL 汇总逐 episode 准确率。"""
    model.eval()
    raw_model = model.module if isinstance(model, DDP) else model
    local_count = (n_ep + world_size - 1) // world_size
    rng = random.Random(seed + rank)
    generator = torch.Generator().manual_seed(seed + rank)
    cache = EpisodeFeatureCache.for_evaluation(
        bank, device, raw_model.encode_maps, n_way, k_shot, n_query, world_size, n_ep)
    accs = []
    for episode in range(local_count):
        sample_bank = cache.index_bank if cache is not None else bank
        support, query, labels = sample_bank.sample(
            n_way, k_shot, n_query, strict, rng, generator)
        labels = labels.to(device)
        if cache is None:
            logits = raw_model(support.to(device), query.to(device), n_way, k_shot)
        else:
            logits, valid = cache.score(raw_model, support, query, n_way, k_shot, verify=episode < 3)
            if not valid:
                cache = None
        accs.append((logits.argmax(1) == labels).float().mean())
    local_values = torch.stack(accs).to(device=device, dtype=torch.float32)
    if world_size > 1:
        gathered = [torch.zeros_like(local_values) for _ in range(world_size)]
        dist.all_gather(gathered, local_values)
        values = torch.cat(gathered).cpu().tolist()[:n_ep]
    else:
        values = local_values.cpu().tolist()
    mean = float(np.mean(values))
    ci = 1.96 * float(np.std(values)) / math.sqrt(max(1, len(values)))
    return mean, ci


def checkpoint_payload(raw_model, optimizer, scheduler, epoch, best, args):
    return {
        "model": raw_model.state_dict(),
        "opt": optimizer.state_dict(),
        "sched": scheduler.state_dict(),
        "epoch": epoch,
        "best": best,
        "fusion_weight": float(torch.sigmoid(raw_model.fusion_logit).detach().cpu()),
        "args": vars(args),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34"])
    parser.add_argument("--n_way", type=int, default=3)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--n_query", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--episode_batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--backbone_mult", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--eval_ep", type=int, default=600)
    parser.add_argument("--final_ep", type=int, default=2000)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--model_variant", choices=["proto", "dual"], default="proto")
    parser.add_argument("--grid_sizes", default="1,2,3")
    parser.add_argument("--fusion_init", type=float, default=0.5)
    parser.add_argument("--strict_sampling", action="store_true")
    parser.add_argument("--eval_seed", type=int, default=10000)
    parser.add_argument("--test_seed", type=int, default=20000)
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_distributed()
    set_seed(args.seed, rank)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[cfg] {args.arch} variant={args.model_variant} "
              f"{args.n_way}way{args.k_shot}shot q{args.n_query} "
              f"world_size={world_size}", flush=True)

    train_bank = EpisodeBank(args.data_root, "base", rank)
    val_bank = EpisodeBank(args.data_root, "val", rank)
    test_bank = None if args.skip_test else EpisodeBank(args.data_root, "test", rank)
    grid_sizes = tuple(int(item) for item in args.grid_sizes.split(",") if item)
    model = MetaSRM(args.arch, pretrained=not args.no_pretrained,
                    model_variant=args.model_variant, grid_sizes=grid_sizes,
                    fusion_init=args.fusion_init).to(device)
    if args.freeze_backbone:
        backbone = list(model.stem.parameters()) + list(model.layer3.parameters()) + list(model.layer4.parameters())
        for parameter in backbone:
            parameter.requires_grad = False
        if rank == 0:
            print("[freeze] backbone frozen, only train fusion+scale", flush=True)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False,
                    find_unused_parameters=True)
    raw_model = model.module if isinstance(model, DDP) else model

    backbone_prefixes = ("stem.", "layer3.", "layer4.")
    bb_params = [p for name, p in raw_model.named_parameters()
                 if name.startswith(backbone_prefixes) and p.requires_grad]
    head_params = [p for name, p in raw_model.named_parameters()
                   if not name.startswith(backbone_prefixes) and p.requires_grad]
    groups = [{"params": head_params, "lr": args.lr}]
    if bb_params:
        groups.insert(0, {"params": bb_params, "lr": args.lr * args.backbone_mult})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    start_epoch, best = 1, -1.0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint 不存在: {resume_path}")
        state = torch.load(resume_path, map_location="cpu")
        raw_model.load_state_dict(state["model"])
        if "opt" in state:
            optimizer.load_state_dict(state["opt"])
        if "sched" in state:
            scheduler.load_state_dict(state["sched"])
        start_epoch = int(state.get("epoch", 0)) + 1
        best = float(state.get("best", -1.0))
        if rank == 0:
            print(f"[resume] epoch={start_epoch} best={best * 100:.2f}%", flush=True)

    history = []
    history_path = out_dir / "history.json"
    if rank == 0 and args.resume and history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        started = time.time()
        loss_sum = acc_sum = 0.0
        for _ in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            step_loss = step_acc = 0.0
            for _ in range(args.episode_batch):
                support, query, labels = train_bank.sample(
                    args.n_way, args.k_shot, args.n_query)
                support = npu_augment(support.to(device))
                query = npu_augment(query.to(device))
                labels = labels.to(device)
                logits = model(support, query, args.n_way, args.k_shot)
                loss = criterion(logits, labels) / args.episode_batch
                loss.backward()
                step_loss += loss.item() * args.episode_batch
                step_acc += (logits.argmax(1) == labels).float().mean().item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += step_loss / args.episode_batch
            acc_sum += step_acc / args.episode_batch
        scheduler.step()
        train_loss = loss_sum / args.steps
        train_acc = acc_sum / args.steps * 100.0
        should_evaluate = epoch % args.eval_every == 0 or epoch == args.epochs
        val_acc, val_ci = None, 0.0
        if should_evaluate:
            val_acc, val_ci = evaluate(
                model, val_bank, device, args.n_way, args.k_shot,
                args.n_query, args.eval_ep, rank, world_size,
                args.eval_seed, args.strict_sampling)
            model.train()
        if rank == 0:
            message = (f"Ep{epoch:03d}/{args.epochs} loss={train_loss:.4f} "
                       f"train={train_acc:.2f}% t={time.time() - started:.1f}s")
            if val_acc is not None:
                message += f" val={val_acc * 100:.2f}±{val_ci * 100:.2f}%"
            print(message, flush=True)
            history.append({"ep": epoch, "loss": train_loss,
                            "train": train_acc, "val": val_acc})
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            if val_acc is not None and val_acc > best:
                best = val_acc
            payload = checkpoint_payload(
                raw_model, optimizer, scheduler, epoch, best, args)
            torch.save(payload, out_dir / "last.pt")
            if val_acc is not None and val_acc == best:
                torch.save(payload, out_dir / "best.pt")
                print(f"  [best] val={best * 100:.2f}% fusion={payload['fusion_weight']:.4f}",
                      flush=True)
        if world_size > 1:
            dist.barrier()

    best_path = out_dir / "best.pt"
    if best_path.exists():
        raw_model.load_state_dict(torch.load(best_path, map_location="cpu")["model"])
    if args.skip_test:
        cleanup()
        return
    test_acc, test_ci = evaluate(
        model, test_bank, device, args.n_way, args.k_shot, args.n_query,
        args.final_ep, rank, world_size, args.test_seed, args.strict_sampling)
    if rank == 0:
        fusion_weight = float(torch.sigmoid(raw_model.fusion_logit).detach().cpu())
        print(f"FINAL test {args.n_way}way{args.k_shot}shot = "
              f"{test_acc * 100:.2f}±{test_ci * 100:.2f}% "
              f"(ep={args.final_ep}) best_val={best * 100:.2f}%", flush=True)
        (out_dir / "final.json").write_text(json.dumps({
            "test_acc": test_acc, "test_ci": test_ci, "best_val": best,
            "fusion_weight": fusion_weight, "args": vars(args)}, indent=2),
            encoding="utf-8")
    cleanup()


if __name__ == "__main__":
    main()
