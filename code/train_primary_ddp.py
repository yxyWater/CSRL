#!/usr/bin/env python3
"""NPU DDP trainer for the prototype baseline and primary relation classifier.

Examples (validation only by default):

  torchrun --nproc_per_node=4 code/train_primary_ddp.py \
    --variant relation --data_root ../data/external_ocular_lesions --out_dir ../runs/primary \
    --init_checkpoint ../runs/s1_dual_5/best.pt --fixed_episodes

Use ``--run_test`` only after validation-time choices are frozen.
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
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import transforms

from main_method import DualRelationClassifier
from episode_feature_cache import EpisodeFeatureCache


def set_seed(seed: int, rank: int = 0):
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)


def setup_distributed():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:
        if world_size > 1:
            raise RuntimeError("NPU DDP requires torch_npu") from exc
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


def episodic_augment(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    """Lightweight tensor-space augmentation suitable for NPU episodic training.

    The input is already ImageNet-normalized.  We therefore keep perturbations small:
    horizontal mirroring, a shared spatial translation, per-image contrast/brightness,
    and weak Gaussian sensor noise.  Evaluation never calls this function.
    """
    if strength <= 0:
        return x
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    max_shift = max(1, int(round(6 * strength)))
    shift_y = random.randint(-max_shift, max_shift)
    shift_x = random.randint(-max_shift, max_shift)
    x = torch.roll(x, shifts=(shift_y, shift_x), dims=(2, 3))
    batch = x.size(0)
    contrast = 1.0 + (torch.rand(batch, 1, 1, 1, device=x.device) - 0.5) * (0.20 * strength)
    brightness = (torch.rand(batch, 1, 1, 1, device=x.device) - 0.5) * (0.10 * strength)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + brightness
    if strength > 0:
        x = x + torch.randn_like(x) * (0.01 * strength)
    return x


def cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


TF_NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class EpisodeBank:
    def __init__(self, root: str, split: str, rank: int = 0):
        self.cls2tensor = {}
        transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), TF_NORM,
        ])
        split_dir = Path(root) / split
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            images = sorted(p for p in class_dir.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                            and not p.name.startswith("._"))
            if images:
                self.cls2tensor[class_dir.name] = torch.stack([
                    transform(Image.open(path).convert("RGB")) for path in images
                ])
        self.classes = sorted(self.cls2tensor)
        if rank == 0:
            total = sum(x.size(0) for x in self.cls2tensor.values())
            print(f"[data] {split}: {len(self.classes)} classes {total} images", flush=True)

    def sample(self, n_way: int, k_shot: int, n_query: int,
               strict: bool = True, episode_index: int | None = None,
               seed: int = 42):
        return sample_episode(self.cls2tensor, self.classes, n_way, k_shot, n_query,
                              strict, episode_index, seed)


def sample_episode(pools, classes, n_way, k_shot, n_query, strict=True,
                   episode_index=None, seed=42):
    if episode_index is None:
        rng, generator = random, None
    else:
        episode_seed = int(seed + episode_index * 1000003)
        rng = random.Random(episode_seed)
        generator = torch.Generator().manual_seed(episode_seed)
    chosen = rng.sample(classes, n_way)
    supports, queries, labels = [], [], []
    for label, name in enumerate(chosen):
        pool = pools[name]
        need = k_shot + n_query
        if strict and pool.size(0) < need:
            raise ValueError(f"class {name} needs {need}, only {pool.size(0)}")
        if pool.size(0) >= need:
            indices = torch.randperm(pool.size(0), generator=generator)[:need]
        else:
            indices = torch.randint(0, pool.size(0), (need,), generator=generator)
        picked = pool[indices]
        supports.append(picked[:k_shot])
        queries.append(picked[k_shot:])
        labels.extend([label] * n_query)
    return torch.cat(supports), torch.cat(queries), torch.tensor(labels)


def build_model(args):
    grids = tuple(int(x) for x in args.grid_sizes.split(",") if x)
    return DualRelationClassifier(
        arch=args.arch, pretrained=not args.no_pretrained,
        method=args.variant,
        grid_sizes=grids, dense_weight=args.dense_weight,
        bcaa_lambda=args.bcaa_lambda, local_width=args.local_width,
        attention_hidden=args.attention_hidden,
        attention_limit=args.attention_limit, agg_topk=args.agg_topk,
        agg_temperature=args.agg_temperature,
    )


def load_initial_checkpoint(module, path: str | Path, allowed_missing=("bcaa.", "srm.")):
    state = torch.load(path, map_location="cpu")
    source = state.get("model", state)
    source = {k.removeprefix("module."): v for k, v in source.items()
              if not k.removeprefix("module.").endswith("fusion_logit")}
    incompatible = module.load_state_dict(source, strict=False)
    bad = [k for k in incompatible.missing_keys
           if not any(k.startswith(prefix) for prefix in allowed_missing)]
    if bad or incompatible.unexpected_keys:
        raise RuntimeError(f"checkpoint incompatible: missing={bad}, "
                           f"unexpected={incompatible.unexpected_keys}")
    return state

def configure_trainable(model, variant: str, train_backbone: bool):
    for name, parameter in model.named_parameters():
        parameter.requires_grad = variant == "baseline" or train_backbone or name.startswith("srm.")


@torch.no_grad()
def evaluate(model, bank, device, args, rank, world_size, seed, episodes):
    model.eval()
    raw = model.module if isinstance(model, DDP) else model
    totals = torch.zeros(4, device=device, dtype=torch.float32)
    cache = None
    if not raw.episode_batch_norm:
        cache = EpisodeFeatureCache.for_evaluation(
            bank, device, raw.encode_maps, args.n_way, args.k_shot, args.n_query, world_size, episodes)
    for episode_index in range(rank, episodes, world_size):
        sample_bank = cache.index_bank if cache is not None else bank
        support, query, labels = sample_bank.sample(
            args.n_way, args.k_shot, args.n_query, True, episode_index, seed)
        labels = labels.to(device)
        if cache is None:
            logits = raw(support.to(device), query.to(device), args.n_way, args.k_shot)
        else:
            logits, valid = cache.score(raw, support, query, args.n_way, args.k_shot, verify=episode_index < 3)
            if not valid:
                cache = None
        acc = (logits.argmax(1) == labels).float().mean()
        totals[0] += acc
        totals[1] += acc.square()
        totals[2] += 1.0
        totals[3] += F.cross_entropy(logits, labels)
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    count = totals[2].clamp_min(1.0)
    mean = totals[0] / count
    variance = (totals[1] / count - mean.square()).clamp_min(0.0)
    ci = 1.96 * torch.sqrt(variance / count)
    result = {"acc": float(mean.cpu()), "ci": float(ci.cpu()),
              "loss": float((totals[3] / count).cpu())}
    return result


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["baseline", "relation"], required=True)
    p.add_argument("--data_root", required=True); p.add_argument("--out_dir", required=True)
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34"])
    p.add_argument("--n_way", type=int, default=3); p.add_argument("--k_shot", type=int, default=5)
    p.add_argument("--n_query", type=int, default=15); p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps", type=int, default=100); p.add_argument("--episode_batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4); p.add_argument("--backbone_mult", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=1e-3); p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--augment", action="store_true"); p.add_argument("--augment_strength", type=float, default=1.0)
    p.add_argument("--aux_loss_weight", type=float, default=0.0)
    p.add_argument("--eval_ep", type=int, default=1000); p.add_argument("--final_ep", type=int, default=2000)
    p.add_argument("--eval_every", type=int, default=1); p.add_argument("--patience", type=int, default=0)
    p.add_argument("--grid_sizes", default="1,2,3"); p.add_argument("--dense_weight", type=float, default=0.9)
    p.add_argument("--bcaa_lambda", type=float, default=0.01); p.add_argument("--local_width", type=int, default=8)
    p.add_argument("--attention_hidden", type=int, default=8); p.add_argument("--attention_limit", type=float, default=0.25)
    p.add_argument("--agg_topk", type=int, default=5); p.add_argument("--agg_temperature", type=float, default=0.1)
    p.add_argument("--init_checkpoint", default=""); p.add_argument("--resume", default="")
    p.add_argument("--train_backbone", action="store_true"); p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--fixed_episodes", action="store_true", default=True)
    p.add_argument("--eval_only", action="store_true"); p.add_argument("--run_test", action="store_true")
    p.add_argument("--eval_seed", type=int, default=10000); p.add_argument("--test_seed", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    return p


def main():
    args = build_parser().parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    set_seed(args.seed, rank)
    out = Path(args.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        print(f"[cfg] variant={args.variant} {args.n_way}way {args.k_shot}shot "
              f"world={world_size} init={args.init_checkpoint}", flush=True)
    train_bank = None if args.eval_only else EpisodeBank(args.data_root, "base", rank)
    val_bank = EpisodeBank(args.data_root, "val", rank)
    test_bank = EpisodeBank(args.data_root, "test", rank) if args.run_test else None
    model = build_model(args).to(device)
    if args.init_checkpoint and args.resume:
        raise ValueError("init_checkpoint and resume are mutually exclusive")
    if args.init_checkpoint:
        load_initial_checkpoint(model, args.init_checkpoint)
    configure_trainable(model, args.variant, args.train_backbone)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False,
                    find_unused_parameters=True)
    raw = model.module if isinstance(model, DDP) else model

    if args.eval_only:
        result = evaluate(model, val_bank, device, args, rank, world_size,
                          args.eval_seed, args.eval_ep)
        payload = {"best_val": result["acc"], "val": result, "args": vars(args)}
        if args.run_test:
            payload["test"] = evaluate(model, test_bank, device, args, rank, world_size,
                                       args.test_seed, args.final_ep)
        if rank == 0:
            name = "evaluation.json" if args.run_test else "val_only.json"
            (out / name).write_text(json.dumps(payload, indent=2))
            print("EVAL", json.dumps(payload), flush=True)
        cleanup(); return

    backbone_prefixes = ("stem.", "layer3.", "layer4.")
    backbone = [p for n, p in raw.named_parameters()
                if n.startswith(backbone_prefixes) and p.requires_grad]
    head = [p for n, p in raw.named_parameters()
            if not n.startswith(backbone_prefixes) and p.requires_grad]
    groups = []
    if backbone: groups.append({"params": backbone, "lr": args.lr * args.backbone_mult})
    if head: groups.append({"params": head, "lr": args.lr})
    if not groups:
        raise ValueError("no trainable parameters")
    optimizer = torch.optim.AdamW(groups, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    start, best, stale = 1, -1.0, 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        raw.load_state_dict(state["model"]); optimizer.load_state_dict(state["opt"])
        scheduler.load_state_dict(state["sched"])
        start, best = int(state["epoch"]) + 1, float(state["best"])
    history = []
    for epoch in range(start, args.epochs + 1):
        model.train(); began = time.time(); loss_sum = acc_sum = 0.0
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            for batch in range(args.episode_batch):
                episode_index = (((epoch - 1) * args.steps + step) *
                                 args.episode_batch * world_size + batch * world_size + rank)
                support, query, labels = train_bank.sample(
                    args.n_way, args.k_shot, args.n_query, True,
                    episode_index if args.fixed_episodes else None, args.seed)
                support, query = support.to(device), query.to(device)
                if args.augment:
                    support = episodic_augment(support, args.augment_strength)
                    query = episodic_augment(query, args.augment_strength)
                labels = labels.to(device)
                logits = model(support, query, args.n_way, args.k_shot)
                loss = F.cross_entropy(logits, labels, label_smoothing=args.label_smoothing)
                if args.aux_loss_weight > 0 and args.variant == "relation":
                    parts = raw.last_components
                    auxiliary = 0.5 * (
                        F.cross_entropy(parts["raw_dense"] * raw.scale, labels,
                                        label_smoothing=args.label_smoothing) +
                        F.cross_entropy(parts["global"] * raw.scale, labels,
                                        label_smoothing=args.label_smoothing))
                    loss = loss + args.aux_loss_weight * auxiliary
                (loss / args.episode_batch).backward()
                loss_sum += float(loss.detach().cpu())
                acc_sum += float((logits.argmax(1) == labels).float().mean().detach().cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        scheduler.step()
        val = None
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            val = evaluate(model, val_bank, device, args, rank, world_size,
                           args.eval_seed, args.eval_ep)
        if rank == 0:
            record = {"epoch": epoch,
                      "loss": loss_sum / (args.steps * args.episode_batch),
                      "train_acc": acc_sum / (args.steps * args.episode_batch),
                      "val": val}
            history.append(record)
            (out / "history.json").write_text(json.dumps(history, indent=2))
            improved = val is not None and val["acc"] > best
            if improved:
                best, stale = val["acc"], 0
            elif val is not None:
                stale += 1
            payload = {"model": raw.state_dict(), "opt": optimizer.state_dict(),
                       "sched": scheduler.state_dict(), "epoch": epoch, "best": best,
                       "args": vars(args)}
            torch.save(payload, out / "last.pt")
            if improved: torch.save(payload, out / "best.pt")
            print(f"Ep{epoch:03d} loss={record['loss']:.4f} val={val} "
                  f"t={time.time()-began:.1f}s", flush=True)
        stop = torch.tensor(1 if (args.patience and stale >= args.patience) else 0,
                            device=device, dtype=torch.int32)
        if world_size > 1:
            dist.broadcast(stop, 0); dist.barrier()
        if stop.item(): break

    best_path = out / "best.pt"
    if best_path.exists(): raw.load_state_dict(torch.load(best_path, map_location="cpu")["model"])
    final = {"best_val": best, "args": vars(args)}
    if args.run_test:
        final["test"] = evaluate(model, test_bank, device, args, rank, world_size,
                                 args.test_seed, args.final_ep)
    if rank == 0:
        (out / "final.json").write_text(json.dumps(final, indent=2))
        print("FINAL", json.dumps(final), flush=True)
    cleanup()


if __name__ == "__main__":
    main()
