"""Calibrate selective correction on Val and evaluate the main method on Test."""

import argparse
import json
import time
from copy import copy
from pathlib import Path

import torch

from main_method import (
    DualRelationClassifier, MainMethod, fit_correction, paired_metrics, predict, prototype_scores,
)
from train_primary_ddp import EpisodeBank, load_initial_checkpoint


VARIANT = "calibrated_patch_consensus_orientation_ridge"
N_WAY = 3
N_QUERY = 15
VAL_SEED = 10000
TEST_SEED = 20000


def load_encoders(root, shot, device):
    shared = dict(arch="resnet18", pretrained=False, grid_sizes=(1, 2, 3),
                  dense_weight=.9, local_width=4, attention_hidden=4,
                  attention_limit=.1, agg_topk=3, agg_temperature=.1)
    primary = DualRelationClassifier(method="relation", bcaa_lambda=.01, **shared).to(device).eval()
    dn4 = DualRelationClassifier(method="relation", bcaa_lambda=0., **shared).to(device).eval()
    proto = DualRelationClassifier(method="baseline", bcaa_lambda=0., **shared).to(device).eval()
    primary_checkpoint = root / f"primary_{shot}" / "best.pt"
    if not primary_checkpoint.is_file():
        primary_checkpoint = root / f"chapter4_{shot}" / "best.pt"
    load_initial_checkpoint(primary, primary_checkpoint, allowed_missing=())
    load_initial_checkpoint(dn4, root / f"s1_dual_{shot}" / "best.pt")
    load_initial_checkpoint(proto, root / f"s1_proto_{shot}" / "best.pt")
    return MainMethod(primary, dn4, proto)


def prepare_split(model, data_root, split, shot, device):
    bank = EpisodeBank(str(data_root), split)
    images = torch.cat(list(bank.cls2tensor.values())).to(device)
    indices = copy(bank)
    indices.cls2tensor = {}
    start = 0
    for name, examples in bank.cls2tensor.items():
        end = start + len(examples)
        indices.cls2tensor[name] = torch.arange(start, end)
        start = end

    features = model.encode(images)
    support, query, _ = indices.sample(N_WAY, shot, 5, True, 0, VAL_SEED)
    support, query = support.to(device), query.to(device)
    direct = model.primary(images[support], images[query], N_WAY, shot)
    torch.testing.assert_close(features.primary_scores(support, query, N_WAY, shot), direct,
                               rtol=1e-4, atol=1e-4)
    return images, indices, features


def mean_ci(episode_accuracy):
    values = episode_accuracy.double()
    return {
        "acc": values.mean().item(),
        "ci": (1.96 * values.std(correction=0) / len(values) ** 0.5).item(),
    }


@torch.no_grad()
def collect_split(model, data_root, split, shot, episodes, seed, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    images, indices, features = prepare_split(model, data_root, split, shot, device)
    invariant_pools = features.orientation_invariant_pools(images)
    del images
    scores, labels, proto_predictions = [], [], []
    for index in range(episodes):
        support, query, truth = indices.sample(N_WAY, shot, N_QUERY, True, index, seed)
        support, query = support.to(device), query.to(device)
        main = features.primary_scores(support, query, N_WAY, shot)
        auxiliary = features.auxiliary_scores(support, query, N_WAY, shot, invariant_pools)
        scores.append(torch.cat((main.unsqueeze(-2), auxiliary), dim=-2))
        labels.append(truth)
        if split == "test":
            proto = prototype_scores(features.proto.pooled[support], features.proto.pooled[query], N_WAY, shot)
            proto_predictions.append((proto * model.proto_aux.scale).argmax(-1))
    logits, labels = torch.stack(scores).cpu(), torch.stack(labels)
    if not logits.isfinite().all():
        raise ValueError("Nonfinite main-method scores")
    proto = torch.stack(proto_predictions).cpu() if proto_predictions else None
    peak_mib = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else None
    profile = {"seconds": time.perf_counter() - start, "peak_allocated_mib": peak_mib}
    return logits, labels, proto, profile


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(model, args, output, device):
    shot = args.shot
    logits, labels, _, val_profile = collect_split(
        model, args.data_root, "val", shot, args.val_episodes, VAL_SEED, device,
    )
    recipe = fit_correction(logits, labels)
    calibration = {
        "fit_split": "val", "seed": VAL_SEED, "episodes": args.val_episodes, "shot": shot,
        "variant": VARIANT,
        "views": ["primary", "dn4", "ridge_reconstruction", "support_ridge_classifier",
                  "support_patch_consensus", "orientation_invariant_ridge"],
        **recipe,
    }
    recipe_path = output / f"correction_recipe_{shot}.json"
    write_json(recipe_path, calibration)
    print("Frozen on Val", recipe_path, flush=True)

    logits, labels, proto, test_profile = collect_split(
        model, args.data_root, "test", shot, args.test_episodes, TEST_SEED, device,
    )
    base = logits[..., 0, :].argmax(-1)
    refined = predict(logits, recipe)
    base_acc = base.eq(labels).float().mean(-1)
    refined_acc = refined.eq(labels).float().mean(-1)
    return {
        "variant": VARIANT,
        "protocol": {"n_way": N_WAY, "shot": shot, "n_query": N_QUERY,
                     "test_seed": TEST_SEED, "episodes": args.test_episodes},
        "protonet_reference": mean_ci(proto.eq(labels).float().mean(-1)),
        "primary_only": mean_ci(base_acc),
        "main_method": mean_ci(refined_acc),
        "paired_gain": mean_ci(refined_acc - base_acc),
        "paired_counts": paired_metrics(base, refined, labels),
        "collection_profile": {"device": str(device), "val": val_profile, "test": test_profile},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--shot", type=int, choices=(3, 5), required=True)
    parser.add_argument("--val-episodes", type=int, required=True)
    parser.add_argument("--test-episodes", type=int, required=True)
    args = parser.parse_args()
    if min(args.val_episodes, args.test_episodes) < 1:
        parser.error("Validation and test episode counts must be positive")

    torch.set_num_threads(min(torch.get_num_threads(), 5))
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_encoders(args.run_root, args.shot, device)

    output = args.run_root / "evaluation"
    output.mkdir(exist_ok=True)
    result = run(model, args, output, device)
    write_json(output / f"final_{args.shot}.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
