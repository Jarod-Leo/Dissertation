#!/usr/bin/env python3
"""Evaluate InfoGCN under skeleton corruptions and repair baselines.

Supports two modes:
  1. On-the-fly corruption generation (legacy, for quick tests)
  2. Manifest-based evaluation (Block 0+, uses pre-computed corruption masks)

Usage (manifest mode, preferred):
    python evaluate_corruption.py \\
        --weights best_model.pt \\
        --data_path data/ntu/NTU60_CS_aligned.npz \\
        --manifest_dir experiments/manifests \\
        --dataset ntu --num_class 60 \\
        --num_point 25 --num_person 2 \\
        --n_heads 3 --k 1 --z_prior_gain 3 \\
        --batch_size 128
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baselines" / "infogcn"))

from feeders.feeder_ntu import Feeder
from model.infogcn import InfoGCN

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corruption.corruptors import CorruptionConfig, apply_corruption
from corruption.repair_baselines import linear_interpolation_repair, savgol_smoothing_repair


CORRUPTION_TYPES = [
    "random_joint_dropout",
    "temporal_occlusion",
    "body_part_dropout",
    "gaussian_jitter",
]
SEVERITIES = ["low", "medium", "high"]


def load_model(weights_path: str, args: argparse.Namespace) -> InfoGCN:
    model = InfoGCN(
        num_class=args.num_class,
        num_point=args.num_point,
        num_person=args.num_person,
        graph=args.graph,
        in_channels=3,
        drop_out=0,
        num_head=args.n_heads,
        k=args.k,
        gain=args.z_prior_gain,
    ).cuda()
    weights = torch.load(weights_path)
    weights = OrderedDict(
        [[k.split("module.")[-1], v.cuda()] for k, v in weights.items()]
    )
    model.load_state_dict(weights, strict=False)
    model.eval()
    return model


def load_manifest_masks(manifest_dir: str) -> Dict[str, np.ndarray]:
    """Load all pre-computed corruption masks from a manifest directory.

    Returns:
        Dict[name] -> mask array of shape (N, 1, T, V, M)
    """
    manifest_dir = Path(manifest_dir)
    masks: Dict[str, np.ndarray] = {}

    for npz_path in sorted(manifest_dir.glob("*.npz")):
        name = npz_path.stem  # e.g. "temporal_occlusion_low"
        data = np.load(npz_path)
        masks[name] = data["mask"]
        print(f"  Loaded manifest: {name}  shape={masks[name].shape}")

    return masks


def run_inference(
    model,
    data_loader,
    corrupt_fn=None,
    repair_fn=None,
    precomputed_mask: Optional[np.ndarray] = None,
):
    """Run inference and return accuracy.

    When precomputed_mask is provided, it is used instead of corrupt_fn.
    Mask shape: (N_total, 1, T, V, M)
    """
    all_scores = []
    all_labels = []
    sample_offset = 0

    for data, label, _ in tqdm(data_loader, desc="Inference"):
        data = data.float().cuda()
        label = label.long().cuda()
        N, C, T, V, M = data.shape

        if precomputed_mask is not None:
            mask_batch = precomputed_mask[sample_offset : sample_offset + N]
            mask_batch = torch.from_numpy(mask_batch).float().cuda()
            data = data * mask_batch
            sample_offset += N
        elif corrupt_fn is not None:
            data_np = data.cpu().numpy()
            corrupted_np, mask = corrupt_fn(data_np)
            if repair_fn is not None:
                repaired_np = repair_fn(corrupted_np, mask)
                data = torch.from_numpy(repaired_np).float().cuda()
            else:
                data = torch.from_numpy(corrupted_np).float().cuda()

        with torch.no_grad():
            y_hat, _ = model(data)
            all_scores.append(y_hat.data.cpu().numpy())
            all_labels.append(label.data.cpu().numpy())

    scores = np.concatenate(all_scores, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    preds = scores.argmax(axis=1)
    accuracy = (preds == labels).mean()
    return float(accuracy), scores, labels


def evaluate_manifest_mode(args, model, test_loader, masks):
    """Evaluate using pre-computed manifest masks."""
    results = {}

    # Clean baseline
    print("\n=== Clean Evaluation ===")
    t0 = time.time()
    clean_acc, _, _ = run_inference(model, test_loader)
    clean_time = time.time() - t0
    results["clean"] = {"accuracy": clean_acc, "time": clean_time}
    print(f"Clean Accuracy: {clean_acc:.4f} ({clean_time:.1f}s)")

    # Corrupted (no repair)
    for corruption_type in CORRUPTION_TYPES:
        for severity in SEVERITIES:
            desc = f"{corruption_type}_{severity}"

            # No repair
            mask_name = desc
            if mask_name not in masks:
                print(f"\n=== {desc} — SKIP (no manifest) ===")
                continue
            print(f"\n=== {desc} (no repair) ===")
            t0 = time.time()
            corr_acc, _, _ = run_inference(
                model, test_loader, precomputed_mask=masks[mask_name]
            )
            corr_time = time.time() - t0
            results[f"{desc}_no_repair"] = {"accuracy": corr_acc, "time": corr_time}
            print(f"  Corrupted Accuracy: {corr_acc:.4f} ({corr_time:.1f}s)")

    # Repair baselines
    for corruption_type in CORRUPTION_TYPES:
        for severity in SEVERITIES:
            desc = f"{corruption_type}_{severity}"
            mask_name = desc
            if mask_name not in masks:
                continue

            cfg = CorruptionConfig(
                corruption_type=corruption_type, severity=severity, seed=args.seed
            )

            # Linear interpolation (only for dropout/occlusion types)
            if corruption_type in ("random_joint_dropout", "temporal_occlusion", "body_part_dropout"):
                def repair_linear():
                    return lambda data, mask: linear_interpolation_repair(data, mask)

                print(f"\n=== {desc} + Linear Interpolation ===")
                # Apply corruption on-the-fly and repair (since repair needs the corrupted data)
                def make_corrupt():
                    return lambda data: apply_corruption(data, cfg)

                t0 = time.time()
                interp_acc, _, _ = run_inference(
                    model, test_loader,
                    corrupt_fn=make_corrupt(),
                    repair_fn=repair_linear(),
                )
                interp_time = time.time() - t0
                results[f"{desc}_interpolation"] = {"accuracy": interp_acc, "time": interp_time}
                print(f"  Interpolation Accuracy: {interp_acc:.4f} ({interp_time:.1f}s)")

            # SG smoothing (only for jitter)
            if corruption_type == "gaussian_jitter":
                def repair_smooth():
                    return lambda data, mask: savgol_smoothing_repair(data, mask)

                print(f"\n=== {desc} + Savitzky-Golay Smoothing ===")
                def make_corrupt():
                    return lambda data: apply_corruption(data, cfg)

                t0 = time.time()
                smooth_acc, _, _ = run_inference(
                    model, test_loader,
                    corrupt_fn=make_corrupt(),
                    repair_fn=repair_smooth(),
                )
                smooth_time = time.time() - t0
                results[f"{desc}_savgol"] = {"accuracy": smooth_acc, "time": smooth_time}
                print(f"  SG Smoothing Accuracy: {smooth_acc:.4f} ({smooth_time:.1f}s)")

    return results


def evaluate_legacy_mode(args, model, test_loader):
    """Evaluate using on-the-fly corruption generation (original approach)."""
    results = {}

    # Clean baseline
    print("\n=== Clean Evaluation ===")
    t0 = time.time()
    clean_acc, _, _ = run_inference(model, test_loader)
    clean_time = time.time() - t0
    results["clean"] = {"accuracy": clean_acc, "time": clean_time}
    print(f"Clean Accuracy: {clean_acc:.4f} ({clean_time:.1f}s)")

    for corruption_type in CORRUPTION_TYPES:
        for severity in SEVERITIES:
            cfg = CorruptionConfig(
                corruption_type=corruption_type, severity=severity, seed=args.seed
            )
            desc = f"{corruption_type}_{severity}"

            def make_corrupt(cfg=cfg):
                return lambda data: apply_corruption(data, cfg)

            # Corrupted only
            print(f"\n=== {desc} (no repair) ===")
            t0 = time.time()
            corr_acc, _, _ = run_inference(model, test_loader, corrupt_fn=make_corrupt())
            corr_time = time.time() - t0
            results[f"{desc}_no_repair"] = {"accuracy": corr_acc, "time": corr_time}
            print(f"  Corrupted Accuracy: {corr_acc:.4f} ({corr_time:.1f}s)")

            # Linear interpolation repair
            if corruption_type in ("random_joint_dropout", "temporal_occlusion", "body_part_dropout"):
                def repair_linear(cfg=cfg):
                    return lambda data, mask: linear_interpolation_repair(data, mask)

                print(f"  + Linear Interpolation...")
                t0 = time.time()
                interp_acc, _, _ = run_inference(
                    model, test_loader, corrupt_fn=make_corrupt(), repair_fn=repair_linear()
                )
                interp_time = time.time() - t0
                results[f"{desc}_interpolation"] = {"accuracy": interp_acc, "time": interp_time}
                print(f"  Interpolation Accuracy: {interp_acc:.4f} ({interp_time:.1f}s)")

            # SG smoothing repair
            if corruption_type == "gaussian_jitter":
                def repair_smooth(cfg=cfg):
                    return lambda data, mask: savgol_smoothing_repair(data, mask)

                print(f"  + Savitzky-Golay Smoothing...")
                t0 = time.time()
                smooth_acc, _, _ = run_inference(
                    model, test_loader, corrupt_fn=make_corrupt(), repair_fn=repair_smooth()
                )
                smooth_time = time.time() - t0
                results[f"{desc}_savgol"] = {"accuracy": smooth_acc, "time": smooth_time}
                print(f"  SG Smoothing Accuracy: {smooth_acc:.4f} ({smooth_time:.1f}s)")

    return results


def print_summary(results):
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Condition':<45} {'Top-1 Acc':>10} {'Time (s)':>10}")
    print("-" * 65)
    for name, res in results.items():
        print(f"{name:<45} {res['accuracy']:>10.4f} {res['time']:>10.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--manifest_dir", default=None, help="Path to pre-computed manifests")
    parser.add_argument("--dataset", default="ntu")
    parser.add_argument("--num_class", type=int, default=60)
    parser.add_argument("--num_point", type=int, default=25)
    parser.add_argument("--num_person", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=3)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--z_prior_gain", type=int, default=3)
    parser.add_argument("--graph", default="graph.ntu_rgb_d.Graph")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_worker", type=int, default=4)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    Path(args.weights).exists() or sys.exit(f"Weights not found: {args.weights}")
    print(f"Loading model from {args.weights}")
    model = load_model(args.weights, args)

    test_set = Feeder(
        data_path=args.data_path,
        split="test",
        window_size=64,
        p_interval=[0.95],
        vel=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_worker,
        pin_memory=True,
    )
    print(f"Test samples: {len(test_set)}")

    if args.manifest_dir:
        print(f"\nLoading manifests from {args.manifest_dir}")
        masks = load_manifest_masks(args.manifest_dir)
        results = evaluate_manifest_mode(args, model, test_loader, masks)
    else:
        results = evaluate_legacy_mode(args, model, test_loader)

    print_summary(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
