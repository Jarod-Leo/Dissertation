#!/usr/bin/env python3
"""Generate fixed corruption manifests for the NTU60 CS test set.

Block 0: Protocol Rebuild and Manifest Audit.

Each corruption family x severity is anchored to a literature source and
assigned a fixed seed. Masks are saved once and reused by every method to
ensure identical corrupted inputs across all baselines.

Output per corruption: experiments/manifests/{corruption}_{severity}.npz
    - mask: (N, 1, T, V, M) uint8, 0=corrupted, 1=clean
    - corruption_type: string
    - severity: string
    - seed: int
    - source_paper: string
    - param: float  (the severity parameter value)

Usage:
    python experiments/corruption/manifest_generator.py \
        --data_path baselines/infogcn/data/ntu/NTU60_CS_aligned.npz \
        --output_dir experiments/manifests
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "baselines" / "infogcn"))
from feeders.feeder_ntu import Feeder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from corruption.corruptors import (
    CorruptionConfig,
    apply_corruption,
)

# ── Protocol definitions ────────────────────────────────────────────
# Each corruption family is anchored to a specific literature source.

PROTOCOLS = {
    "temporal_occlusion": {
        "source": "FineTec (AAAI 2026)",
        "description": "Random frame drops (80%) + contiguous block occlusion (20%)",
        "seed": 100,
    },
    "random_joint_dropout": {
        "source": "SkeletonMAE (ICCV 2023) / PSTL (AAAI 2023)",
        "description": "Random per-frame joint coordinate masking",
        "seed": 200,
    },
    "body_part_dropout": {
        "source": "Peng et al. (IEEE TMM 2023) — body-part subset",
        "description": "Random anatomical body-part occlusion",
        "seed": 300,
    },
    "gaussian_jitter": {
        "source": "Diagnostic: PoseConv3D (CVPR 2022) pose-noise motivation",
        "description": "Per-joint additive Gaussian noise",
        "seed": 400,
    },
    "targeted_joint_perturbation": {
        "source": "Diagnostic only — adversarial (BASAR/TASAR) out-of-scope",
        "description": "Gaussian perturbation on high-impact joints",
        "seed": 500,
    },
    "mixed_temporal_body": {
        "source": "Held-out combination: FineTec 50% frame drop + Peng 2-part occlusion",
        "description": "Temporal 50% random drops + 2 body parts masked",
        "seed": 600,
    },
}

SEVERITIES = ["low", "medium", "high"]


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32 + worker_id
    np.random.seed(worker_seed)


def generate_manifests(
    data_path: str,
    output_dir: Path,
    window_size: int = 64,
    batch_size: int = 128,
    num_worker: int = 4,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)  # Fixed global seed for DataLoader determinism

    test_set = Feeder(
        data_path=data_path,
        split="test",
        window_size=window_size,
        p_interval=[0.95],
        vel=False,
    )
    print(f"Test samples: {len(test_set)}")

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_worker,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    # Collect all clean data + masks
    for corruption_type, protocol in PROTOCOLS.items():
        seed = protocol["seed"]

        for severity in SEVERITIES:
            cfg = CorruptionConfig(
                corruption_type=corruption_type,
                severity=severity,
                seed=seed,
            )
            param = cfg.get_param()
            name = f"{corruption_type}_{severity}"
            print(f"\nGenerating: {name}  (source: {protocol['source']}, param={param})")

            all_masks = []
            sample_count = 0

            for data, _, _ in tqdm(test_loader, desc=f"  {name}"):
                data_np = data.float().numpy()
                _, mask = apply_corruption(data_np, cfg)
                all_masks.append(mask.astype(np.uint8))
                sample_count += data_np.shape[0]

            full_mask = np.concatenate(all_masks, axis=0)

            manifest_path = output_dir / f"{name}.npz"
            np.savez_compressed(
                manifest_path,
                mask=full_mask,
                corruption_type=corruption_type,
                severity=severity,
                seed=seed,
                param=param,
                source_paper=protocol["source"],
                description=protocol["description"],
            )
            print(f"  Saved: {manifest_path}  ({full_mask.shape}, {sample_count} samples)")

    # ── Mixed corruption (held-out) ──────────────────────────────
    mixed_cfg = PROTOCOLS["mixed_temporal_body"]
    print(f"\nGenerating: mixed_temporal_body  (source: {mixed_cfg['source']})")

    all_masks_temp = []
    all_masks_body = []
    sample_count = 0

    cfg_temp = CorruptionConfig("temporal_occlusion", "medium", seed=mixed_cfg["seed"])
    cfg_body = CorruptionConfig("body_part_dropout", "medium", seed=mixed_cfg["seed"] + 1)

    for data, _, _ in tqdm(test_loader, desc="  mixed_temporal_body"):
        data_np = data.float().numpy()
        _, mask_temp = apply_corruption(data_np, cfg_temp)
        corrupted = data_np * mask_temp.astype(data_np.dtype)
        _, mask_body = apply_corruption(corrupted, cfg_body)
        combined_mask = mask_temp * mask_body
        all_masks_temp.append(combined_mask.astype(np.uint8))
        sample_count += data_np.shape[0]

    full_mask_mixed = np.concatenate(all_masks_temp, axis=0)
    manifest_path = output_dir / "mixed_temporal_body_medium.npz"
    np.savez_compressed(
        manifest_path,
        mask=full_mask_mixed,
        corruption_type="mixed_temporal_body",
        severity="medium",
        seed=mixed_cfg["seed"],
        param=0.0,
        source_paper=mixed_cfg["source"],
        description=mixed_cfg["description"],
    )
    print(f"  Saved: {manifest_path}  ({full_mask_mixed.shape}, {sample_count} samples)")

    # ── Save protocol metadata ────────────────────────────────────
    manifest_index = {
        "test_samples": sample_count,
        "window_size": window_size,
        "protocols": {
            name: {
                "source": p["source"],
                "description": p["description"],
                "seed": p["seed"],
                "severities": {sev: f"{name}_{sev}.npz" for sev in SEVERITIES},
            }
            for name, p in PROTOCOLS.items()
        },
    }
    index_path = output_dir / "manifest_index.json"
    with open(index_path, "w") as f:
        json.dump(manifest_index, f, indent=2)
    print(f"\nManifest index saved to {index_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate fixed corruption manifests")
    parser.add_argument("--data_path", required=True, help="Path to NTU60 CS .npz file")
    parser.add_argument("--output_dir", default="experiments/manifests")
    parser.add_argument("--window_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_worker", type=int, default=4)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    generate_manifests(
        data_path=args.data_path,
        output_dir=output_dir,
        window_size=args.window_size,
        batch_size=args.batch_size,
        num_worker=args.num_worker,
    )


if __name__ == "__main__":
    main()
