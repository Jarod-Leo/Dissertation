#!/usr/bin/env python3
"""Audit corruption manifests: statistics and visual inspection.

Block 0 verification: each corruption family must have proper mask statistics
(per-joint frequency, per-frame ratio, per-body-part coverage) and source-paper
traceability.

Usage:
    python experiments/corruption/audit_manifests.py \
        --manifest_dir experiments/manifests \
        --data_path baselines/infogcn/data/ntu/NTU60_CS_aligned.npz \
        --output_dir experiments/manifests/audit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "baselines" / "infogcn"))
from feeders.feeder_ntu import Feeder


BODY_PARTS = {
    "arms": [7, 8, 9, 10, 11, 22, 23, 24],
    "legs": [12, 13, 14, 15, 16, 17, 18, 19],
    "torso": [0, 1, 2, 3, 4, 5, 6, 20, 21],
    "head": [3, 4],
}

NTU_JOINT_NAMES = [
    "base_spine", "spine", "neck", "head",
    "L_shoulder", "L_elbow", "L_wrist", "L_hand",
    "R_shoulder", "R_elbow", "R_wrist", "R_hand",
    "L_hip", "L_knee", "L_ankle", "L_foot",
    "R_hip", "R_knee", "R_ankle", "R_foot",
    "spine_mid", "L_hand_tip", "L_thumb", "R_hand_tip", "R_thumb",
]


def audit_mask(mask: np.ndarray, name: str, source_paper: str) -> dict:
    """Compute per-joint and per-frame mask statistics.

    mask: (N, 1, T, V, M) uint8, 0=corrupted, 1=clean
    """
    N, _, T, V, M = mask.shape
    mask_bool = (mask[:, 0, :, :, :] == 0)  # True = corrupted

    # Global corruption ratio
    total_elements = N * T * V * M
    corrupted_elements = mask_bool.sum()
    ratio = corrupted_elements / total_elements

    # Per-joint corruption frequency
    per_joint = mask_bool.any(axis=(0, 1, 3)).astype(float)  # (V,) fraction of samples
    per_joint_ratio = mask_bool.mean(axis=(0, 1, 3))  # (V,) mean over samples, frames, persons

    # Per-frame corruption ratio
    per_frame_ratio = mask_bool.any(axis=(2, 3)).mean(axis=0)  # (T,) fraction of samples

    # Per-body-part ratio
    per_part = {}
    for part_name, joints in BODY_PARTS.items():
        valid_joints = [j for j in joints if j < V]
        if valid_joints:
            part_mask = mask_bool[:, :, valid_joints, :]
            per_part[part_name] = float(part_mask.mean())

    # Per-person ratio (M=0 vs M=1)
    per_person = {}
    for m in range(M):
        per_person[f"person_{m}"] = float(mask_bool[:, :, :, m].mean())

    stats = {
        "name": name,
        "source_paper": source_paper,
        "samples": N,
        "frames": T,
        "joints": V,
        "persons": M,
        "corruption_ratio": float(ratio),
        "per_joint_freq_samples": [float(x) for x in per_joint_ratio],
        "per_frame_mean_ratio": float(mask_bool.mean(axis=(0, 2, 3)).mean()),
        "per_body_part": per_part,
        "per_person": per_person,
    }

    # Top-3 most corrupted joints
    top_joints = np.argsort(per_joint_ratio)[::-1][:5]
    stats["top_corrupted_joints"] = [
        {"idx": int(j), "name": NTU_JOINT_NAMES[j] if j < len(NTU_JOINT_NAMES) else f"joint_{j}",
         "ratio": float(per_joint_ratio[j])}
        for j in top_joints
    ]

    return stats


def print_audit(stats: dict) -> None:
    print(f"\n{'='*60}")
    print(f"  {stats['name']}")
    print(f"  Source: {stats['source_paper']}")
    print(f"{'='*60}")
    print(f"  Samples: {stats['samples']},  Frames: {stats['frames']}")
    print(f"  Corruption ratio: {stats['corruption_ratio']:.4f} ({stats['corruption_ratio']*100:.1f}%)")
    print(f"  Per-frame ratio:  {stats['per_frame_mean_ratio']:.4f}")
    print(f"  Per body part:")
    for part, ratio in stats['per_body_part'].items():
        print(f"    {part:<8}: {ratio:.4f}")
    print(f"  Per person:")
    for p, ratio in stats['per_person'].items():
        print(f"    {p:<10}: {ratio:.4f}")
    print(f"  Most corrupted joints:")
    for j in stats['top_corrupted_joints']:
        print(f"    {j['name']:<15} ({j['idx']:2d}): {j['ratio']:.4f}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_dir", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    manifest_dir = Path(args.manifest_dir)
    output_dir = Path(args.output_dir) if args.output_dir else manifest_dir / "audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load manifest index if available
    index_path = manifest_dir / "manifest_index.json"
    source_map = {}
    if index_path.exists():
        with open(index_path) as f:
            index = json.load(f)
        for name, proto in index.get("protocols", {}).items():
            for sev in proto.get("severities", {}):
                key = proto["severities"][sev].replace(".npz", "")
                source_map[key] = proto["source"]

    all_stats = []
    for npz_path in sorted(manifest_dir.glob("*.npz")):
        name = npz_path.stem
        data = np.load(npz_path)

        source = source_map.get(name, data.get("source_paper", "unknown"))
        if isinstance(source, np.ndarray):
            source = str(source)

        stats = audit_mask(data["mask"], name, source)
        all_stats.append(stats)
        print_audit(stats)

    # Save audit JSON
    audit_path = output_dir / "manifest_audit.json"
    with open(audit_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"\nAudit saved to {audit_path}")

    # Summary check
    print("\n=== Protocol Checklist ===")
    expected_families = {
        "temporal_occlusion": "FineTec (AAAI 2026)",
        "random_joint_dropout": "SkeletonMAE (ICCV 2023) / PSTL (AAAI 2023)",
        "body_part_dropout": "Peng et al. (IEEE TMM 2023)",
        "gaussian_jitter": "Diagnostic (PoseConv3D motivation)",
        "targeted_joint_perturbation": "Diagnostic (adversarial out-of-scope)",
        "mixed_temporal_body": "Held-out mixed corruption",
    }
    seen_families = set()
    for s in all_stats:
        family = s["name"].rsplit("_", 1)[0]
        seen_families.add(family)
        sev = s["name"].rsplit("_", 1)[1]

    for family, expected_source in expected_families.items():
        if family in seen_families:
            print(f"  [OK] {family}")
        else:
            print(f"  [MISSING] {family}  <- {expected_source}")

    print(f"\nTotal: {len(all_stats)} manifests across {len(seen_families)} families")


if __name__ == "__main__":
    main()
