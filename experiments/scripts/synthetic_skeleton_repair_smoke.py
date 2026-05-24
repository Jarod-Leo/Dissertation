#!/usr/bin/env python3
"""Pure-Python smoke benchmark for skeleton corruption and repair.

This is not a replacement for NTU60/InfoGCN experiments. It checks that the
planned evaluation loop can run end-to-end before GPU code and datasets exist.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


T = 48
J = 12
D = 3
CLASSES = ["wave", "kick", "crouch", "turn"]
BODY_PARTS = {
    "arms": [2, 3, 4, 5],
    "legs": [8, 9, 10, 11],
    "torso": [0, 1, 6, 7],
}


def base_pose() -> list[list[float]]:
    return [
        [0.0, 1.0, 0.0],
        [0.0, 0.75, 0.0],
        [-0.35, 0.72, 0.0],
        [-0.65, 0.55, 0.0],
        [0.35, 0.72, 0.0],
        [0.65, 0.55, 0.0],
        [-0.18, 0.35, 0.0],
        [0.18, 0.35, 0.0],
        [-0.22, 0.0, 0.0],
        [-0.22, -0.45, 0.0],
        [0.22, 0.0, 0.0],
        [0.22, -0.45, 0.0],
    ]


def generate_sequence(label: int, rng: random.Random) -> list[list[list[float]]]:
    seq = []
    pose0 = base_pose()
    phase = rng.uniform(-0.25, 0.25)
    scale = rng.uniform(0.9, 1.1)
    for t in range(T):
        p = t / (T - 1)
        pose = deepcopy(pose0)
        if label == 0:  # wave: right arm oscillates
            a = math.sin(2 * math.pi * (3 * p + phase)) * 0.28 * scale
            pose[4][1] += abs(a)
            pose[5][1] += a
            pose[5][0] += 0.18 * math.cos(2 * math.pi * (3 * p + phase))
        elif label == 1:  # kick: right leg swings forward/up
            a = math.sin(math.pi * p) * scale
            pose[10][2] += 0.45 * a
            pose[11][2] += 0.75 * a
            pose[11][1] += 0.25 * a
        elif label == 2:  # crouch: torso and head move down then up
            a = math.sin(math.pi * p) * scale
            for j in range(J):
                pose[j][1] -= 0.35 * a
            pose[8][1] += 0.12 * a
            pose[10][1] += 0.12 * a
        else:  # turn: lateral sinusoid with depth counter-motion
            a = math.sin(2 * math.pi * (p + phase)) * scale
            for j in range(J):
                pose[j][0] += 0.18 * a
                pose[j][2] += 0.18 * math.cos(2 * math.pi * p) * (1 if j % 2 else -1)
        for j in range(J):
            for d in range(D):
                pose[j][d] += rng.gauss(0.0, 0.015)
        seq.append(pose)
    return seq


def empty_mask(value: bool = True) -> list[list[bool]]:
    return [[value for _ in range(J)] for _ in range(T)]


def corrupt(seq, kind: str, severity: str, rng: random.Random):
    x = deepcopy(seq)
    mask = empty_mask(True)
    sev = {"low": 0.10, "medium": 0.25, "high": 0.40}[severity]
    if kind == "random_joint_dropout":
        for t in range(T):
            for j in range(J):
                if rng.random() < sev:
                    mask[t][j] = False
                    x[t][j] = [0.0, 0.0, 0.0]
    elif kind == "temporal_occlusion":
        width = max(1, int(T * sev))
        start = rng.randrange(0, T - width + 1)
        for t in range(start, start + width):
            for j in range(J):
                mask[t][j] = False
                x[t][j] = [0.0, 0.0, 0.0]
    elif kind == "body_part_dropout":
        parts = ["arms"] if severity == "low" else ["arms", "legs"]
        if severity == "high":
            parts.append("torso")
        for t in range(T):
            if rng.random() < 0.75:
                for part in parts:
                    for j in BODY_PARTS[part]:
                        mask[t][j] = False
                        x[t][j] = [0.0, 0.0, 0.0]
    elif kind == "gaussian_jitter":
        sigma = {"low": 0.02, "medium": 0.05, "high": 0.10}[severity]
        for t in range(T):
            for j in range(J):
                for d in range(D):
                    x[t][j][d] += rng.gauss(0.0, sigma)
    else:
        raise ValueError(kind)
    return x, mask


def interpolate(seq, mask):
    y = deepcopy(seq)
    for j in range(J):
        for d in range(D):
            observed = [(t, seq[t][j][d]) for t in range(T) if mask[t][j]]
            if not observed:
                continue
            for t in range(T):
                if mask[t][j]:
                    continue
                left = max((o for o in observed if o[0] < t), default=observed[0])
                right = min((o for o in observed if o[0] > t), default=observed[-1])
                if left[0] == right[0]:
                    y[t][j][d] = left[1]
                else:
                    a = (t - left[0]) / (right[0] - left[0])
                    y[t][j][d] = (1 - a) * left[1] + a * right[1]
    return y


def smooth(seq, radius: int = 2):
    y = deepcopy(seq)
    for t in range(T):
        lo = max(0, t - radius)
        hi = min(T, t + radius + 1)
        for j in range(J):
            for d in range(D):
                y[t][j][d] = sum(seq[u][j][d] for u in range(lo, hi)) / (hi - lo)
    return y


def centroid_sequences(train):
    sums = {c: [[[0.0] * D for _ in range(J)] for _ in range(T)] for c in range(len(CLASSES))}
    counts = {c: 0 for c in range(len(CLASSES))}
    for label, seq in train:
        counts[label] += 1
        for t in range(T):
            for j in range(J):
                for d in range(D):
                    sums[label][t][j][d] += seq[t][j][d]
    for label in sums:
        for t in range(T):
            for j in range(J):
                for d in range(D):
                    sums[label][t][j][d] /= counts[label]
    return sums


def features(seq):
    out = []
    for j in range(J):
        for d in range(D):
            vals = [seq[t][j][d] for t in range(T)]
            out.append(sum(vals) / T)
            out.append(max(vals) - min(vals))
            out.append(sum(abs(vals[t] - vals[t - 1]) for t in range(1, T)) / (T - 1))
    return out


def nearest_centroid_classifier(train):
    grouped = {c: [] for c in range(len(CLASSES))}
    for label, seq in train:
        grouped[label].append(features(seq))
    centroids = {}
    for label, rows in grouped.items():
        centroids[label] = [sum(row[i] for row in rows) / len(rows) for i in range(len(rows[0]))]

    def predict(seq):
        feat = features(seq)
        return min(
            centroids,
            key=lambda label: sum((feat[i] - centroids[label][i]) ** 2 for i in range(len(feat))),
        )

    return predict


def prototype_repair(seq, mask, predict, proto, alpha: float = 0.25):
    filled = interpolate(seq, mask)
    label = predict(filled)
    target = proto[label]
    y = deepcopy(filled)
    for t in range(T):
        for j in range(J):
            weight = 0.65 if not mask[t][j] else alpha
            for d in range(D):
                y[t][j][d] = (1 - weight) * filled[t][j][d] + weight * target[t][j][d]
    return y


def accuracy(rows):
    return sum(1 for truth, pred in rows if truth == pred) / len(rows)


def run(args):
    rng = random.Random(args.seed)
    train = [
        (label, generate_sequence(label, rng))
        for label in range(len(CLASSES))
        for _ in range(args.train_per_class)
    ]
    test = [
        (label, generate_sequence(label, rng))
        for label in range(len(CLASSES))
        for _ in range(args.test_per_class)
    ]
    predict = nearest_centroid_classifier(train)
    proto = centroid_sequences(train)
    corruptions = ["random_joint_dropout", "temporal_occlusion", "body_part_dropout", "gaussian_jitter"]
    severities = ["low", "medium", "high"]
    methods = {
        "no_repair": lambda x, m: x,
        "interpolation": interpolate,
        "smoothing": lambda x, m: smooth(x),
        "interp_smooth": lambda x, m: smooth(interpolate(x, m)),
        "selective_prototype": lambda x, m: prototype_repair(x, m, predict, proto),
    }

    results = []
    clean_rows = [(label, predict(seq)) for label, seq in test]
    results.append(
        {"corruption": "clean", "severity": "none", "method": "none", "top1": accuracy(clean_rows)}
    )
    for corruption in corruptions:
        for severity in severities:
            corrupted = [(label, *corrupt(seq, corruption, severity, rng)) for label, seq in test]
            for method, repair in methods.items():
                rows = []
                for label, x, mask in corrupted:
                    rows.append((label, predict(repair(x, mask))))
                results.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "method": method,
                        "top1": accuracy(rows),
                    }
                )
    return results


def write_outputs(results, out_dir: Path, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"synthetic_skeleton_repair_smoke_{stamp}.json"
    csv_path = out_dir / f"synthetic_skeleton_repair_smoke_{stamp}.csv"
    latest_json = out_dir / "synthetic_skeleton_repair_smoke_latest.json"
    latest_csv = out_dir / "synthetic_skeleton_repair_smoke_latest.csv"
    payload = {
        "created_at_utc": stamp,
        "seed": seed,
        "note": "Synthetic smoke test only; not dissertation evidence.",
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["corruption", "severity", "method", "top1"])
        writer.writeheader()
        writer.writerows(results)
    latest_csv.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-per-class", type=int, default=80)
    parser.add_argument("--test-per-class", type=int, default=40)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    results = run(args)
    json_path, csv_path = write_outputs(results, args.out_dir, args.seed)
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    for row in results:
        if row["corruption"] in {"clean", "temporal_occlusion", "body_part_dropout"}:
            print(
                f"{row['corruption']:22s} {row['severity']:6s} "
                f"{row['method']:20s} top1={row['top1']:.3f}"
            )


if __name__ == "__main__":
    main()
