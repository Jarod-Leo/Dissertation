from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

BODY_PARTS: Dict[str, List[int]] = {
    "arms": [7, 8, 9, 10, 11, 22, 23, 24],
    "legs": [12, 13, 14, 15, 16, 17, 18, 19],
    "torso": [0, 1, 2, 3, 4, 5, 6, 20, 21],
    "head": [3, 4],
    "hands": [9, 10, 23, 24],
    "feet": [15, 16, 18, 19],
}

HIGH_IMPACT_JOINTS = {
    "wrists": [9, 23],
    "elbows": [8, 22],
    "knees": [13, 17],
    "ankles": [15, 19],
    "shoulders": [7, 21],
    "hips": [0, 12, 16],
}


@dataclass(frozen=True)
class CorruptionConfig:
    corruption_type: str
    severity: str  # low, medium, high
    seed: int = 42

    def get_param(self) -> float:
        mapping = {
            ("random_joint_dropout", "low"): 0.10,
            ("random_joint_dropout", "medium"): 0.25,
            ("random_joint_dropout", "high"): 0.40,
            # FineTec (AAAI 2026) temporal frame missing convention
            ("temporal_occlusion", "low"): 0.25,
            ("temporal_occlusion", "medium"): 0.50,
            ("temporal_occlusion", "high"): 0.75,
            ("body_part_dropout", "low"): 1.0,
            ("body_part_dropout", "medium"): 2.0,
            ("body_part_dropout", "high"): 3.0,
            ("gaussian_jitter", "low"): 0.02,
            ("gaussian_jitter", "medium"): 0.05,
            ("gaussian_jitter", "high"): 0.10,
            ("targeted_joint_perturbation", "low"): 0.03,
            ("targeted_joint_perturbation", "medium"): 0.07,
            ("targeted_joint_perturbation", "high"): 0.12,
        }
        return mapping.get((self.corruption_type, self.severity), 0.0)


def apply_corruption(
    data: np.ndarray, cfg: CorruptionConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply corruption to skeleton data.

    Args:
        data: Skeleton array of shape (N, C, T, V, M)
        cfg: Corruption configuration

    Returns:
        (corrupted_data, mask) where mask has shape (N, 1, T, V, M)
    """
    rng = np.random.RandomState(cfg.seed)
    if cfg.corruption_type == "random_joint_dropout":
        return random_joint_dropout(data, cfg.get_param(), rng)
    elif cfg.corruption_type == "temporal_occlusion":
        return temporal_occlusion(data, cfg.get_param(), rng)
    elif cfg.corruption_type == "body_part_dropout":
        return body_part_dropout(data, int(cfg.get_param()), rng)
    elif cfg.corruption_type == "gaussian_jitter":
        return gaussian_jitter(data, cfg.get_param(), rng)
    elif cfg.corruption_type == "targeted_joint_perturbation":
        return targeted_joint_perturbation(data, cfg.get_param(), rng)
    else:
        raise ValueError(f"Unknown corruption: {cfg.corruption_type}")


def random_joint_dropout(
    data: np.ndarray, ratio: float, rng: np.random.RandomState
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly mask a percentage of joints across frames.

    data shape: (N, C, T, V, M)
    """
    N, C, T, V, M = data.shape
    mask = np.ones((N, 1, T, V, M), dtype=data.dtype)

    for n in range(N):
        for m in range(M):
            valid_frames = (data[n, 0, :, 0, m] != 0) | (
                data[n, 1, :, 0, m] != 0
            )
            for v in range(V):
                if rng.rand() < ratio:
                    mask[n, 0, :, v, m] = 0
                    data[n, :, :, v, m] = 0.0

    return data.copy(), mask


def temporal_occlusion(
    data: np.ndarray, ratio: float, rng: np.random.RandomState
) -> Tuple[np.ndarray, np.ndarray]:
    """Mask frames following FineTec-style protocol.

    Uses a mix of random frame drops (80% of samples) and contiguous block
    occlusion (20% of samples) to cover both real-world failure modes.

    data shape: (N, C, T, V, M)
    """
    N, C, T, V, M = data.shape
    mask = np.ones((N, 1, T, V, M), dtype=data.dtype)

    for n in range(N):
        valid_frames = np.where(
            np.any(data[n, :, :, 0, 0] != 0, axis=0)
        )[0]
        if len(valid_frames) == 0:
            continue
        n_drop = max(1, int(len(valid_frames) * ratio))

        if rng.rand() < 0.8:
            # Random frame drops
            drop_idx = rng.choice(valid_frames, size=n_drop, replace=False)
        else:
            # Contiguous block occlusion
            start = rng.randint(0, max(1, len(valid_frames) - n_drop))
            drop_idx = valid_frames[start : start + n_drop]

        data[n, :, drop_idx, :, :] = 0.0
        mask[n, :, drop_idx, :, :] = 0.0

    return data.copy(), mask


def body_part_dropout(
    data: np.ndarray, num_parts: int, rng: np.random.RandomState
) -> Tuple[np.ndarray, np.ndarray]:
    """Mask one or more anatomical parts.

    data shape: (N, C, T, V, M)
    """
    N, C, T, V, M = data.shape
    mask = np.ones((N, 1, T, V, M), dtype=data.dtype)

    part_keys = list(BODY_PARTS.keys())
    for n in range(N):
        selected = rng.choice(part_keys, size=min(num_parts, len(part_keys)), replace=False)
        joints_flat = [j for part in selected for j in BODY_PARTS[part]]
        for v in joints_flat:
            if v < V:
                mask[n, 0, :, v, :] = 0
                data[n, :, :, v, :] = 0.0

    return data.copy(), mask


def gaussian_jitter(
    data: np.ndarray, sigma: float, rng: np.random.RandomState
) -> Tuple[np.ndarray, np.ndarray]:
    """Add coordinate noise scaled by skeleton statistics.

    data shape: (N, C, T, V, M)
    """
    data = data.copy()
    mask = np.ones((data.shape[0], 1, data.shape[2], data.shape[3], data.shape[4]), dtype=data.dtype)

    for n in range(data.shape[0]):
        for m in range(data.shape[4]):
            valid_mask = np.any(data[n, :, :, :, m] != 0, axis=0)  # (T, V)
            for v in range(data.shape[3]):  # V (joints), not T
                if not np.any(valid_mask[:, v]):
                    continue
                noise = rng.normal(0, sigma, (3, data.shape[2]))
                data[n, :, :, v, m] += noise

    return data, mask


def targeted_joint_perturbation(
    data: np.ndarray, sigma: float, rng: np.random.RandomState
) -> Tuple[np.ndarray, np.ndarray]:
    """Perturb high-impact joints (wrists, elbows, knees, ankles).

    data shape: (N, C, T, V, M)
    """
    data = data.copy()
    mask = np.ones((data.shape[0], 1, data.shape[2], data.shape[3], data.shape[4]), dtype=data.dtype)

    target_joints = [j for joints in HIGH_IMPACT_JOINTS.values() for j in joints]
    for n in range(data.shape[0]):
        for m in range(data.shape[4]):  # M (persons), not V
            for v in target_joints:
                if v < data.shape[3]:  # V
                    noise = rng.normal(0, sigma, (3, data.shape[2]))
                    data[n, :, :, v, m] += noise

    return data, mask
