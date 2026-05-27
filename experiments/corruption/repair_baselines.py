from __future__ import annotations

from copy import deepcopy
from typing import Tuple

import numpy as np


def linear_interpolation_repair(
    data: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Repair zeroed joints by linear interpolation across time.

    data: (N, C, T, V, M)
    mask: (N, 1, T, V, M) — 0 = corrupted, 1 = clean
    Returns: repaired data (N, C, T, V, M)
    """
    N, C, T, V, M = data.shape
    repaired = data.copy()
    mask_4d = mask[:, 0, :, :, :]  # (N, T, V, M)

    for n in range(N):
        for m in range(M):
            for v in range(V):
                corrupted = mask_4d[n, :, v, m] == 0
                if not np.any(corrupted):
                    continue
                for c in range(C):
                    signal = repaired[n, c, :, v, m].copy()
                    clean_idx = np.where(~corrupted)[0]
                    corrupt_idx = np.where(corrupted)[0]
                    if len(clean_idx) == 0:
                        continue
                    if len(clean_idx) == 1:
                        signal[corrupt_idx] = signal[clean_idx[0]]
                    else:
                        signal[corrupt_idx] = np.interp(
                            corrupt_idx, clean_idx, signal[clean_idx]
                        )
                    repaired[n, c, :, v, m] = signal

    return repaired


def savgol_smoothing_repair(
    data: np.ndarray, mask: np.ndarray, window_length: int = 7, polyorder: int = 2
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing filter along time dimension.

    Smoothing applies to all coordinates (both corrupted and clean) to
    reduce Gaussian jitter noise.

    data: (N, C, T, V, M)
    mask: (N, 1, T, V, M) — used only to identify jitter-type corruption
    window_length: must be odd and > polyorder
    Returns: smoothed data (N, C, T, V, M)
    """
    from scipy.signal import savgol_filter

    if window_length % 2 == 0:
        window_length += 1
    if window_length <= polyorder:
        window_length = polyorder + 2
        if window_length % 2 == 0:
            window_length += 1

    N, C, T, V, M = data.shape
    smoothed = data.copy()

    for n in range(N):
        for m in range(M):
            if not np.any(data[n, :, :, 0, m]):  # skip empty person
                continue
            valid_frames = np.any(data[n, :, :, 0, m] != 0, axis=0)
            valid_idx = np.where(valid_frames)[0]
            if len(valid_idx) <= window_length:
                continue
            wl = min(window_length, len(valid_idx))
            if wl % 2 == 0:
                wl -= 1
            if wl <= polyorder:
                continue
            x_valid = data[n, :, valid_idx, :, m].copy()  # (C, T_valid, V)
            try:
                smoothed[n, :, valid_idx, :, m] = savgol_filter(
                    x_valid, wl, polyorder, axis=1
                )
            except ValueError:
                # Per-joint fallback when axis=1 vectorization fails
                for v in range(V):
                    if not np.any(data[n, :, valid_idx, v, m]):
                        continue
                    for c in range(C):
                        signal = data[n, c, valid_idx, v, m].copy()
                        _wl = min(wl, len(signal))
                        if _wl <= polyorder:
                            continue
                        if _wl % 2 == 0:
                            _wl -= 1
                        if _wl <= polyorder:
                            continue
                        smoothed[n, c, valid_idx, v, m] = savgol_filter(
                            signal, _wl, polyorder
                        )

    return smoothed


def evaluate_repair(
    original: np.ndarray,
    corrupted: np.ndarray,
    repaired: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Compute repair quality metrics.

    Args:
        original: Clean skeleton data (N, C, T, V, M)
        corrupted: Corrupted data (N, C, T, V, M)
        repaired: Repaired data (N, C, T, V, M)
        mask: Corruption mask (N, 1, T, V, M), 0 = corrupted

    Returns:
        Dict with MPJRE, velocity error, and clean preservation metrics.
    """
    mask_bool = (mask[:, 0, :, :, :] == 0)  # (N, T, V, M)
    valid_coords = np.any(original != 0, axis=1)  # (N, T, V, M)

    # MPJRE: Mean Per-Joint Reconstruction Error (only on corrupted positions)
    corrupted_positions = mask_bool & valid_coords
    if np.any(corrupted_positions):
        diff = (repaired - original) ** 2
        coord_diff = np.sqrt(np.sum(diff, axis=1))  # (N, T, V, M)
        mpjre = np.mean(coord_diff[corrupted_positions])
    else:
        mpjre = 0.0

    # Velocity error (motion preservation)
    original_vel = original[:, :, 1:, :, :] - original[:, :, :-1, :, :]
    repaired_vel = repaired[:, :, 1:, :, :] - repaired[:, :, :-1, :, :]
    vel_valid = np.any(original[:, :, 1:, :, :] != 0, axis=1) & np.any(
        original[:, :, :-1, :, :] != 0, axis=1
    )
    if np.any(vel_valid):
        vel_diff = np.sqrt(np.sum((repaired_vel - original_vel) ** 2, axis=1))
        vel_error = np.mean(vel_diff[vel_valid])
    else:
        vel_error = 0.0

    # Clean preservation: how much clean joints changed after repair
    clean_positions = (~mask_bool) & valid_coords
    if np.any(clean_positions):
        clean_diff = np.sqrt(np.sum((repaired - original) ** 2, axis=1))
        clean_change = np.mean(clean_diff[clean_positions])
    else:
        clean_change = 0.0

    return {
        "mpjre": float(mpjre),
        "velocity_error": float(vel_error),
        "clean_change": float(clean_change),
    }
