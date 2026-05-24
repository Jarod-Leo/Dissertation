---
type: idea
node_id: idea:diffusion_skeleton_repair
title: "Uncertainty-Aware Diffusion Repair for Robust Skeleton-Based Human Action Recognition"
status: recommended
created: 2026-05-24T00:19:24+08:00
target_gaps: ["gap:G1", "gap:G2", "gap:G3", "gap:G4"]
based_on:
  - "arXiv:2302.13434"
  - "arXiv:2504.21266"
  - "arXiv:2411.10745"
  - "arXiv:2604.09063"
---

# Uncertainty-Aware Diffusion Repair for Robust Skeleton-Based Human Action Recognition

## One-line thesis

A lightweight conditional diffusion repair module can recover skeleton action recognition accuracy under realistic missing-joint, occlusion, and jitter corruptions without retraining the downstream recognizer.

## Problem

Skeleton recognizers are usually evaluated on clean benchmark skeletons, while deployed systems receive noisy or incomplete pose sequences.

## Method Sketch

Train InfoGCN or CTR-GCN on clean skeletons, freeze it, then train a conditional diffusion denoiser on synthetically corrupted skeletons. At test time, repair corrupted joints or latent features before classification. Use confidence masks to preserve reliable observations and repair only uncertain joints/frames.

## Validation Plan

Evaluate on NTU RGB+D 60 first, with random joint dropout, temporal occlusion, body-part dropout, Gaussian jitter, and targeted perturbation. Compare against no repair, interpolation, smoothing, and optional denoising autoencoder baselines.

## Expected Contribution

The contribution is robustness recovery and a structured corruption benchmark, not clean-accuracy state of the art.

## Failure Notes

Not tested yet. Main risks are diffusion oversmoothing, weak gains over interpolation, and recognizer sensitivity to generated skeleton artifacts.

## Connections

[AUTO-GENERATED from graph/edges.jsonl - do not edit manually]
