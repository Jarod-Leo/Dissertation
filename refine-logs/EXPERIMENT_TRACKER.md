# Experiment Tracker

## Current Status

Plan revised on 2026-05-27 after literature audit. The next step is no longer "start diffusion immediately"; first rebuild corruption manifests from cited protocols and add stronger baseline families.

Completed prior state:
- InfoGCN NTU60 cross-subject clean accuracy: 90.65%.
- Simple baselines: interpolation helps temporal occlusion, Savitzky-Golay smoothing helps jitter, neither solves spatial joint/body-part dropout.
- Vast.ai deployment was previously functional after SSH setup; current instance state should be rechecked before launching new runs.

## Planned Runs

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| R000 | M0 | Audit corruption protocol sources | scripts + visualizations | NTU60 CS | mask stats, visual audit | MUST | TODO | Map temporal, joint, body-part, jitter, mixed corruptions to cited sources |
| R001 | M0 | Generate fixed corruption manifests | no model | NTU60 CS train/val/test | manifest checksum | MUST | TODO | Save masks/tensors once and reuse everywhere |
| R010 | M1 | Reconfirm clean recognizer | InfoGCN | NTU60 CS | Top-1 | MUST | DONE | 90.65% clean |
| R011 | M1 | No-repair lower bound | frozen InfoGCN | NTU60 CS | Top-1, AUC | MUST | PARTIAL | Re-run after new manifests |
| R012 | M1 | Classical temporal repair | interpolation / nearest fill | NTU60 CS | Top-1, recon, velocity | MUST | PARTIAL | Re-run after new manifests |
| R013 | M1 | Classical jitter repair | SG / moving average | NTU60 CS | Top-1, runtime | MUST | PARTIAL | Diagnostic only unless sourced strongly |
| R014 | M1 | Strong simple alternative | corruption-aware InfoGCN retraining | NTU60 CS | Top-1, AUC, clean drop | MUST | TODO | Required before diffusion claim |
| R015 | M1 | Learned non-diffusion repair | DAE or SkeletonMAE-style reconstruction | NTU60 CS | Top-1, recon, velocity | MUST | TODO | Controls for learned repair without diffusion |
| R016 | M1 | Masked motion repair proxy | MAMP-style objective or lightweight proxy | NTU60 CS | Top-1, velocity | SHOULD | TODO | Add if implementation cost is acceptable |
| R020 | M2 | Main diffusion repair | joint-space diffusion | NTU60 CS | Top-1, AUC, clean drop | MUST | TODO | Train only on declared train corruptions |
| R021 | M2 | Selective repair | uncertainty-guided partial diffusion | NTU60 CS | Top-1, clean drop | MUST | TODO | Compare oracle mask and heuristic mask |
| R022 | M2 | Held-out mixed test | best repairs | NTU60 CS | Top-1, AUC | MUST | TODO | No retuning on mixed corruption |
| R030 | M3 | Cross-recognizer validation | CTR-GCN frozen classifier | NTU60 CS | Top-1, recovery rate | MUST | TODO | Minimum evidence for plug-and-play claim |
| R031 | M3 | Modern recognizer validation | HD-GCN or BlockGCN | NTU60 CS | Top-1, recovery rate | SHOULD | TODO | Use only if repo setup is manageable |
| R032 | M3 | Cross-architecture validation | PoseConv3D | NTU60 CS | Top-1, recovery rate | SHOULD | TODO | Valuable for pose-noise robustness |
| R040 | M4 | Temporal completion comparator | FineTec-style completion or proxy | NTU60 CS | Top-1, recon, velocity | SHOULD | TODO | Limited to 25/50/75% frame missing |
| R050 | M5 | Mechanism ablation | full vs partial, velocity loss, steps | NTU60 CS | Top-1, clean drop, runtime | MUST | TODO | Reduced representative corruption set |
| R060 | M6 | Secondary validation | best method on NTU120 or NW-UCLA | secondary split | Top-1, AUC | NICE | TODO | Run after main tables stabilize |

## Decision Gates

1. If a corruption cannot be traced to a cited protocol, it becomes diagnostic rather than main-table evidence.
2. If robust retraining beats diffusion, frame diffusion as plug-and-play frozen-classifier repair and report retraining honestly as the strongest retrainable baseline.
3. If CTR-GCN transfer fails, do not claim recognizer-agnostic repair.
4. If FineTec-style temporal completion wins on frame missing, keep diffusion's claim limited to broader corruption coverage only if spatial/body-part results support it.
5. If partial repair does not preserve clean accuracy better than full repair, remove the uncertainty-guided mechanism claim.
