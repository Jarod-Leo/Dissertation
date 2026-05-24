# Experiment Tracker

## Current Status

Planning complete. A local synthetic smoke experiment has been run to validate the corruption/repair/evaluation pipeline. InfoGCN/NTU60 A1 is active on Vast.ai and is currently in raw skeleton preprocessing before GPU training begins.

## Completed Smoke Runs

| ID | Date | Script | Output | Result |
|---|---|---|---|---|
| S1 | 2026-05-24 | `experiments/scripts/synthetic_skeleton_repair_smoke.py` | `experiments/results/synthetic_skeleton_repair_smoke_latest.csv` | Pipeline executes end-to-end; synthetic task is too easy for dissertation evidence because interpolation reaches 1.000 Top-1 on dropout/occlusion cases. |

Notes:
- Local CUDA access is blocked by the OS and local Python lacks `torch`, `numpy`, and `sklearn`.
- InfoGCN code is available at `baselines/infogcn`.
- NTU60 skeleton data is available locally under `data/nturgb+d_skeletons`.
- Vast.ai CLI is authenticated. Active instance state is tracked in `vast-instances.json`.
- Deployment script prepared: `experiments/scripts/run_infogcn_ntu60_cs_vast.sh`.

## Vast.ai Deployment Attempts

| Date | Instance | GPU | Outcome |
|---|---|---|---|
| 2026-05-24 | `37568245` | RTX 3090 | Destroyed; host stayed in image/onstart loading and SSH never opened. |
| 2026-05-24 | `37568839` | RTX 3090 | Destroyed; same host stayed in image loading and SSH never opened. |
| 2026-05-24 | `37569197` | Tesla V100 32GB | Destroyed; instance reached running, but SSH failed with `Permission denied (publickey)`. Upload SSH public key to Vast.ai before recreating. |
| 2026-05-24 | `37579765` | RTX A6000 48GB | Running. SSH verified, dataset found at `/workspace/nturgbd_skeletons_s001_to_s017.zip`, InfoGCN run launched in screen `infogcn_ntu60_cs`. Current stage: NTU60 raw skeleton preprocessing. |

## Active Runs

| ID | Instance | Screen | Log | Stage |
|---|---|---|---|---|
| A1 | `37579765` | `infogcn_ntu60_cs` | `/workspace/Disssertation_v2/experiments/logs/infogcn_ntu60_cs.log` | 2026-05-24 11:16: **TRAINING STARTED** — GPU 95%, fp16, BS=128, 1.56M params, 110 epochs. Bugs fixed: missing einops/matplotlib, numpy compat, A_vector dtype. |

## Planned Runs

| ID | Dataset | Recognizer | Repair | Corruption | Status |
|---|---|---|---|---|---|
| A1 | NTU60 | InfoGCN | None | Clean | pending |
| A2 | NTU60 | InfoGCN | None | All corruptions | pending |
| B1 | NTU60 | InfoGCN | Interpolation | Dropout / occlusion | pending |
| B2 | NTU60 | InfoGCN | Smoothing | Jitter | pending |
| C1 | NTU60 | InfoGCN | Joint diffusion | All corruptions | pending |
| D1 | NTU60 | InfoGCN | Partial joint diffusion | All corruptions | pending |
| E1 | NTU60 | InfoGCN | Feature diffusion | All corruptions | optional |
| E2 | NW-UCLA or NTU120 | InfoGCN or CTR-GCN | Best repair | All corruptions | optional |

## Decision Gates

1. If baseline reproduction fails, switch to a smaller stable repo or use preprocessed data from CTR-GCN format.
2. If diffusion is slow, reduce sequence length and denoising steps before changing the research question.
3. If diffusion does not beat interpolation on random dropout, prioritize temporal occlusion and body-part dropout.
4. If clean accuracy drops, use partial repair and lower denoising strength.
