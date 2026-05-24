# Experiment Tracker

## Current Status

Planning complete. No experiments have been run in this workspace.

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
