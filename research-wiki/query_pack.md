# Query Pack

## Project Direction

MSc dissertation on skeleton-based human action recognition using diffusion-style models. Recommended focus: robust test-time skeleton repair, not generic diffusion augmentation.

## Top Gaps

G1: Robustness under corrupted skeleton input. Real pose streams have missing joints, jitter, temporal gaps, and occlusion.

G2: Plug-and-play repair without retraining the recognizer. Existing methods mostly alter training data or semantic alignment.

G3: Joint-space versus feature-space repair. A controlled comparison is underexplored.

G4: Selective and interpretable repair. Repair should target unreliable joints/frames rather than oversmoothing all motion.

## Ranked Ideas

1. idea:diffusion_skeleton_repair - RECOMMENDED. Conditional diffusion repairs corrupted skeletons before a frozen InfoGCN/CTR-GCN classifier, using uncertainty-guided partial repair.

2. idea:class_balanced_latent_diffusion - BACKUP. Feasible long-tail/few-shot latent diffusion augmentation, but close to CoCoDiff and prior augmentation work.

## Failed Ideas

idea:frequency_preserving_diffusion_augmentation - eliminated because it overlaps strongly with FDSM's frequency-aware diffusion framing.

idea:diffusion_guided_feature_mixup - eliminated because the contribution is likely too close to ordinary mixup/feature augmentation.

## Top Papers / Sources

- arXiv:2302.13434 - ST-Trans-guided DDPM for skeleton action augmentation.
- arXiv:2504.21266 - CoCoDiff latent text-guided diffusion for skeleton action feature diversification.
- arXiv:2411.10745 - TDSM diffusion-powered skeleton-text alignment for zero-shot recognition.
- arXiv:2604.09063 - FDSM frequency-aware diffusion for zero-shot skeleton action recognition.
- InfoGCN and CTR-GCN are practical baseline recognizers.

## Active Chain

Diffusion augmentation is crowded -> robustness under corrupted skeleton input remains practical -> diffusion as conditional repair/inpainting offers a differentiated MSc-scale contribution.
