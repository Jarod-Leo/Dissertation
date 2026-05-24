# Final Proposal

## Title

Uncertainty-Aware Diffusion Repair for Robust Skeleton-Based Human Action Recognition

## Problem Anchor

Skeleton-based action recognition models perform well on curated benchmark skeletons, but real skeleton streams often contain missing joints, jitter, temporal gaps, and occlusion from depth sensors or pose estimators. The dissertation studies whether a diffusion-style repair module can recover action recognition accuracy under such corruptions without retraining the action classifier.

## Core Research Question

Can a lightweight conditional diffusion model repair corrupted skeleton sequences at test time and improve robustness of frozen skeleton action recognizers under realistic joint-level and temporal corruptions?

## Method Thesis

Train a conditional diffusion denoiser on synthetically corrupted skeleton data, use uncertainty masks to focus repair on unreliable joints/frames, and attach the repair module before a frozen InfoGCN or CTR-GCN classifier.

## Proposed Method

### Inputs

- Clean skeleton sequence: `X in R^(T x V x C)`, where `T` is frames, `V` is joints, and `C` is coordinate channels.
- Corrupted skeleton sequence: `X_corrupt`.
- Corruption mask or confidence map: `M in [0, 1]^(T x V)`, where low confidence marks unreliable joints/frames.

### Joint-Space Repair

Train a conditional diffusion model to predict clean skeletons from corrupted observations:

`epsilon_theta(X_t, t, X_corrupt, M, y_optional)`

The model receives noisy skeleton state `X_t`, diffusion timestep `t`, corrupted observation `X_corrupt`, and confidence mask `M`. Action label conditioning `y_optional` is only used during training-time oracle ablations; the main method should avoid using test labels.

### Feature-Space Repair

Optional second variant:

1. Pass `X_corrupt` through the frozen recognizer encoder.
2. Denoise intermediate latent feature `Z_corrupt`.
3. Feed repaired feature `Z_repair` to the classifier head.

This variant may be faster and easier to optimize, but joint-space repair is more interpretable.

### Uncertainty-Guided Partial Repair

Use `M` to preserve reliable observations:

`X_repair = M * X_corrupt + (1 - M) * X_denoised`

This avoids unnecessarily changing clean joints and gives a direct visualization of where repair occurs.

### Training Objective

Base diffusion loss:

`L_diff = ||epsilon - epsilon_theta(X_t, t, X_corrupt, M)||_2^2`

Reconstruction consistency:

`L_rec = ||(1 - M) * (X_clean - X_repair)||_1`

Motion smoothness:

`L_vel = ||Delta_t X_clean - Delta_t X_repair||_1`

Optional classification-preservation loss with frozen classifier `f`:

`L_cls = CE(f(X_repair), y)`

Final:

`L = L_diff + lambda_rec L_rec + lambda_vel L_vel + lambda_cls L_cls`

## Claimed Contributions

1. A plug-and-play diffusion repair module for corrupted skeleton action recognition.
2. A structured robustness benchmark for skeleton corruption: joint dropout, temporal occlusion, Gaussian jitter, and targeted joint perturbation.
3. A controlled comparison of joint-space and feature-space diffusion repair.
4. An uncertainty-guided selective repair mechanism with interpretable repair masks.

## Scope Control

The dissertation should not try to beat state of the art on clean NTU accuracy. Clean accuracy is only a sanity check. The core claim is robustness recovery under corruption.

## Expected Results

Primary expected pattern:
- Under moderate and severe corruption, diffusion repair should outperform no repair and simple interpolation.
- Clean accuracy should decrease minimally, ideally less than 0.5 percentage points.
- Selective repair should outperform full-sequence repair on mild corruption because it avoids over-smoothing reliable joints.

## Main Risks

1. Diffusion repair may oversmooth fine-grained motion.
   - Mitigation: add velocity loss and limit repair to low-confidence joints.

2. Training full diffusion on NTU RGB+D 120 may be slow.
   - Mitigation: start with NTU RGB+D 60 and use a small temporal U-Net or ST-GCN-style denoiser.

3. Gains may be similar to interpolation under simple dropout.
   - Mitigation: include temporal block occlusion and structured body-part dropout, where interpolation is weaker.

4. Classifier may be sensitive to distribution shift from generated skeletons.
   - Mitigation: report clean accuracy after repair and include partial repair ablation.

## Dissertation Narrative

The narrative should be framed as robustness and repair, not as generic data augmentation:

1. Skeleton recognition is promising but fragile under pose corruption.
2. Diffusion models are good conditional denoisers/inpainters.
3. Existing skeleton diffusion work mainly augments training data or aligns text and skeleton features.
4. This dissertation studies test-time repair as a deployable robustness layer.
5. The contribution is measured by robustness curves, corruption generalization, and repair interpretability.
