# Final Proposal

## Title

Uncertainty-Aware Diffusion Repair for Robust Skeleton-Based Human Action Recognition

## Problem Anchor

Skeleton-based action recognition models perform well on curated benchmark skeletons, but real skeleton streams often contain missing joints, temporal gaps, body-part occlusion, object-style occlusion, and pose-estimation noise from depth sensors or upstream pose estimators. The dissertation studies whether a diffusion-style repair module can recover action recognition accuracy under these literature-grounded corruptions without requiring retraining of the downstream action classifier.

## Core Research Question

Can a lightweight conditional diffusion model repair corrupted skeleton sequences at test time and improve robustness of frozen skeleton action recognizers under inherited missing-frame, masked-joint, and occlusion protocols?

## Method Thesis

Train a conditional diffusion denoiser on corrupted-clean skeleton pairs generated from published corruption and masking protocols, use uncertainty masks to focus repair on unreliable joints or frames, and attach the repair module before frozen skeleton recognizers such as InfoGCN and CTR-GCN.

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

This variant may be faster and easier to optimize, but joint-space repair is more interpretable. It should remain optional unless it clearly improves robustness without weakening the main story.

### Uncertainty-Guided Partial Repair

Use `M` to preserve reliable observations:

`X_repair = M * X_corrupt + (1 - M) * X_denoised`

This avoids unnecessarily changing clean joints and gives a direct visualization of where repair occurs. The mechanism claim is that selective repair should preserve clean and mild-corruption accuracy better than full generative repair.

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

1. A plug-and-play diffusion repair module for corrupted skeleton action recognition under frozen recognizers.
2. A literature-grounded corruption evaluation protocol that implements prior missing-frame, masked-joint, body-part/object-occlusion, and pose-noise settings with fixed manifests. This is an evaluation commitment, not a claimed new dataset.
3. An uncertainty-guided selective repair mechanism that preserves reliable joints/frames and reduces clean-accuracy damage compared with full-sequence repair.
4. A controlled comparison against strong recognizer, retraining, classical repair, and learned non-diffusion repair baselines.

## Evaluation Commitments

The proposal is only credible if the experiments avoid weak or self-selected comparisons. The minimum evaluation commitment is:

1. Use InfoGCN as the primary development recognizer because it is already reproduced in this workspace.
2. Add CTR-GCN as the mandatory cross-recognizer validation.
3. Attempt at least one modern or cross-architecture recognizer, preferably HD-GCN, BlockGCN, or PoseConv3D, if setup cost is manageable.
4. Compare against no repair, interpolation/fill, temporal smoothing for jitter, corruption-aware recognizer retraining, and one learned non-diffusion repair baseline such as a denoising autoencoder or masked-autoencoder-style repair.
5. Use inherited corruption protocols: FineTec-style temporal frame missing, SkeletonMAE/MAMP/PSTL-style skeleton masking, and published diverse occlusion settings for body-part or object-style occlusion.
6. Include held-out mixed corruption without retuning to test whether the repair model overfits its own corruption generator.

## Scope Control

The dissertation should not try to beat state of the art on clean NTU accuracy. Clean accuracy is only a sanity check. The core claim is robustness recovery under inherited corruption protocols.

The corruption protocol itself should not be framed as the main novelty. It should be presented as a reproducible stress-test suite built from published settings, with scripts, seeds, masks, severity definitions, and split files released for transparency.

The strongest claim is not "diffusion is always the best defense." The intended claim is narrower: under frozen-recognizer deployment, uncertainty-aware diffusion repair can recover accuracy more effectively than classical repair and learned non-diffusion repair while preserving clean observations.

## Expected Results

Primary expected pattern:

- Under moderate and severe temporal missing, joint masking, and body-part/object-style occlusion, diffusion repair should outperform no repair, interpolation/fill, smoothing, and a learned non-diffusion repair baseline.
- Partial repair should reduce clean accuracy drop compared with full-sequence repair, ideally keeping clean degradation below 1 percentage point.
- Robust retraining may be strong when retraining is allowed; if so, the paper should report it honestly and distinguish plug-and-play frozen repair from retrainable defenses.
- The best repair variant should transfer from InfoGCN to CTR-GCN on selected medium/high corruptions.
- Held-out mixed corruption should show at least partial generalization; if it fails, the paper should narrow the claim to protocol-specific repair.

## Main Risks

1. Diffusion repair may oversmooth fine-grained motion.
   - Mitigation: add velocity loss, limit repair to low-confidence joints, and report velocity error.

2. Training full diffusion on NTU RGB+D 120 may be slow.
   - Mitigation: start with NTU RGB+D 60 and use a small temporal U-Net or ST-GCN-style denoiser.

3. Gains may be similar to interpolation under simple dropout.
   - Mitigation: include temporal block occlusion and structured body-part/object-style occlusion, where interpolation is weaker.

4. Classifier may be sensitive to distribution shift from generated skeletons.
   - Mitigation: report clean accuracy after repair and include full-vs-partial repair ablations.

5. Baseline strength may be insufficient for a convincing dissertation or paper.
   - Mitigation: include CTR-GCN as mandatory validation, attempt HD-GCN/BlockGCN/PoseConv3D if feasible, and include robust retraining plus one learned non-diffusion repair baseline.

6. Corruption choices may look arbitrary or self-designed.
   - Mitigation: tie every main corruption family to a published protocol, save fixed manifests, and move weakly sourced perturbations to diagnostic or appendix analysis.

7. Temporal completion methods may outperform diffusion on missing-frame-only settings.
   - Mitigation: include a FineTec-style temporal completion comparator when feasible and claim broader corruption coverage only if spatial and occlusion results support it.

## Dissertation Narrative

The narrative should be framed as robustness and repair, not as generic data augmentation:

1. Skeleton recognition is promising but fragile under pose corruption.
2. Published robustness and masking protocols expose missing-frame, missing-joint, and occlusion failures that clean NTU accuracy does not reveal.
3. Diffusion models are natural conditional denoisers/inpainters, but the paper must prove they are useful beyond classical interpolation, robust retraining, and masked reconstruction.
4. This dissertation studies test-time repair as a deployable robustness layer for frozen skeleton recognizers.
5. The contribution is measured by robustness curves, held-out corruption generalization, cross-recognizer transfer, clean-accuracy preservation, and interpretable repair masks.
