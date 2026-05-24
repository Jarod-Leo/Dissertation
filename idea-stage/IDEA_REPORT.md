# Idea Discovery Report

**Direction**: Skeleton-based human action recognition with diffusion-style models for an MSc dissertation  
**Date**: 2026-05-24  
**Pipeline**: research-lit -> idea-creator -> novelty-check -> research-review -> research-refine-pipeline  
**Pilot status**: not run yet. No dataset/codebase is present in the workspace, so empirical pilots are converted into a concrete experiment plan.

## Executive Summary

The recommended dissertation topic is **Uncertainty-Aware Diffusion Repair for Robust Skeleton-Based Human Action Recognition**.

The field already has diffusion-based skeleton data augmentation, latent diffusion feature diversification, and diffusion-based skeleton-text alignment for zero-shot recognition. A cleaner MSc-sized gap is to use diffusion as a **test-time repair module** for noisy, missing, or occluded skeleton joints before a frozen action recognizer. This gives a defensible contribution, a clear evaluation protocol, and a manageable implementation scope.

## Literature Landscape

Skeleton-based action recognition has mature supervised baselines such as CTR-GCN and InfoGCN. InfoGCN reports strong results on NTU RGB+D 60, NTU RGB+D 120, and NW-UCLA, and its official implementation is available. NTU RGB+D 60 and NTU RGB+D 120 remain the standard large-scale 3D skeleton benchmarks, with NTU RGB+D 120 containing more than 114k samples from 120 classes and 106 subjects.

Diffusion has entered this area through three main routes:

1. **Sample-space augmentation**: ST-Trans-guided DDPM generates synthetic skeleton sequences for action recognition augmentation.
2. **Latent feature diversification**: CoCoDiff uses coarse/fine text-guided latent diffusion to generate diverse skeleton action representations during training with no inference cost.
3. **Skeleton-text alignment**: TDSM and FDSM use diffusion for zero-shot skeleton action recognition. FDSM specifically addresses diffusion oversmoothing of high-frequency motion.

This means a dissertation should avoid simply proposing "diffusion augmentation for skeleton action recognition"; that space is already occupied.

## Field Gaps

**G1: Robustness under corrupted skeleton input.**  
Most recognition benchmarks emphasize clean accuracy. Real skeleton data from pose estimators or depth sensors often has missing joints, jitter, temporal gaps, and occlusion.

**G2: Plug-and-play repair without retraining the recognizer.**  
Existing augmentation methods usually modify training. A practical module that repairs input before a frozen recognizer would be easier to deploy and easier to evaluate.

**G3: Joint-space versus feature-space repair is underexplored.**  
Existing diffusion papers tend to choose one generation level. A controlled comparison can be a dissertation-level scientific contribution.

**G4: Selective repair and interpretability.**  
Repairing all joints may distort useful motion. Uncertainty-guided repair can target only unreliable joints or frames, making the method easier to inspect.

## Ranked Ideas

### Idea 1: Uncertainty-Aware Diffusion Repair for Robust Skeleton Action Recognition - RECOMMENDED

**Hypothesis**: A conditional diffusion repair module trained on synthetic corruptions can improve action recognition robustness under missing joints, temporal occlusion, and pose jitter, while preserving clean-data accuracy when attached before a frozen InfoGCN or CTR-GCN classifier.

**Method sketch**:
- Train a strong baseline classifier on clean skeleton sequences.
- Freeze the classifier.
- Train a conditional denoising diffusion module to repair corrupted skeleton sequences or intermediate skeleton features.
- Use uncertainty/confidence masks so the model repairs unreliable joints/frames more aggressively than reliable ones.
- Evaluate clean, corrupted, and cross-corruption generalization.

**Novelty**: High relative to the searched literature. It uses diffusion for test-time repair rather than training-time augmentation or zero-shot text alignment.

**Feasibility**: High. It can be implemented with NTU RGB+D 60 first, then extended to NTU RGB+D 120 or NW-UCLA if time allows.

**Risk**: Medium-low. Even if gains are small for mild corruption, the dissertation can still deliver a useful robustness benchmark and ablation study.

### Idea 2: Class-Balanced Conditional Latent Diffusion for Few-Shot / Long-Tail Recognition - BACKUP

**Hypothesis**: Conditional feature-space diffusion can improve class balance and few-shot generalization by synthesizing latent features for underrepresented action classes.

**Novelty**: Medium-low. It is close to CoCoDiff and earlier diffusion augmentation.

**Feasibility**: High.

**Risk**: Medium. It may only beat oversampling/mixup by a small margin.

### Idea 3: Frequency-Preserving Diffusion Augmentation - NOT RECOMMENDED

**Hypothesis**: A spectral loss can prevent diffusion from oversmoothing fine-grained skeleton motion.

**Novelty**: Medium but risky, because FDSM already frames frequency-aware diffusion around skeleton-text alignment and high-frequency motion recovery.

**Feasibility**: Medium.

**Risk**: High novelty overlap with FDSM.

### Idea 4: Lightweight Diffusion-Guided Feature Mixup - ELIMINATED

**Reason**: Too incremental. It risks becoming a mixup variant with diffusion terminology.

## Deep Novelty Check

The closest work is:

- ST-Trans-guided DDPM for skeleton data augmentation: generates synthetic skeleton sequences for training.
- CoCoDiff: diversifies skeleton features in latent space using diffusion and text guidance.
- TDSM: uses diffusion to align skeleton and text representations for zero-shot recognition.
- FDSM: adds frequency-aware diffusion for zero-shot skeleton-text matching.

The recommended idea differs by using diffusion as a **repair/inpainting module for corrupted skeleton input at test time**, with a frozen recognizer and explicit robustness protocols. That distinction should be made central in the dissertation title, abstract, and experiments.

## External Reviewer Feedback

A secondary reviewer recommended Idea 1 as the strongest candidate, with these modifications:

1. Compare **joint-space repair** and **feature-space repair**.
2. Define a structured corruption taxonomy: random joint dropout, temporal occlusion, Gaussian jitter, and targeted/adversarial joint perturbation.
3. Use **uncertainty-guided partial repair** rather than always denoising the whole sequence.
4. Include cross-dataset or cross-corruption generalization if time allows.

## Refined Recommendation

Use this working title:

**Uncertainty-Aware Diffusion Repair for Robust Skeleton-Based Human Action Recognition**

Primary claim:

> A lightweight conditional diffusion repair module can recover recognition performance under realistic skeleton corruption while preserving clean accuracy and requiring no retraining of the downstream action recognizer.

## Minimum Viable Dissertation

Must-have:
- InfoGCN or CTR-GCN clean baseline on NTU RGB+D 60.
- Corruption benchmark with at least three severity levels.
- Joint-space diffusion repair.
- Comparison against no repair, interpolation, Gaussian denoising, and masked autoencoder-style denoising if feasible.
- Ablations on corruption type, corruption severity, diffusion steps, and uncertainty mask.

Nice-to-have:
- Feature-space repair variant.
- NTU RGB+D 120 or NW-UCLA transfer.
- Runtime analysis.
- Visualization of repaired joints and uncertainty maps.

## Sources Consulted

- ST-Trans-guided DDPM augmentation: https://arxiv.org/abs/2302.13434
- CoCoDiff latent diffusion feature diversification: https://arxiv.org/abs/2504.21266
- TDSM diffusion skeleton-text alignment: https://arxiv.org/abs/2411.10745
- FDSM frequency-aware diffusion for ZSAR: https://arxiv.org/abs/2604.09063
- InfoGCN paper: https://openaccess.thecvf.com/content/CVPR2022/papers/Chi_InfoGCN_Representation_Learning_for_Human_Skeleton-Based_Action_Recognition_CVPR_2022_paper.pdf
- InfoGCN official implementation: https://github.com/stnoah1/infogcn
- CTR-GCN official implementation: https://github.com/Uason-Chen/CTR-GCN
- NTU RGB+D 60: https://arxiv.org/abs/1604.02808
- NTU RGB+D 120: https://arxiv.org/abs/1905.04757
