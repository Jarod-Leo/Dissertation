# Experiment Plan

## Goal

Validate whether uncertainty-aware diffusion repair improves robustness of skeleton-based action recognition under realistic skeleton corruption while preserving clean accuracy.

## Datasets

### Primary

**NTU RGB+D 60 skeleton**  
Use cross-subject first. Add cross-view only if time allows.

### Secondary

**NTU RGB+D 120 skeleton** or **NW-UCLA**  
Use only after the full pipeline works on NTU RGB+D 60.

## Baseline Recognizer

Preferred:
- InfoGCN, because official PyTorch code and dataset processing instructions are available.

Backup:
- CTR-GCN, because it is a widely used strong baseline and many repos reuse its data format.

## Corruption Benchmark

Apply corruptions to test skeletons at severity levels `s in {low, medium, high}`.

1. **Random joint dropout**
   - Randomly mask a percentage of joint coordinates across frames.
   - Severity: 10%, 25%, 40%.

2. **Temporal occlusion**
   - Mask contiguous frame windows.
   - Severity: 10%, 25%, 40% of frames.

3. **Body-part dropout**
   - Mask one or more anatomical parts: hands, arms, legs, torso.
   - Severity: one part, two parts, repeated intermittent parts.

4. **Gaussian jitter**
   - Add coordinate noise scaled by skeleton normalization statistics.
   - Severity: sigma in {0.02, 0.05, 0.10}.

5. **Targeted joint perturbation**
   - Perturb high-impact joints such as wrists, elbows, knees, or ankles.
   - Use as a harder diagnostic, not necessarily as the main benchmark.

## Compared Methods

1. Clean recognizer, no corruption.
2. Corrupted input, no repair.
3. Linear interpolation repair.
4. Moving-average or Savitzky-Golay smoothing.
5. Denoising autoencoder repair, if time allows.
6. Proposed joint-space diffusion repair.
7. Proposed uncertainty-guided partial diffusion repair.
8. Optional feature-space diffusion repair.

## Metrics

Primary:
- Top-1 accuracy under each corruption and severity.
- Robustness area under curve across severity levels.
- Clean accuracy drop after repair.

Secondary:
- Per-class robustness, especially fine-grained actions.
- Runtime per sequence.
- Mean joint reconstruction error on corrupted positions.
- Velocity error for motion preservation.

## Ablations

1. Full repair vs uncertainty-guided partial repair.
2. Joint-space repair vs feature-space repair.
3. With vs without velocity loss.
4. Number of denoising steps: 5, 10, 25, 50.
5. Corruption-trained generalization: train on dropout only, test on temporal occlusion/jitter.
6. No label conditioning vs train-time class conditioning.

## Run Order

### Block A: Data and Baseline

1. Download and preprocess NTU RGB+D 60 skeleton.
2. Train or reproduce InfoGCN baseline.
3. Save clean checkpoint and frozen encoder/classifier.
4. Implement corruption pipeline and verify corruption visualizations.

Exit criterion:
- Clean accuracy is close enough to reported baseline for dissertation use, or a clearly documented lower baseline is stable and reproducible.

### Block B: Simple Repair Baselines

1. Implement interpolation for missing joints.
2. Implement temporal smoothing for jitter.
3. Evaluate all corruption types and severity levels.

Exit criterion:
- A full robustness table exists before diffusion is added.

### Block C: Joint-Space Diffusion Repair

1. Train a small temporal denoiser conditioned on `X_corrupt`, `M`, and diffusion timestep.
2. Evaluate diffusion repair under all corruptions.
3. Tune denoising steps and loss weights.

Exit criterion:
- Diffusion beats interpolation on at least medium/high temporal occlusion or body-part dropout.

### Block D: Uncertainty-Guided Repair

1. Use corruption mask as oracle confidence first.
2. Replace oracle confidence with heuristic confidence, if time allows.
3. Compare full repair and partial repair.

Exit criterion:
- Partial repair preserves clean accuracy better than full repair.

### Block E: Optional Extension

Choose one:
- Feature-space repair.
- NTU RGB+D 120 or NW-UCLA transfer.
- Frequency/velocity-aware ablation.

## Compute Budget

Assumption: one consumer GPU or cloud GPU.

Estimated:
- Baseline recognizer: 1-2 days depending on GPU and subset.
- Diffusion repair module: 6-18 hours per main configuration on NTU RGB+D 60 if kept lightweight.
- Ablation grid: 2-4 days if run sequentially.

Keep the denoiser small. The dissertation needs robust comparisons more than a large generative model.

## Success Criteria

Minimum success:
- A reproducible corruption benchmark and at least one repair method that improves moderate/severe corruption accuracy over no repair and interpolation.

Strong success:
- Diffusion repair improves robustness across multiple corruption types, selective repair preserves clean accuracy, and cross-corruption generalization is positive.

Paper-quality success:
- The method generalizes to a second dataset or recognizer and includes compelling visualizations of repaired joints.

## 12-Week Timeline

Weeks 1-2:
- Literature review, dataset access, baseline repo setup.

Weeks 3-4:
- Baseline training/reproduction and corruption benchmark.

Weeks 5-6:
- Joint-space diffusion repair implementation.

Weeks 7-8:
- Main robustness experiments and tuning.

Weeks 9-10:
- Uncertainty-guided selective repair and ablations.

Weeks 11-12:
- Optional extension, figures, dissertation writing, final cleanup.
