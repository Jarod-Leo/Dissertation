# Experiment Plan

**Problem**: skeleton-based action recognition models are fragile under missing frames, missing joints, occlusion, and pose-estimation noise.
**Method Thesis**: a lightweight conditional diffusion repair module should recover corrupted skeleton sequences before recognition, while preserving clean accuracy through uncertainty-guided partial repair.
**Date**: 2026-05-27

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|---|---|---|---|
| C1: diffusion repair improves robustness under literature-grounded skeleton corruptions | This is the core dissertation claim; the method must solve a realistic robustness problem rather than a self-made toy corruption | On NTU RGB+D 60 cross-subject, diffusion beats no-repair, interpolation/smoothing, corruption-aware retraining, and one learned reconstruction baseline under medium/high temporal and spatial corruptions | B1, B2, B4 |
| C2: the gain is not tied to one recognizer | Reviewers can reject the result if it only works on InfoGCN | Best repair transfers to at least one strong recent recognizer, preferably CTR-GCN first and HD-GCN or BlockGCN if feasible | B3 |
| C3: uncertainty-guided partial repair preserves clean and mild-corruption accuracy | Full generative repair can oversmooth correct joints; selective repair is the main mechanism-level novelty | Partial repair has lower clean accuracy drop than full repair and remains competitive on moderate/severe corruption | B5 |
| Anti-claim: the corruption benchmark is new | The benchmark is an implementation of prior corruption/masking protocols, not the paper novelty | Every main corruption has a citation, fixed seed, severity definition, and shared manifest across methods | B0, B1 |

## Literature-Grounded Baseline Policy

The previous plan was too weak because it only selected baselines by implementation convenience. The revised plan separates recognizer baselines, repair baselines, and corruption protocol sources.

### Recognizer Baselines

| Priority | Method | Venue | Role in This Dissertation | Decision |
|---|---|---|---|---|
| MUST | InfoGCN | CVPR 2022 | Current reproduced backbone; clean NTU60 CS is 90.65% in this workspace | Keep as primary development recognizer |
| MUST | CTR-GCN | ICCV 2021 | Strong, widely used GCN baseline after ST-GCN/2s-AGCN; many repos share NTU preprocessing | Add as first cross-recognizer validation |
| SHOULD | HD-GCN | ICCV 2023 | Recent high-performing topology-aware GCN; good reviewer-facing baseline if code/preprocessing is manageable | Use if setup cost is acceptable; otherwise cite and replace with BlockGCN |
| SHOULD | BlockGCN | CVPR 2024 | Recent lightweight topology-aware GCN with strong NTU60/120/NW-UCLA results | Use as modern GCN validation if official code runs cleanly |
| SHOULD | PoseConv3D | CVPR 2022 | Non-GCN heatmap representation; important because it claims robustness to pose-estimation noise | Use as cross-architecture validation if converting skeletons to heatmaps fits budget |
| OPTIONAL | FR-Head | CVPR 2023 | Feature refinement head for ambiguous skeleton actions; useful as recognizer-side strengthening, not a repair method | Appendix or discussion only unless code integration is cheap |

Minimum acceptable baseline matrix:

1. Main table: InfoGCN frozen classifier.
2. Cross-recognizer table: CTR-GCN frozen classifier on the same corruption manifests.
3. Stretch table: one of HD-GCN, BlockGCN, or PoseConv3D.

Do not claim clean SOTA. Clean accuracy is only a sanity check. The robustness claim is valid only if the same corrupted inputs and masks are used across all recognizers and repair methods.

### Repair Baselines

| Family | Methods | Why Included | Priority |
|---|---|---|---|
| No repair | clean recognizer, corrupted input | Lower bound and clean reference | MUST |
| Classical repair | linear interpolation, nearest valid frame fill, Savitzky-Golay or moving average smoothing | Tests whether diffusion is more than a smoother/interpolator | MUST |
| Robust training | corruption-aware retraining/augmentation of InfoGCN and CTR-GCN | Strong simple alternative: train the classifier to tolerate the same corruption | MUST |
| Learned reconstruction | denoising autoencoder or masked-autoencoder-style skeleton reconstruction | Controls for "learned repair" without diffusion sampling | MUST |
| Masked motion baseline | MAMP-style masked motion prediction objective or a lightweight proxy | Controls whether predicting motion is enough without diffusion | SHOULD |
| Temporal completion baseline | FineTec-style context-aware sequence completion, if code adapts to NTU skeleton format | Strongest same-problem baseline for temporal corruption | SHOULD |

## Corruption Protocol

The corruption suite must be presented as an inherited stress-test implementation, not as a new private dataset. Each corrupted test set must be generated once, saved as a manifest, and reused by every method.

### Protocol Sources and Implementation

| Corruption Family | Literature Anchor | Main Implementation | Severity Levels | Main or Diagnostic |
|---|---|---|---|---|
| Temporal frame missing | FineTec, AAAI 2026 | Missing full frames with random drops and contiguous gaps; also include prefix/suffix/in-between masks if easy | 25%, 50%, 75% missing frames | Main |
| Spatial joint masking | SkeletonMAE, ICCV 2023; MAMP, ICCV 2023; PSTL, 2023 | Random joint-token masks and topology/body-part masks; reconstruct masked joints only | 10%, 25%, 40% masked joints or parts | Main |
| Body-part / object-style occlusion | Peng et al., IEEE TMM 2023, diverse occlusions | Start with random body-part occlusion and 2D/3D box occlusion projected over skeleton joints; optional IKEA-object projection if calibration is practical | one occluder, two occluders, repeated intermittent occlusion | Main |
| Gaussian jitter / pose-estimation noise | PoseConv3D robustness motivation plus common pose-estimation noise setting | Add coordinate noise after NTU normalization; evaluate sensitivity, not primary novelty | sigma = 0.02, 0.05, 0.10 of normalized skeleton scale | Diagnostic |
| Adversarial or targeted perturbation | BASAR, CVPR 2021; TASAR, ICLR 2025 | Only run if explicitly studying adversarial robustness; otherwise cite as out-of-scope | attack-budget sweep from source implementation | Appendix/Out-of-scope |
| Held-out mixed corruption | Combination of the inherited protocols above | Train repair on temporal + random joint masking; test on temporal + body-part or object-style occlusion without retuning | medium and high mixed severities | Main fairness check |

Rules:

1. Save masks and corrupted tensors before model evaluation.
2. Use identical manifests for no-repair, classical repair, autoencoder repair, diffusion repair, and robust retraining.
3. Keep train-time corruptions and test-time corruptions explicit; never tune on the held-out mixed corruption.
4. Report results separately by corruption family and severity before aggregating robustness AUC.
5. Move any corruption without a clear source or realistic failure mode to diagnostics.

## Experiment Blocks

### Block 0: Protocol Rebuild and Manifest Audit

- Claim tested: anti-claim; the benchmark is literature-grounded and reproducible.
- Why this block exists: the current plan names prior work but does not yet define exact inherited masks, severities, or manifests.
- Dataset / split / task: NTU RGB+D 60 cross-subject; optionally cross-view after the primary story works.
- Compared systems: no model comparison; corruption scripts and visual inspections only.
- Metrics: mask ratio, frame missing ratio, per-joint missing frequency, per-body-part missing frequency, before/after skeleton visualizations.
- Setup details: generate fixed corruption manifests for train, validation, and test; include seed, severity, corruption family, and mask tensor path.
- Success criterion: every main corruption can be traced to a source paper and reproduced from manifest files.
- Failure interpretation: if a corruption cannot be sourced, demote it to diagnostic.
- Table / figure target: appendix protocol table and one corruption visualization figure.
- Priority: MUST-RUN.

### Block 1: Main InfoGCN Robustness Table

- Claim tested: C1.
- Why this block exists: establishes the central robustness evidence on the already reproduced backbone.
- Dataset / split / task: NTU RGB+D 60 cross-subject; frozen InfoGCN classifier.
- Compared systems: clean input, corrupted input, interpolation/fill, smoothing for jitter, corruption-aware retrained InfoGCN, denoising autoencoder or SkeletonMAE-style repair, proposed joint-space diffusion, proposed uncertainty-guided partial diffusion.
- Metrics: Top-1 accuracy by corruption/severity, robustness AUC, clean accuracy drop, runtime per sequence.
- Setup details: use the same corruption manifests for all methods; tune repair on validation corruptions only.
- Success criterion: diffusion beats classical and learned non-diffusion repair on at least medium/high temporal missing and spatial/body-part masking, without more than 1% clean accuracy drop for partial repair.
- Failure interpretation: if diffusion only beats interpolation on one easy corruption, narrow the claim to that corruption or pivot to selective repair as the contribution.
- Table / figure target: main paper Table 1.
- Priority: MUST-RUN.

### Block 2: Corruption Generalization

- Claim tested: C1 under held-out corruption.
- Why this block exists: prevents the method from overfitting the corruption generator.
- Dataset / split / task: NTU RGB+D 60 cross-subject.
- Compared systems: corrupted input, best classical repair, robust retraining, best learned non-diffusion repair, full diffusion, partial diffusion.
- Metrics: Top-1 on held-out mixed corruption, robustness AUC over mixed severity, clean accuracy drop.
- Setup details: train repair on temporal frame missing plus random joint masking; test on body-part/object-style occlusion and mixed temporal + body-part corruption without retuning.
- Success criterion: partial diffusion remains better than robust retraining and autoencoder repair on at least one held-out mixed corruption.
- Failure interpretation: if mixed corruption fails, claim protocol-specific repair rather than corruption-agnostic repair.
- Table / figure target: main paper Table 2 or robustness curve.
- Priority: MUST-RUN.

### Block 3: Cross-Recognizer Validation

- Claim tested: C2.
- Why this block exists: shows repair is not an InfoGCN artifact.
- Dataset / split / task: NTU RGB+D 60 cross-subject; CTR-GCN first; HD-GCN, BlockGCN, or PoseConv3D as stretch.
- Compared systems: corrupted input, best classical repair, best non-diffusion learned repair, best diffusion variant.
- Metrics: Top-1 under selected medium/high corruptions, clean accuracy drop, relative recovery rate.
- Setup details: freeze each recognizer; reuse the same corrupted inputs; do not retrain diffusion separately unless skeleton normalization differs.
- Success criterion: diffusion gives positive recovery on CTR-GCN and does not harm clean accuracy materially.
- Failure interpretation: if transfer fails, analyze recognizer-specific preprocessing and either train a recognizer-specific repair adapter or narrow the claim.
- Table / figure target: main paper Table 3 if successful; appendix otherwise.
- Priority: MUST-RUN for CTR-GCN, SHOULD for one modern recognizer.

### Block 4: Temporal Completion Baseline Against FineTec-Style Protocol

- Claim tested: C1 against a same-problem temporal completion family.
- Why this block exists: temporal corruption is now an active topic; the dissertation needs a strong temporal-repair comparator.
- Dataset / split / task: NTU RGB+D 60 temporal frame missing at 25%, 50%, 75%.
- Compared systems: interpolation/fill, MLP or autoencoder temporal completion, FineTec-style completion if code adapts, proposed diffusion.
- Metrics: Top-1, reconstruction error on missing frames, velocity error, runtime.
- Setup details: use the FineTec severity convention; keep this block limited to temporal missing frames.
- Success criterion: diffusion is competitive with or better than temporal completion while offering stronger spatial/body-part repair in Block 1.
- Failure interpretation: if FineTec-style completion wins on temporal gaps, use it as a strong baseline and claim diffusion's broader corruption coverage only if supported.
- Table / figure target: appendix or main ablation depending on result strength.
- Priority: SHOULD.

### Block 5: Mechanism and Simplicity Ablations

- Claim tested: C3 and anti-overbuilding.
- Why this block exists: isolates the actual contribution from extra losses and model size.
- Dataset / split / task: NTU RGB+D 60 cross-subject; InfoGCN.
- Compared systems: full repair vs partial repair; joint-space vs feature-space repair; with/without velocity loss; diffusion steps 5/10/25/50; with/without classifier-preservation loss; mask oracle vs heuristic confidence.
- Metrics: Top-1, clean accuracy drop, reconstruction error on corrupted positions, velocity error, runtime.
- Setup details: run on a reduced set of representative corruptions: temporal 50%, joint/body-part 25%, mixed medium.
- Success criterion: partial repair explains clean preservation and a small-step denoiser gives most of the robustness gain.
- Failure interpretation: if full repair works better everywhere, remove partial-repair novelty claim.
- Table / figure target: ablation table and qualitative repair figure.
- Priority: MUST-RUN for partial/full, velocity loss, steps; NICE-TO-HAVE for feature-space.

### Block 6: Second Dataset or Split

- Claim tested: external validity.
- Why this block exists: strengthens dissertation credibility but should not delay the core result.
- Dataset / split / task: NTU RGB+D 120 cross-subject/cross-setup or NW-UCLA.
- Compared systems: corrupted input, best classical repair, best diffusion variant.
- Metrics: Top-1, robustness AUC.
- Setup details: run only after Blocks 1-3 are stable.
- Success criterion: positive robustness recovery on at least one secondary benchmark.
- Failure interpretation: if secondary transfer is weak, keep it as a limitation and avoid broad generalization claims.
- Table / figure target: appendix.
- Priority: NICE-TO-HAVE.

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|---|---|---|---|---|---|
| M0 | Rebuild corruption manifests from prior protocols | Block 0 scripts, visual audit, manifest checksum | Proceed only if each main corruption has citation + severity + saved mask | 0.5-1 day CPU/GPU-light | Protocol drift from source papers |
| M1 | Finish strong non-diffusion baselines | no-repair, interpolation/fill, smoothing, robust retraining, autoencoder repair | If autoencoder or robust retraining is close to diffusion later, keep it as primary comparator | 1-3 GPU days | Robust retraining may be expensive |
| M2 | Main diffusion result on InfoGCN | Blocks 1 and 2 | Continue only if diffusion beats simple and learned repair on medium/high corruption | 2-4 GPU days | Diffusion may oversmooth |
| M3 | Cross-recognizer validation | CTR-GCN first, then HD-GCN/BlockGCN/PoseConv3D if feasible | Must show positive recovery on CTR-GCN for broad plug-and-play claim | 1-4 GPU days | Repo/preprocessing mismatch |
| M4 | Mechanism ablations | partial/full, velocity, denoising steps, mask quality | Keep only ablations that change reviewer belief | 1-2 GPU days | Ablation grid can sprawl |
| M5 | Optional external validity | NTU120 or NW-UCLA | Run only after main story is stable | 1-4 GPU days | Dataset conversion time |

## Compute and Data Budget

- Current status: InfoGCN clean NTU60 cross-subject accuracy is 90.65%; Block B simple baselines are partly complete.
- Minimum remaining GPU budget: about 5-10 GPU days for InfoGCN main table, robust retraining, one learned repair baseline, diffusion, and CTR-GCN validation.
- Stretch budget: add 3-6 GPU days for BlockGCN/HD-GCN/PoseConv3D and NTU120/NW-UCLA.
- Biggest bottleneck: not diffusion training alone, but fair baseline reproduction and shared corruption manifests.
- Data preparation needs: saved corruption tensors/masks, recognizer-normalization adapters, visual audit images for each corruption family.

## Risks and Mitigations

- Risk: reviewers view corruption choices as arbitrary.
- Mitigation: main corruptions must map to FineTec, SkeletonMAE/MAMP/PSTL, and TMM occlusion protocols; jitter and adversarial perturbations stay diagnostic unless fully sourced.

- Risk: InfoGCN-only results look weak.
- Mitigation: add CTR-GCN as mandatory cross-recognizer validation; add one of HD-GCN, BlockGCN, or PoseConv3D if time permits.

- Risk: diffusion does not beat robust retraining.
- Mitigation: report frozen-classifier repair as the deployment setting; if robust retraining wins when retraining is allowed, frame diffusion as plug-and-play repair rather than the universally strongest defense.

- Risk: FineTec-style temporal completion outperforms diffusion on frame missing.
- Mitigation: keep FineTec-style completion as a temporal-only baseline and test whether diffusion covers spatial/body-part corruption better.

- Risk: partial repair depends on oracle masks.
- Mitigation: report oracle mask, corruption-derived mask, and heuristic confidence separately.

## Final Checklist

- [ ] Main paper tables include InfoGCN and CTR-GCN.
- [ ] At least one modern 2023-2024 recognizer or PoseConv3D is attempted or explicitly ruled out by setup cost.
- [ ] Every main corruption has a source paper and saved manifest.
- [ ] Robust retraining and one learned non-diffusion repair baseline are included.
- [ ] Held-out mixed corruption is evaluated without retuning.
- [ ] Partial repair is tested against full repair on clean, mild, medium, and high corruption.
- [ ] Jitter/adversarial perturbations are not overclaimed as the core benchmark.

## Source Papers to Cite in the Plan

- CTR-GCN: https://openaccess.thecvf.com/content/ICCV2021/html/Chen_Channel-Wise_Topology_Refinement_Graph_Convolution_for_Skeleton-Based_Action_Recognition_ICCV_2021_paper.html
- InfoGCN: https://openaccess.thecvf.com/content/CVPR2022/html/Chi_InfoGCN_Representation_Learning_for_Human_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html
- PoseConv3D: https://openaccess.thecvf.com/content/CVPR2022/html/Duan_Revisiting_Skeleton-Based_Action_Recognition_CVPR_2022_paper.html
- HD-GCN: https://openaccess.thecvf.com/content/ICCV2023/html/Lee_Hierarchically_Decomposed_Graph_Convolutional_Networks_for_Skeleton-Based_Action_Recognition_ICCV_2023_paper.html
- FR-Head: https://openaccess.thecvf.com/content/CVPR2023/html/Zhou_Learning_Discriminative_Representations_for_Skeleton_Based_Action_Recognition_CVPR_2023_paper.html
- BlockGCN: https://cvpr.thecvf.com/virtual/2024/poster/30473
- SkeletonMAE: https://openaccess.thecvf.com/content/ICCV2023/html/Yan_SkeletonMAE_Graph-based_Masked_Autoencoder_for_Skeleton_Sequence_Pre-training_ICCV_2023_paper.html
- MAMP: https://openaccess.thecvf.com/content/ICCV2023/papers/Mao_Masked_Motion_Predictors_are_Strong_3D_Action_Representation_Learners_ICCV_2023_paper.pdf
- PSTL: https://arxiv.org/abs/2302.09018
- FineTec: https://smartdianlab.github.io/projects-FineTec/
- Diverse occlusion benchmark: https://arxiv.org/abs/2202.11423
- BASAR: https://openaccess.thecvf.com/content/CVPR2021/html/Diao_BASARBlack-Box_Attack_on_Skeletal_Action_Recognition_CVPR_2021_paper.html
- TASAR: https://arxiv.org/abs/2409.02483
