# Gap Map

## G1: Robustness under corrupted skeleton input

Most skeleton action recognition benchmarks emphasize clean curated skeletons, but real skeleton streams contain missing joints, jitter, temporal gaps, and occlusion from pose estimators or depth sensors.

Status: open  
Linked ideas: idea:diffusion_skeleton_repair

## G2: Plug-and-play repair without retraining the recognizer

Existing diffusion-based skeleton methods mainly modify training data, latent training features, or zero-shot semantic alignment. A test-time repair module before a frozen recognizer is less explored and more deployable.

Status: open  
Linked ideas: idea:diffusion_skeleton_repair

## G3: Joint-space versus feature-space repair

There is no clear controlled answer for whether corrupted skeletons should be repaired in coordinate space or recognizer feature space.

Status: open  
Linked ideas: idea:diffusion_skeleton_repair

## G4: Selective and interpretable repair

Repairing all joints can oversmooth reliable motion. Uncertainty-guided partial repair can target unreliable joints/frames and provide interpretable repair masks.

Status: open  
Linked ideas: idea:diffusion_skeleton_repair
