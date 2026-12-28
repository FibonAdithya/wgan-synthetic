The 30,000-step pilot of arm T on SIFT that round 3 takes its recipe from
(`configs/generic-pilots/t_sift_lr_s42.yaml`; job wgan-synthetic-20261224T061155Z-0bc7eb on
tig-gpu-vast, 2026-12-24). It is not a cell of any round. We trained it on the box and measured its
selected checkpoint (step 13,000) and its last step at the gate's conditions on the laptop
(`gate/`). Its config has no `training.gate_reference_path`, so its trainer selected against the
held-out rows, as in round 1.
