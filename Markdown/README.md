# 📊 Markdown — Reward Analysis & Ablation Figures

This directory stores technical documentation on the manager-based reward functions and high-resolution quantitative plots used in `../Latex/reward_design_report.tex`.

## Contents
* **`REWARD_FUNCTIONS_MANAGER_BASED.md`**: Detailed breakdown of each reward stage, the 4-condition physical grasp filter (`check_is_grasped`), and the performance-gated reverse curriculum (`adaptive_reverse_curriculum`).
* **Quantitative Figures (`PNG`):**
  * `fig1_spatial_heatmaps_3way.png`: Spatial reward landscape heatmaps across the 3 reward architectures.
  * `fig2_reward_cliff_3way.png`: Anatomy of the *Reward Cliff* when releasing the cube at the target zone.
  * `fig3_ablation_training_curves.png`: Training convergence curves comparing Additive, Gated Additive, and Strictly Monotonic Staged Override.
  * `fig4_mechanics_and_dynamic.png`: Visualization of Lead-Pursuit interception and Velocity-Matching mechanics.
  * `fig5_dynamic_conveyor_eval.png`: 100-trial dynamic conveyor evaluation breakdown across speed bands.
  * `reward_functions_overview.png`, `tanh_stages_overview.png`, `additive_reward_collapse_overview.png`, `gated_additive_collapse_overview.png`: Analytical plots of $\tanh$ shaping kernels and local-optima failure modes.

*(All figures can be regenerated from the root directory via `python generate_report_figures.py`.)*
