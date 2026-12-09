# 📄 Latex — Deep RL Reward Design Research Report

This directory contains the LaTeX source and compiled PDF for the technical research report:
**"Deep Reinforcement Learning for Industrial Conveyor Pick-and-Place Manipulation"**.

## Contents
* **`reward_design_report.tex`**: Complete LaTeX source (UTF-8 / T5) covering:
  1. Physical specifications of both industrial stations (static laser-stopped $8.12\text{ cm}$ clearance task and continuous moving conveyor $v \in [0.06, 0.20]\text{ m/s}$).
  2. Quantitative failure analysis of unconstrained linear additive rewards and sequentially gated cumulative rewards (*Reward Cliff* of $-3.15$/step at gripper opening).
  3. Mathematical formulation of the **Strictly Monotonic Staged Override** architecture, theoretical comparison with PBRS, **Lead-Pursuit** ($+0.12\text{ s}$) interception, and **Velocity-Matching** grasping.
  4. Parallel GPU ablation benchmarks ($1024 - 2048$ envs) and 100-trial evaluation results (**99.0%** success).
* **`reward_design_report.pdf`**: Pre-compiled PDF report referencing figures in `../Markdown/`.

## Recompile PDF
```bash
cd Latex
latexmk -pdf -interaction=nonstopmode reward_design_report.tex
```
