# 🦾 PickAndPlaceRL — Deep RL Conveyor Manipulation in NVIDIA Isaac Lab

An **NVIDIA Isaac Lab 3.0** extension training a 7-DoF **Franka Emika Panda** arm with parallel gripper on a long-horizon industrial pick-and-place cycle:
> **Lead-Pursuit Intercept $\rightarrow$ Velocity-Matched Grasp $\rightarrow$ Obstacle-Clearance Lift $\rightarrow$ $90^\circ$ Rotation $\rightarrow$ Static Placement $\rightarrow$ Clean Release $\rightarrow$ Safe Retract**

Built with **Asymmetric Actor-Critic PPO (`rsl_rl`)**, a **Strictly Monotonic Staged Override** reward function, and an adaptive **Reverse Curriculum**.

---

## 🎯 Registered Gym Environments

| Gym Task ID | Description | Actor / Critic Obs |
| :--- | :--- | :---: |
| `Isaac-Franka-PnP-Dynamic-Conveyor-v0` | **Main Moving-Conveyor Task:** Continuous $+Y$ belt gliding at $v_{\text{belt}} \in [0.06, 0.20]\text{ m/s}$ without laser stops, matched 1:1 to `Convoyer_project.usd` geometry | `50` / `60` |
| `Isaac-Franka-PnP-Dynamic-Conveyor-Play-v0` | Playback/visualization config (16 envs, 100% forward belt spawns) | `50` / `60` |
| `Isaac-Franka-PnP-Rotate-v0` | **Static Laser-Stopped Conveyor Task:** Lift over an $8.12\text{ cm}$ target table wall, rotate $90^\circ$, place, release, and retract | `47` / `57` |
| `Isaac-Franka-PnP-Rotate-Play-v0` | Playback/visualization config for the static rotate-and-release task | `47` / `57` |
| `Isaac-Franka-PnP-Additive-v0` | **Ablation 1:** Unconstrained linear additive reward baseline (demonstrates edge-pushing trap) | `47` / `57` |
| `Isaac-Franka-PnP-Gated-Additive-v0` | **Ablation 2:** Sequentially gated cumulative reward (demonstrates the *Reward Cliff* at release) | `47` / `57` |

---

## 📂 Directory Layout

```text
PickAndPlaceRL/
├── scripts/
│   ├── train.py                  # PPO training entrypoint (rsl_rl)
│   ├── play.py                   # Interactive policy playback in Isaac Lab
│   ├── eval_dynamic_100.py       # Headless 100-trial independent benchmark script
│   ├── list_envs.py              # List all registered Gym environments
│   ├── zero_agent.py             # Sanity check with zero actions
│   └── random_agent.py           # Sanity check with random actions
├── source/PickAndPlaceRL/PickAndPlaceRL/tasks/manager_based/
│   ├── dynamic_conveyor_pnp/     # Continuous moving-conveyor task (50-dim Actor)
│   ├── pickandplacerl/           # Static 90-deg rotate-release task (47-dim Actor)
│   ├── additive_pnp/             # Ablation 1: Linear additive baseline
│   └── gated_additive_pnp/       # Ablation 2: Gated cumulative baseline
└── RL_PNP_ROTATE_RELEASE_DESIGN_GUIDE.md
```

---

## ⚙️ Installation & Usage

### 1. Install Editable Package in `env_isaaclab`
```bash
conda activate env_isaaclab
cd PickAndPlaceRL
python -m pip install -e source/PickAndPlaceRL
```

### 2. Train
```bash
# Train dynamic moving-conveyor PnP (2048 envs tuned for 8 GB VRAM):
python scripts/train.py --task Isaac-Franka-PnP-Dynamic-Conveyor-v0 --headless

# Train static laser-stopped conveyor PnP:
python scripts/train.py --task Isaac-Franka-PnP-Rotate-v0 --headless
```
Checkpoints are saved under `logs/rsl_rl/<experiment_name>/<timestamp>/model_*.pt`.

### 3. Play & Evaluate
```bash
# Visualize policy in Isaac Lab:
python scripts/play.py --task Isaac-Franka-PnP-Dynamic-Conveyor-Play-v0

# Run 100-trial headless evaluation across belt speeds [0.06, 0.20] m/s:
python scripts/eval_dynamic_100.py
```
