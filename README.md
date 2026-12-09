# 🤖 IsaacSim Conveyor Sorting & Deep RL Robotic Manipulation

An end-to-end industrial conveyor automation system built on **NVIDIA Isaac Sim 6.0 / Isaac Lab 3.0** and **ROS 2 Jazzy**, combining:
1. **Vision-Based Conveyor Sorting (`RT-DETR` + `Sorter`):** Real-time object detection over ROS 2 camera streams driving a diverter paddle (`0°`, `+45°`, `-45°`).
2. **7-DoF Franka Emika Panda Manipulation (`Deep RL` / `VLA-ready`):** Trained with **Asymmetric Actor-Critic PPO** using a **Strictly Monotonic Staged Override** reward architecture, **Lead-Pursuit** interception, and **Velocity-Matching** grasping on a continuously moving conveyor (**99.0%** eval success), deployed 100% via **ROS 2 OmniGraph Action Graphs** and managed through a live **Web Dashboard (`http://localhost:5000`)**.

---

## 🏗️ System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                        NVIDIA Isaac Sim 6.0 (Convoyer_project.usd)           │
│                                                                              │
│  [Upstream Camera] ──(/rgb)──────────────────────► ROS 2 OmniGraph           │
│  [Sorter Diverter] ◄─(/sorter/joint_command)────── Action Graphs             │
│                                                                              │
│  [Franka Panda 7-DoF + Parallel Gripper]                                     │
│    ├─ Joint States ──(/franka/joint_states)──────► ROS_FrankaJoints          │
│    ├─ Joint Cmds   ◄─(/franka/joint_command)────── ArticulationController    │
│    ├─ Cubes Pose   ──(/franka/cubes_tf)──────────► ROS_FrankaCubesTF         │
│    └─ Dual Cameras ──(/franka/table_cam & wrist)─► 224x224 VLA Streams       │
└───────────────────────────────┬──────────────────────────────────────────────┘
                                │  ROS 2 Jazzy Middleware
        ┌───────────────────────┼────────────────────────────┐
        ▼                       ▼                            ▼
┌───────────────┐      ┌────────────────┐          ┌──────────────────────────┐
│ RTDETRNode    │      │ Sorter         │          │ FrankaRLRos2Controller   │
│ (Ultralytics) │─────►│ Controller     │          │ 50 Hz PPO (47D / 50D)    │
└───────┬───────┘      └────────┬───────┘          │ + VLA .npz Demo Recorder │
        │                       │                  └────────────┬─────────────┘
        └───────────────────────┴───────────────────────────────┘
                                │
                                ▼
             ┌──────────────────────────────────────┐
             │   Web Control Dashboard (Port 5000)  │
             │  • Start / Stop / Auto-restart Nodes │
             │  • Live 3-Camera Switcher (MJPEG)    │
             │  • Checkpoint (.pt) Selector & Logs  │
             └──────────────────────────────────────┘
```

---

## 📁 Project Directory Structure

Every directory contains its own `README.md` with setup instructions and technical details:

| Directory | Description | Documentation |
| :--- | :--- | :--- |
| **[`IsaacSim_Object_Detection/`](IsaacSim_Object_Detection/)** | Runtime deployment stack: `.usd` factory scenes, ROS 2 workspace, Franka ROS 2 controllers, Docker, and Web GUI | [`IsaacSim_Object_Detection/README.md`](IsaacSim_Object_Detection/README.md) |
| ├── [`ros2_ws/`](IsaacSim_Object_Detection/ros2_ws/) | ROS 2 package `isaac_conveyor_sorter` (`rt_detr_node`, `sorter_controller`) | [`ros2_ws/README.md`](IsaacSim_Object_Detection/ros2_ws/README.md) |
| ├── [`scripts/`](IsaacSim_Object_Detection/scripts/) | ROS 2 Franka controllers (`50 Hz`), DH kinematics (`franka_kinematics.py`), `cube_spawner.py`, and `start_web.sh` | [`scripts/README.md`](IsaacSim_Object_Detection/scripts/README.md) |
| ├── [`web_gui/`](IsaacSim_Object_Detection/web_gui/) | Web Dashboard server & UI for node lifecycle, `.pt` checkpoint switching, and 3-camera streaming | [`web_gui/README.md`](IsaacSim_Object_Detection/web_gui/README.md) |
| ├── [`usd/`](IsaacSim_Object_Detection/usd/) | OpenUSD factory scene `Convoyer_project.usd` with pre-wired ROS 2 Action Graphs | [`usd/README.md`](IsaacSim_Object_Detection/usd/README.md) |
| ├── [`models/`](IsaacSim_Object_Detection/models/) | `RT-DETR` weights (`best.pt`, `rtdetr-l.pt`) | [`models/README.md`](IsaacSim_Object_Detection/models/README.md) |
| └── [`docker/`](IsaacSim_Object_Detection/docker/) | `Dockerfile` and `docker-compose.yml` for containerized ROS 2 execution | [`docker/README.md`](IsaacSim_Object_Detection/docker/README.md) |
| **[`PickAndPlaceRL/`](PickAndPlaceRL/)** | **NVIDIA Isaac Lab 3.0** Deep RL training suite (Asymmetric PPO) across 4 Franka pick-and-place environments | [`PickAndPlaceRL/README.md`](PickAndPlaceRL/README.md) |
| **[`Latex/`](Latex/)** | Full scientific report (`.tex` and compiled `.pdf`) analyzing long-horizon reward shaping | [`Latex/README.md`](Latex/README.md) |
| **[`Markdown/`](Markdown/)** | Reward-design documentation and high-resolution ablation figures (`fig1` $\rightarrow$ `fig5`) | [`Markdown/README.md`](Markdown/README.md) |

*(Root-level plotting utilities for reproducing reward-landscape figures: `generate_report_figures.py`, `visualize_rewards.py`, `visualize_tanh_stages.py`, `visualize_additive_collapse.py`, `visualize_gated_additive.py`.)*

---

## 🚀 Quick Start

### 1. Run the Full Conveyor Line & Franka Arm via Web GUI
1. Open **NVIDIA Isaac Sim 6.0**, load `IsaacSim_Object_Detection/usd/Convoyer_project.usd`, and press **PLAY (▶)**.
2. Launch the Web Control Dashboard in a terminal:
   ```bash
   ./IsaacSim_Object_Detection/scripts/start_web.sh
   ```
3. Open **`http://localhost:5000`** in your browser:
   * Select a `.pt` checkpoint under **Tay máy Franka (Checkpoint)**.
   * Click **`▶ Start all`** to launch `RT-DETR Detector`, `Sorter Controller`, and `Franka Arm (RL)` simultaneously.
   * Switch live video feeds between **`Sorter (RT-DETR)`**, **`Franka Table Cam`**, and **`Franka Wrist Cam`**.

### 2. Train & Evaluate Deep RL Policies in Isaac Lab
```bash
conda activate env_isaaclab
cd PickAndPlaceRL

# Train on the continuous moving conveyor (2048 parallel GPU envs, fits 8 GB VRAM):
python scripts/train.py --task Isaac-Franka-PnP-Dynamic-Conveyor-v0 --headless

# Run the 100-trial independent evaluation (99.0% success rate):
python scripts/eval_dynamic_100.py
```

---

## 📊 Experimental Summary

| Reward Architecture (Isaac Lab PPO) | Wall Clearance Lift | Target Un-grasp | Full Task Completion |
| :--- | :---: | :---: | :---: |
| **1. Unconstrained Additive (`Isaac-Franka-PnP-Additive-v0`)** | 0.0% *(trapped at wall)* | 0.0% | **0.0%** |
| **2. Sequentially Gated (`Isaac-Franka-PnP-Gated-Additive-v0`)** | 80.7% | 0.0% *(Reward Cliff)* | **0.0%** |
| **3. Strictly Monotonic Staged (`Isaac-Franka-PnP-Rotate-v0`)** | 99.5% | 99.3% | **99.2%** |
| **4. Lead-Pursuit & Velocity-Matching (`Isaac-Franka-PnP-Dynamic-Conveyor-v0`)** | 100.0% | 99.0% | **99.0% (99/100)** |
