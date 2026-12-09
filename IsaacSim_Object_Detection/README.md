# 🏭 IsaacSim Object Detection, Conveyor Sorter & Franka ROS 2 Control

Full-line factory deployment stack on **NVIDIA Isaac Sim 6.0** and **ROS 2 Jazzy**, integrating:
* **Real-time `RT-DETR` Object Detection & `Sorter` Diverter Control** (`0°`, `+45°`, `-45°`).
* **50 Hz Franka Emika Panda Deep RL Manipulation** (auto-supporting both **50-dim** moving-conveyor and **47-dim** static checkpoints) communicating 100% over **ROS 2 OmniGraph Action Graphs** — zero Script Editor boilerplate required.
* **Web Control Dashboard (`http://localhost:5000`)** to start/stop/restart ROS 2 nodes, select `.pt` checkpoints, switch between 3 live cameras, and toggle `.npz` demo recording for **VLA (`SmolVLA` / `GR00T`)** fine-tuning.

---

## 📁 Subdirectories

| Directory | Purpose | Documentation |
| :--- | :--- | :--- |
| [`ros2_ws/`](ros2_ws/) | ROS 2 workspace containing `isaac_conveyor_sorter` (`rt_detr_node`, `sorter_controller`) | [`ros2_ws/README.md`](ros2_ws/README.md) |
| [`scripts/`](scripts/) | ROS 2 Franka controllers, shared kinematics (`franka_kinematics.py`), `cube_spawner.py`, and `start_web.sh` | [`scripts/README.md`](scripts/README.md) |
| [`web_gui/`](web_gui/) | HTTP + ROS 2 bridge server and browser control dashboard (port `5000`) | [`web_gui/README.md`](web_gui/README.md) |
| [`usd/`](usd/) | OpenUSD factory scene `Convoyer_project.usd` (conveyors, Sorter, Franka station, 3 cameras & Action Graphs) | [`usd/README.md`](usd/README.md) |
| [`models/`](models/) | `RT-DETR` object detection weights (`best.pt`, `rtdetr-l.pt`) | [`models/README.md`](models/README.md) |
| [`docker/`](docker/) | Docker setup for containerized ROS 2 deployment | [`docker/README.md`](docker/README.md) |
| [`docs/`](docs/) | Scene USD prim reference (`scene_prims.txt`) and demo media | [`docs/README.md`](docs/README.md) |

---

## 📡 ROS 2 Topics (Action Graphs $\leftrightarrow$ Nodes)

| Topic | Message Type | Direction | Description |
| :--- | :--- | :--- | :--- |
| `/rgb` | `sensor_msgs/msg/Image` | Isaac Sim $\rightarrow$ `rtdetr_node` | Upstream conveyor RGB camera stream |
| `/detection/image` | `sensor_msgs/msg/Image` | `rtdetr_node` $\rightarrow$ `web_gui` | Annotated bounding-box frame stream |
| `/detection/result` | `std_msgs/msg/String` | `rtdetr_node` $\rightarrow$ `sorter_controller` | JSON detection payload (`class`, `confidence`, `bbox`) |
| `/sorter/joint_command` | `sensor_msgs/msg/JointState` | `sorter_controller` $\rightarrow$ Isaac Sim | Diverter angle command (`white: 0°`, `green: +45°`, `red: -45°`) |
| `/franka/joint_states` | `sensor_msgs/msg/JointState` | Isaac Sim $\rightarrow$ `franka_rl_controller` | 9-DoF Franka joint positions & velocities |
| `/franka/cubes_tf` | `tf2_msgs/msg/TFMessage` | Isaac Sim $\rightarrow$ `franka_rl_controller` | Cube poses expressed in `panda_link0` base frame |
| `/franka/joint_command` | `sensor_msgs/msg/JointState` | `franka_rl_controller` $\rightarrow$ Isaac Sim | 50 Hz target joint positions (radians for arm, meters for fingers) |
| `/franka/table_cam/rgb` | `sensor_msgs/msg/Image` | Isaac Sim $\rightarrow$ Web GUI / VLA | `224x224` RGB stream from overhead station camera |
| `/franka/wrist_cam/rgb` | `sensor_msgs/msg/Image` | Isaac Sim $\rightarrow$ Web GUI / VLA | `224x224` RGB stream from `panda_hand` wrist camera (`eye-in-hand`) |

---

## 🚀 Launch

1. Open `usd/Convoyer_project.usd` in **NVIDIA Isaac Sim 6.0** and press **PLAY (▶)**.
2. Start the Web Dashboard:
   ```bash
   ./scripts/start_web.sh
   ```
3. Open **`http://localhost:5000`** in your browser and click **`▶ Start all`**.
