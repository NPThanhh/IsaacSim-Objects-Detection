# 📜 scripts — Franka ROS 2 Controllers, Kinematics & Launchers

Contains the external ROS 2 manipulation controllers (communicating with Isaac Sim via Action Graphs), shared Franka kinematics/policy utilities, the Web GUI launcher, and a fixed-pool cube spawner.

## Files
* **`start_web.sh`**: Activates `conda (env_rtdetr)` + `ROS 2 Jazzy` and starts the Web Dashboard at `http://localhost:5000`.
* **`franka_kinematics.py`**: Shared library used across all Franka controllers:
  * Denavit-Hartenberg forward kinematics (`franka_tcp_pose`) and $6 \times 7$ geometric Jacobian (`franka_fk_and_jacobian`) in `panda_link0` frame.
  * Symmetric cube quaternion canonicalization (`canonical_cube_quat`) and ROS 2 image decoding (`ros_img_to_rgb`).
  * `FrankaActorPolicy`: Auto-detects observation dimension (**50-dim** dynamic or **47-dim** static) directly from the `.pt` checkpoint.
* **`franka_rl_dynamic_controller.py`**: Unified **50 Hz** ROS 2 RL controller:
  * Subscribes to `/franka/joint_states` + `/franka/cubes_tf` and publishes `/franka/joint_command`.
  * Automatically resets tracking state when Isaac Sim timeline restarts (`STOP` $\rightarrow$ `PLAY`).
  * Built-in `.npz` episode recorder (`--record-dir`, `--target-color`) for downstream VLA training.
* **`franka_rl_controller.py`**: Thin CLI entrypoint defaulting to the 47-dim static rotate-release checkpoint (`model_1999.pt`).
* **`franka_policy_controller.py`**: Compact **20 Hz** ROS 2 controller for Robomimic BC-RNN policies (`Differential IK`).
* **`cube_spawner.py`**: Optional Isaac Sim Script Editor utility using a **fixed circular pool of 28 cubes** in randomized colors (`white`, `green`, `red`) to prevent USD memory/prim leaks.

## Standalone CLI Usage
```bash
conda activate env_rtdetr
source /opt/ros/jazzy/setup.bash

# Run default 50-dim moving-conveyor controller (model_2499.pt):
python scripts/franka_rl_dynamic_controller.py

# Use a specific checkpoint and record VLA demonstrations:
python scripts/franka_rl_dynamic_controller.py --checkpoint /path/to/model.pt --record-dir ../vla_raw_npz --target-color random
```
