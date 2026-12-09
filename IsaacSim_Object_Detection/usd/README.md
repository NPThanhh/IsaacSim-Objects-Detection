# 🎬 usd — NVIDIA Isaac Sim 6.0 OpenUSD Scenes

Contains the OpenUSD simulation scenes (tracked with **Git LFS**).

## Scenes
* **`Convoyer_project.usd`**: Primary factory scene featuring the multi-branch conveyor line, upstream RGB camera + `Sorter` diverter, and the **Franka Emika Panda** pick-and-place station (`/World/Franka_Station/factory_franka`).
  * **VLA Dual-Camera Rig (`224x224`):**
    * `panda_link0/table_cam`: Wide-angle overhead camera (`Focal Length = 16.0`, `Translate = [1.30, 0.05, 0.82]`, `Orient = [0.0, 52.0, 90.0]`) covering both the $+X$ input belt and $+Y$ exit belt.
    * `panda_hand/wrist_cam`: Front-mounted `eye-in-hand` camera (`Translate = [0.08, 0.0, 0.035]`, `Orient = [180.0, 35.0, -90.0]`) looking directly between the fingertips.
  * **Pre-wired ROS 2 OmniGraph Action Graphs:**
    * `/Graph/ROS_Camera`: Publishes `/rgb` for `RT-DETR`.
    * `/Graph/ROS_FrankaJoints`: Publishes `/franka/joint_states` and subscribes to `/franka/joint_command` via `ArticulationController`.
    * `/Graph/ROS_FrankaTableCam` & `/Graph/ROS_FrankaWristCam`: Stream `224x224` RGB images for the Franka station.
    * `/Graph/ROS_FrankaCubesTF`: Computes cube transforms relative to `panda_link0` and publishes `/franka/cubes_tf`.
* **`test_policy.usd`**: Minimal standalone scene for quick single-station policy checks.
