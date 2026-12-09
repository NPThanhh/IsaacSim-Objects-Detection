# 📦 ros2_ws — ROS 2 Workspace (`isaac_conveyor_sorter`)

ROS 2 `ament_python` workspace (tested on **ROS 2 Humble / Iron / Jazzy**) handling real-time object detection and upstream diverter scheduling.

## Package Contents (`isaac_conveyor_sorter`)
* **`rt_detr_node.py`**:
  * Subscribes to `/rgb` from Isaac Sim and runs **Ultralytics RT-DETR** inference (auto-resolving `models/best.pt` or accepting `--model`).
  * Publishes annotated frames on `/detection/image` and JSON detections on `/detection/result`.
* **`sorter_controller.py`**:
  * Subscribes to `/detection/result`, applies temporal confirmation filtering (`CONFIRM_FRAMES = 3`), and schedules diverter actuation (`TRAVEL_DELAY = 2.0s`).
  * Publishes target diverter angles to `/sorter/joint_command` (`white: 0°`, `green: +45°`, `red: -45°`).
* **`launch/sorter_system.launch.py`**: Launches both nodes together.

## Build & Run
```bash
cd ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash

ros2 launch isaac_conveyor_sorter sorter_system.launch.py
```
