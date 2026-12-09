# 🌐 web_gui — Real-Time Web Control Dashboard (Port 5000)

Lightweight browser dashboard (threaded Python `HTTPServer` + ROS 2 `rclpy` bridge + Vanilla JS/CSS) for operating the entire conveyor and Franka RL stack.

## Features
* **ROS 2 Process Management (`Nodes`):** Start, Stop, Restart, and auto-restart supervision for:
  1. `RT-DETR Detector`
  2. `Sorter Controller`
  3. `Franka Arm (RL)`
* **Checkpoint `.pt` Switcher & VLA Recorder:** Automatically discovers `model_*.pt` checkpoints under `PickAndPlaceRL/logs/rsl_rl/`; switching checkpoints hot-reloads the running Franka node. Includes a toggle for `.npz` VLA demo recording and a live episode counter.
* **Live 3-Camera MJPEG Viewer:** One-click switching between `Sorter (RT-DETR)`, `Franka Table Cam`, and `Franka Wrist Cam`.
* **Telemetry & Logs:** Live sorter angle gauge, per-color object counters, recent detections list, and color-coded SSE log streaming (`All`, `RT-DETR`, `Sorter`, `Franka`).

## Launch
```bash
# Recommended (sources conda & ROS 2 automatically):
../scripts/start_web.sh

# Or run directly inside an activated ROS 2 + env_rtdetr shell:
PORT=5000 python server.py
```
Open **`http://localhost:5000`** in your browser.
