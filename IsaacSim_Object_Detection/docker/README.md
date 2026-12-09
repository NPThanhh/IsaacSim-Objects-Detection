# 🐳 docker — Containerized ROS 2 & RT-DETR Deployment

Docker configuration for running the ROS 2 perception, sorter, and Web GUI stack in an isolated GPU container alongside Isaac Sim on the host.

## Files
* **`Dockerfile`**: Builds the ROS 2 + Ultralytics + OpenCV environment and compiles `ros2_ws`.
* **`docker-compose.yml`**: Configures `--net=host` networking (for direct DDS discovery with Isaac Sim) and NVIDIA GPU passthrough.

## Usage
```bash
cd docker
docker compose up --build
```
