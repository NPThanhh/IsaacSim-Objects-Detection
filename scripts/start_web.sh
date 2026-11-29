#!/usr/bin/env bash
# Quick launcher for IsaacSim Objects Detection & Sorter Web GUI

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

# Activate Conda environment: env_rtdetr
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate env_rtdetr

# Source ROS 2 Jazzy & local workspace if built
source /opt/ros/jazzy/setup.bash
if [ -f "$ROOT_DIR/ros2_ws/install/setup.bash" ]; then
    source "$ROOT_DIR/ros2_ws/install/setup.bash"
fi

echo "=========================================================="
echo " Starting IsaacSim Objects Detection & Sorter Web GUI..."
echo " Conda environment: env_rtdetr"
echo " ROS 2: Jazzy (package: isaac_conveyor_sorter)"
echo " Open your browser at: http://localhost:5000"
echo "=========================================================="

python "$ROOT_DIR/web_gui/server.py"
