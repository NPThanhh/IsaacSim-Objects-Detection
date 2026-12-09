#!/usr/bin/env python3
"""Entrypoint forwarding directly to the canonical ROS 2 package node."""

from pathlib import Path
import sys

_PKG = Path(__file__).resolve().parent / "IsaacSim_Object_Detection/ros2_ws/src/isaac_conveyor_sorter"
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from isaac_conveyor_sorter.rt_detr_node import main

if __name__ == "__main__":
    main()
