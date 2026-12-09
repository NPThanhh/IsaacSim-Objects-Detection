#!/usr/bin/env python3
"""Thin wrapper launching the unified ROS 2 Franka RL controller with the 47-dim Rotate-Release checkpoint."""

from pathlib import Path
import sys

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from franka_rl_dynamic_controller import REPO_ROOT, main

DEFAULT_STATIC_CKPT = str(
    REPO_ROOT / "PickAndPlaceRL/logs/rsl_rl/franka_pnp_rotate_release/2026-11-27_19-07-23/model_1999.pt"
)

if __name__ == "__main__":
    main(default_ckpt=DEFAULT_STATIC_CKPT)
