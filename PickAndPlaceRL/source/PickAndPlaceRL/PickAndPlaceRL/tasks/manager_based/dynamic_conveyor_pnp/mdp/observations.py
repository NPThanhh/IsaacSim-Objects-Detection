# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Actor (50-dim with cube velocity) and Privileged Critic (60-dim) observations for Dynamic Conveyor PnP."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .utils import (
    DEFAULT_TARGET_POS,
    as_torch,
    check_is_grasped,
    get_finger_width,
    get_hand_lin_vel_w,
    get_target_pos_env,
    get_tcp_and_fingers_w,
)

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def ee_pos_env(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """End-effector TCP position (N, 3) in env-local coordinates."""
    tcp_pos_w, _, _, _ = get_tcp_and_fingers_w(env, ee_frame_cfg)
    return tcp_pos_w - env.scene.env_origins


def ee_quat_w(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """End-effector TCP orientation quaternion (N, 4) in (x, y, z, w)."""
    _, tcp_quat_w, _, _ = get_tcp_and_fingers_w(env, ee_frame_cfg)
    return tcp_quat_w


def gripper_width_obs(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Total opening width between Franka fingers (N, 1) in meters."""
    return get_finger_width(env, robot_cfg).unsqueeze(-1)


def cube_pos_env(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Cube center position (N, 3) in env-local coordinates."""
    cube: RigidObject = env.scene[cube_cfg.name]
    return as_torch(cube.data.root_pos_w) - env.scene.env_origins


def cube_quat_w(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Cube orientation quaternion (N, 4) in (x, y, z, w)."""
    cube: RigidObject = env.scene[cube_cfg.name]
    return as_torch(cube.data.root_quat_w)


def cube_lin_vel_w(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Cube linear velocity (N, 3) in world/env frame (included in Actor for Lead-Pursuit tracking!)."""
    cube: RigidObject = env.scene[cube_cfg.name]
    return as_torch(cube.data.root_lin_vel_w)


def eef_to_cube_vec(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Relative vector ``cube_pos - tcp_pos`` (N, 3)."""
    cube: RigidObject = env.scene[cube_cfg.name]
    tcp_pos_w, _, _, _ = get_tcp_and_fingers_w(env, ee_frame_cfg)
    return as_torch(cube.data.root_pos_w) - tcp_pos_w


def cube_to_target_vec(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
) -> torch.Tensor:
    """Relative vector ``target_pos - cube_pos`` (N, 3)."""
    cube_pos = cube_pos_env(env, cube_cfg)
    target = get_target_pos_env(env, target_pos)
    return target - cube_pos


# --- Privileged Critic-Only Observations ---


def cube_ang_vel_w(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Cube angular velocity (N, 3) in world frame."""
    cube: RigidObject = env.scene[cube_cfg.name]
    return as_torch(cube.data.root_ang_vel_w)


def eef_lin_vel_w(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """End-effector hand linear velocity (N, 3) in world frame."""
    return get_hand_lin_vel_w(env, robot_cfg)


def cube_is_grasped_obs(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Binary flag (N, 1) indicating physical opposing-finger grasp."""
    return check_is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg).float().unsqueeze(-1)


def target_pos_obs(
    env: ManagerBasedRLEnv,
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
) -> torch.Tensor:
    """Target slot position (N, 3) in env-local coordinates."""
    return get_target_pos_env(env, target_pos)
