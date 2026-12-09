# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Linear Additive Reward Baseline (Ablation Study demonstrating Reward Cliff & Holding Local Optimum).

Instead of ``torch.where`` monotonic staged overrides, this module defines the classic textbook
multi-term linear sum:

    R_additive = w1*r_reach + w2*r_pre_open + w3*r_grasp + w4*r_lift + w5*r_to_target + w6*r_release

All scene geometry, physical grasp checks, and logged TensorBoard ``Metrics/*`` are kept 100%
identical to ``pickandplacerl`` for a fair 1-to-1 ablation comparison.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .utils import (
    CUBE_REST_Z,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
    as_torch,
    check_is_grasped,
    get_finger_width,
    get_target_pos_env,
    get_tcp_and_fingers_w,
    get_tcp_z_axis_w,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def reaching_cube(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Term 1: Smooth top-down proximity reward toward cube center (+2 mm Z clearance), in [0, 1]."""
    cube: RigidObject = env.scene[cube_cfg.name]
    origins = env.scene.env_origins

    tcp_pos_w, tcp_quat_w, _, _ = get_tcp_and_fingers_w(env, ee_frame_cfg)
    tcp_pos = tcp_pos_w - origins
    cube_pos = as_torch(cube.data.root_pos_w) - origins

    tcp_z_axis = get_tcp_z_axis_w(tcp_quat_w)
    cos_tilt = torch.clamp(-tcp_z_axis[:, 2], min=0.0, max=1.0)
    upright_factor = cos_tilt**2

    grasp_anchor = torch.stack([cube_pos[:, 0], cube_pos[:, 1], cube_pos[:, 2] + 0.002], dim=-1)
    d_tcp_cube = torch.linalg.norm(tcp_pos - grasp_anchor, dim=-1)
    return (1.0 - torch.tanh(5.0 * d_tcp_cube)) * upright_factor


def open_before_grasp(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Term 2: Encourage wide-open fingers while approaching from > 2.5 cm away, in [0, 1]."""
    cube: RigidObject = env.scene[cube_cfg.name]
    tcp_pos_w, _, _, _ = get_tcp_and_fingers_w(env, ee_frame_cfg)
    cube_pos_w = as_torch(cube.data.root_pos_w)

    d_tcp_cube = torch.linalg.norm(tcp_pos_w - cube_pos_w, dim=-1)
    finger_width = get_finger_width(env, robot_cfg)
    open_ratio = torch.clamp(finger_width / 0.08, 0.0, 1.0)
    return (d_tcp_cube > 0.025).float() * open_ratio


def grasping_cube(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
    table_pick_z: float = CUBE_REST_Z,
    cube_size: float = CUBE_SIZE,
) -> torch.Tensor:
    """Term 3: Binary reward for holding an active opposing-finger grasp, in {0, 1}.

    Also records identical ``Metrics/*`` telemetry as ``pickandplacerl`` for direct TensorBoard comparison.
    """
    cube: RigidObject = env.scene[cube_cfg.name]
    origins = env.scene.env_origins

    tcp_pos_w, _, _, _ = get_tcp_and_fingers_w(env, ee_frame_cfg)
    tcp_pos = tcp_pos_w - origins
    cube_pos = as_torch(cube.data.root_pos_w) - origins
    cube_lin_vel = as_torch(cube.data.root_lin_vel_w)
    cube_ang_vel = as_torch(cube.data.root_ang_vel_w)
    finger_width = get_finger_width(env, robot_cfg)
    target = get_target_pos_env(env, target_pos)

    is_grasped = check_is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg, cube_size=cube_size)

    # Identical ground-truth evaluation metrics as staged reward
    xy_dist_target = torch.linalg.norm(cube_pos[:, :2] - target[:, :2], dim=-1)
    at_target_zone = (xy_dist_target < 0.035) & (torch.abs(cube_pos[:, 2] - target[:, 2]) < 0.016)
    speed = torch.linalg.norm(cube_lin_vel, dim=-1) + 0.2 * torch.linalg.norm(cube_ang_vel, dim=-1)
    is_released_cleanly = at_target_zone & (~is_grasped) & (speed < 0.035) & (finger_width > 0.065)
    retract_height = torch.clamp((tcp_pos[:, 2] - (target[:, 2] + 0.02)) / 0.08, 0.0, 1.0)
    task_completed = is_released_cleanly & (retract_height > 0.60)

    if not hasattr(env, "_ep_task_completed"):
        env._ep_task_completed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._ep_task_completed |= task_completed

    fwd_mask = ~getattr(env, "_is_reverse_env", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    lifted_fwd = is_grasped & (cube_pos[:, 2] > (table_pick_z + 0.025)) & fwd_mask
    fwd_denom = fwd_mask.float().sum().clamp(min=1.0)

    log_dict = env.extras.setdefault("log", {})
    log_dict["Metrics/grasped_frac"] = is_grasped.float().mean()
    log_dict["Metrics/fwd_lifted_frac"] = lifted_fwd.float().sum() / fwd_denom
    log_dict["Metrics/at_target_frac"] = at_target_zone.float().mean()
    log_dict["Metrics/released_cleanly_frac"] = is_released_cleanly.float().mean()
    log_dict["Metrics/forward_success_ema"] = float(getattr(env, "_forward_success_ema", 0.0))

    return is_grasped.float()


def lifting_cube(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    table_pick_z: float = CUBE_REST_Z,
    lift_clear_z: float = 0.100,
    cube_size: float = CUBE_SIZE,
) -> torch.Tensor:
    """Term 4: Continuous lift reward up to +10 cm while grasping cube, in [0, 1]."""
    cube: RigidObject = env.scene[cube_cfg.name]
    cube_pos = as_torch(cube.data.root_pos_w) - env.scene.env_origins
    is_grasped = check_is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg, cube_size=cube_size)

    lift_progress = torch.clamp((cube_pos[:, 2] - table_pick_z) / lift_clear_z, 0.0, 1.0)
    return is_grasped.float() * lift_progress


def cube_to_target(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
) -> torch.Tensor:
    """Term 5: Direct straight-line distance shaping pulling cube toward TargetSlot, in (0, 1]."""
    cube: RigidObject = env.scene[cube_cfg.name]
    cube_pos = as_torch(cube.data.root_pos_w) - env.scene.env_origins
    target = get_target_pos_env(env, target_pos)

    d_cube_target = torch.linalg.norm(cube_pos - target, dim=-1)
    return 1.0 - torch.tanh(3.0 * d_cube_target)


def release_at_target(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
    cube_size: float = CUBE_SIZE,
) -> torch.Tensor:
    """Term 6: Reward opening gripper when cube is inside TargetSlot, in [0, 1]."""
    cube: RigidObject = env.scene[cube_cfg.name]
    cube_pos = as_torch(cube.data.root_pos_w) - env.scene.env_origins
    target = get_target_pos_env(env, target_pos)

    xy_dist_target = torch.linalg.norm(cube_pos[:, :2] - target[:, :2], dim=-1)
    at_target_zone = (xy_dist_target < 0.035) & (torch.abs(cube_pos[:, 2] - target[:, 2]) < 0.016)

    is_grasped = check_is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg, cube_size=cube_size)
    finger_width = get_finger_width(env, robot_cfg)
    open_ratio = torch.clamp(finger_width / 0.08, 0.0, 1.0)

    return at_target_zone.float() * (~is_grasped).float() * open_ratio


def arm_action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize rate of change on ARM actions only (excludes binary gripper action[-1])."""
    arm_act = env.action_manager.action[:, :-1]
    arm_prev = env.action_manager.prev_action[:, :-1]
    return torch.sum(torch.square(arm_act - arm_prev), dim=1)


def arm_nullspace_posture_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["panda_joint[5-7]"]),
) -> torch.Tensor:
    """Light regularization keeping wrist joints away from hard limits during 90-deg rotation."""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_pos = as_torch(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    default_pos = as_torch(robot.data.default_joint_pos)[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_pos - default_pos), dim=-1)
