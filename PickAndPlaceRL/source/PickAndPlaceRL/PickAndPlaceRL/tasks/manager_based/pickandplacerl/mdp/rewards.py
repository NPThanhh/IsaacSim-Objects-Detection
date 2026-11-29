# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Strictly Monotonic Staged Override Reward with Anti-Jamming & Steep Lift Gradient."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

from .utils import (
    CUBE_REST_Z,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
    as_torch,
    check_is_grasped,
    compute_opposing_finger_cos,
    get_finger_width,
    get_target_pos_env,
    get_tcp_and_fingers_w,
    get_tcp_z_axis_w,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def compute_pnp_rotate_release_reward(
    tcp_pos: torch.Tensor,         # (N, 3) TCP position in env-local frame
    tcp_z_axis: torch.Tensor,      # (N, 3) EEF Z-axis in world frame ([0, 0, -1] when top-down)
    finger_width: torch.Tensor,    # (N,)   Total opening of 2 Franka fingers in [0.0, 0.08] m
    cos_opposing: torch.Tensor,    # (N,)   Cosine of angle between left/right finger vectors around cube
    cube_pos: torch.Tensor,        # (N, 3) Cube center position in env-local frame
    cube_lin_vel: torch.Tensor,    # (N, 3) Cube linear velocity (m/s)
    cube_ang_vel: torch.Tensor,    # (N, 3) Cube angular velocity (rad/s)
    target_pos: torch.Tensor,      # (N, 3) Target placement center on side table B in env-local frame
    is_grasped: torch.Tensor,      # (N,)   Bool tensor for active opposing-finger grasp (requires cmd < 0)
    gripper_cmd: torch.Tensor,     # (N,)   Raw gripper action (< 0 closing, >= 0 opening)
    cube_size: float = CUBE_SIZE,
    table_pick_z: float = CUBE_REST_Z,
    lift_clear_z: float = 0.100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """5-stage strictly monotonic override reward:
      - Stage 1a [0.00, 1.65): Reach cube center (z >= cube_z) with open gripper + top-down alignment
      - Stage 1b [1.65, 2.20]: Cube inside open jaws -> reward commanding close (cmd < 0) & squeezing
      - Stage 2  [2.25, 4.25): Grasped -> small base (2.25, no free camping!) + steep lift reward up to +10 cm
      - Stage 3  [4.25, 5.85): Lifted -> rotate 90 deg via high waypoint (target_z + 10 cm) to target
      - Stage 4  [6.10, 8.95): At target zone -> decelerate to static (r_static > 0.7) & ungrasp (cmd >= 0)
      - Stage 5  [9.10, 10.0]: Cleanly released -> vertical retract +8 cm above placed cube & hold
    """
    cos_tilt = torch.clamp(-tcp_z_axis[:, 2], min=0.0, max=1.0)
    upright_factor = cos_tilt**2

    # --- STAGE 1a & 1b: REACH CUBE (NO TABLE SCRAPING) -> IN-JAW SQUEEZE [0.00 -> 2.20] ---
    # Aim TCP slightly at/above cube center (cube_z + 2 mm) so fingers don't jam into the conveyor surface
    grasp_anchor = torch.stack([cube_pos[:, 0], cube_pos[:, 1], cube_pos[:, 2] + 0.002], dim=-1)
    diff_tcp = tcp_pos - grasp_anchor
    d_tcp_cube = torch.linalg.norm(diff_tcp, dim=-1)
    xy_tcp_cube = torch.linalg.norm(diff_tcp[:, :2], dim=-1)
    z_tcp_cube = torch.abs(tcp_pos[:, 2] - cube_pos[:, 2])

    r_reach = 1.30 * (1.0 - torch.tanh(5.0 * d_tcp_cube))
    open_ratio = torch.clamp(finger_width / 0.08, 0.0, 1.0)

    in_jaw_box = (xy_tcp_cube < 0.020) & (z_tcp_cube < 0.016) & (cos_opposing < -0.55)
    squeeze_denom = max(0.08 - cube_size, 0.01)
    close_progress = 1.0 - torch.clamp((finger_width - cube_size) / squeeze_denom, 0.0, 1.0)
    actively_closing_f = (gripper_cmd < 0.0).float()

    r_grip_stage1 = torch.where(
        in_jaw_box,
        0.35 + 0.20 * actively_closing_f + 0.35 * actively_closing_f * close_progress,
        0.35 * open_ratio,
    )
    reward = (r_reach + r_grip_stage1) * upright_factor

    # --- STAGE 2 & 3: GRASP -> STEEP LIFT -> ROTATE 90 DEG VIA HIGH WAYPOINT [2.25 -> 5.85) ---
    # Base on table is 2.25 (just +0.05 above Stage 1b max 2.20), so camping on the conveyor yields almost
    # nothing compared to lifting +3..10 cm (which immediately jumps reward to 3.20..4.25 -> 5.85)!
    height_above_pick = torch.clamp(cube_pos[:, 2] - table_pick_z, min=0.0)
    lift_progress = 0.60 * torch.tanh(22.0 * height_above_pick) + 0.40 * torch.clamp(
        height_above_pick / lift_clear_z, 0.0, 1.0
    )
    up_vel_bonus = torch.where(
        height_above_pick < 0.07,
        0.30 * torch.clamp(cube_lin_vel[:, 2] / 0.15, 0.0, 1.0),
        torch.zeros_like(height_above_pick),
    )

    xy_dist_target = torch.linalg.norm(cube_pos[:, :2] - target_pos[:, :2], dim=-1)
    desired_z = torch.where(xy_dist_target > 0.06, target_pos[:, 2] + lift_clear_z, target_pos[:, 2])
    waypoint_pos = torch.stack([target_pos[:, 0], target_pos[:, 1], desired_z], dim=-1)

    d_cube_waypoint = torch.linalg.norm(cube_pos - waypoint_pos, dim=-1)
    r_transport = 1.0 - torch.tanh(3.0 * d_cube_waypoint)
    transport_gate = torch.clamp((height_above_pick - 0.015) / 0.045, 0.0, 1.0)

    stage_grasp_transport = (
        2.25
        + up_vel_bonus
        + (1.85 * lift_progress + 1.65 * transport_gate * r_transport) * (0.80 + 0.20 * upright_factor)
    )
    reward = torch.where(is_grasped, stage_grasp_transport, reward)

    # --- STAGE 4: AT TARGET ZONE -> STATIC & UNGRASP (RELEASE) [6.10 -> 8.95) ---
    at_target_zone = (xy_dist_target < 0.035) & (torch.abs(cube_pos[:, 2] - target_pos[:, 2]) < 0.016)

    speed = torch.linalg.norm(cube_lin_vel, dim=-1) + 0.2 * torch.linalg.norm(cube_ang_vel, dim=-1)
    r_static = 1.0 - torch.tanh(8.0 * speed)
    r_ungrasp = 0.5 * open_ratio + 0.5 * (~is_grasped).float()

    stage_release = 6.10 + 1.45 * r_static + 1.40 * (r_static > 0.70).float() * r_ungrasp
    reward = torch.where(at_target_zone, stage_release, reward)

    # --- STAGE 5: SAFE VERTICAL RETRACT & HOLD [9.10 -> 10.00] ---
    is_released_cleanly = at_target_zone & (~is_grasped) & (speed < 0.035) & (finger_width > 0.065)
    retract_height = torch.clamp((tcp_pos[:, 2] - (target_pos[:, 2] + 0.02)) / 0.08, 0.0, 1.0)
    stage_retract = 9.10 + 0.90 * retract_height
    reward = torch.where(is_released_cleanly, stage_retract, reward)

    task_completed = is_released_cleanly & (retract_height > 0.60)
    return reward, at_target_zone, is_released_cleanly, task_completed


def pnp_rotate_release_staged_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
    table_pick_z: float = CUBE_REST_Z,
    lift_clear_z: float = 0.100,
    cube_size: float = CUBE_SIZE,
) -> torch.Tensor:
    """Manager-based wrapper around ``compute_pnp_rotate_release_reward`` with detailed stage telemetry."""
    cube: RigidObject = env.scene[cube_cfg.name]
    origins = env.scene.env_origins

    tcp_pos_w, tcp_quat_w, left_pos_w, right_pos_w = get_tcp_and_fingers_w(env, ee_frame_cfg)
    cube_pos_w = as_torch(cube.data.root_pos_w)

    tcp_pos = tcp_pos_w - origins
    tcp_z_axis = get_tcp_z_axis_w(tcp_quat_w)
    finger_width = get_finger_width(env, robot_cfg)
    cos_opposing = compute_opposing_finger_cos(cube_pos_w, left_pos_w, right_pos_w)

    cube_pos = cube_pos_w - origins
    cube_lin_vel = as_torch(cube.data.root_lin_vel_w)
    cube_ang_vel = as_torch(cube.data.root_ang_vel_w)
    target = get_target_pos_env(env, target_pos)

    is_grasped = check_is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg, cube_size=cube_size)
    gripper_cmd = env.action_manager.action[:, -1]

    reward, at_target_zone, is_released_cleanly, task_completed = compute_pnp_rotate_release_reward(
        tcp_pos=tcp_pos,
        tcp_z_axis=tcp_z_axis,
        finger_width=finger_width,
        cos_opposing=cos_opposing,
        cube_pos=cube_pos,
        cube_lin_vel=cube_lin_vel,
        cube_ang_vel=cube_ang_vel,
        target_pos=target,
        is_grasped=is_grasped,
        gripper_cmd=gripper_cmd,
        cube_size=cube_size,
        table_pick_z=table_pick_z,
        lift_clear_z=lift_clear_z,
    )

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
    return reward


def arm_action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize rate of change on ARM actions only (excludes binary gripper action[-1])."""
    arm_act = env.action_manager.action[:, :-1]
    arm_prev = env.action_manager.prev_action[:, :-1]
    return torch.sum(torch.square(arm_act - arm_prev), dim=1)


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a scalar target value."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = wrap_to_pi(as_torch(asset.data.joint_pos)[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(joint_pos - target), dim=1)


def arm_nullspace_posture_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["panda_joint[5-7]"]),
) -> torch.Tensor:
    """Light regularization keeping wrist joints away from hard limits during 90-deg rotation."""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_pos = as_torch(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    default_pos = as_torch(robot.data.default_joint_pos)[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_pos - default_pos), dim=-1)
