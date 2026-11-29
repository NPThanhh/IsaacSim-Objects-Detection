# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Lead-Pursuit + Velocity-Matched 5-Stage Monotonic Reward for Moving-Conveyor Pick-and-Place."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from .utils import (
    CUBE_REST_Z,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
    MISS_Y_LIMIT,
    as_torch,
    check_is_grasped,
    compute_opposing_finger_cos,
    get_finger_width,
    get_hand_lin_vel_w,
    get_target_pos_env,
    get_tcp_and_fingers_w,
    get_tcp_z_axis_w,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv


def compute_dynamic_conveyor_pnp_reward(
    tcp_pos: torch.Tensor,         # (N, 3) TCP position in env-local frame
    tcp_lin_vel: torch.Tensor,     # (N, 3) Hand linear velocity in world frame (m/s)
    tcp_z_axis: torch.Tensor,      # (N, 3) EEF Z-axis in world frame ([0, 0, -1] when top-down)
    finger_width: torch.Tensor,    # (N,)   Total opening of 2 Franka fingers in [0.0, 0.08] m
    cos_opposing: torch.Tensor,    # (N,)   Cosine of angle between left/right finger vectors around cube
    cube_pos: torch.Tensor,        # (N, 3) Cube center position in env-local frame
    cube_lin_vel: torch.Tensor,    # (N, 3) Cube linear velocity (m/s)
    cube_ang_vel: torch.Tensor,    # (N, 3) Cube angular velocity (rad/s)
    target_pos: torch.Tensor,      # (N, 3) Target placement center on +Y exit belt in env-local frame
    is_grasped: torch.Tensor,      # (N,)   Bool tensor for active opposing-finger grasp (requires cmd < 0)
    gripper_cmd: torch.Tensor,     # (N,)   Raw gripper action (< 0 closing, >= 0 opening)
    cube_size: float = CUBE_SIZE,
    table_pick_z: float = CUBE_REST_Z,
    lift_clear_z: float = 0.110,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """5-stage strictly monotonic reward with Lead-Pursuit & Velocity-Matching for moving conveyors:
      - Stage 1a [0.00, 1.65): Lead-pursuit intercept (cube_pos + 0.12 * v_cube) + safe return arc + open jaws
      - Stage 1b [1.65, 2.25]: In-jaw velocity matching (v_tcp_xy ~ v_cube_xy) & active squeeze closure
      - Stage 2  [2.30, 4.25): Grasped -> steep lift gradient + upward velocity boost off moving belt
      - Stage 3  [4.25, 5.85): Lifted -> rotate 90 deg via high waypoint (target_z + 11 cm) to exit belt
      - Stage 4  [6.10, 8.95): At target zone -> decelerate to static (r_static > 0.7) & ungrasp
      - Stage 5  [9.10, 10.0]: Cleanly released -> vertical retract +8 cm above placed cube & hold
    """
    cos_tilt = torch.clamp(-tcp_z_axis[:, 2], min=0.0, max=1.0)
    upright_factor = cos_tilt**2

    # --- STAGE 1a: LEAD-PURSUIT REACH & SAFE RETURN ARC [0.00 -> 1.65) ---
    # Predict cube XY 0.12s ahead along conveyor (+Y) so TCP intercepts front-to-center rather than chasing tail
    lead_xy = cube_pos[:, :2] + 0.12 * cube_lin_vel[:, :2]
    lead_xy = torch.stack(
        [lead_xy[:, 0].clamp(0.36, 0.62), lead_xy[:, 1].clamp(-0.28, 0.28)],
        dim=-1,
    )
    xy_dist_lead = torch.linalg.norm(tcp_pos[:, :2] - lead_xy, dim=-1)
    # Keep TCP elevated (>= 14 cm) while swinging empty-handed from +Y exit belt back toward +X pick belt
    desired_reach_z = torch.where(xy_dist_lead > 0.14, table_pick_z + 0.10, cube_pos[:, 2] + 0.002)
    lead_anchor = torch.stack([lead_xy[:, 0], lead_xy[:, 1], desired_reach_z], dim=-1)

    d_tcp_lead = torch.linalg.norm(tcp_pos - lead_anchor, dim=-1)
    r_reach = 1.30 * (1.0 - torch.tanh(4.5 * d_tcp_lead))
    open_ratio = torch.clamp(finger_width / 0.08, 0.0, 1.0)

    # --- STAGE 1b: VELOCITY-MATCHED IN-JAW SQUEEZE [1.65 -> 2.25] ---
    xy_tcp_cube = torch.linalg.norm(tcp_pos[:, :2] - cube_pos[:, :2], dim=-1)
    z_tcp_cube = torch.abs(tcp_pos[:, 2] - cube_pos[:, 2])
    in_jaw_box = (xy_tcp_cube < 0.022) & (z_tcp_cube < 0.018) & (cos_opposing < -0.50)

    vel_err_xy = torch.linalg.norm(tcp_lin_vel[:, :2] - cube_lin_vel[:, :2], dim=-1)
    r_vel_match = torch.exp(-5.0 * vel_err_xy)

    squeeze_denom = max(0.08 - cube_size, 0.01)
    close_progress = 1.0 - torch.clamp((finger_width - cube_size) / squeeze_denom, 0.0, 1.0)
    actively_closing_f = (gripper_cmd < 0.0).float()

    r_grip_stage1 = torch.where(
        in_jaw_box,
        0.35 + 0.15 * r_vel_match + 0.18 * actively_closing_f + 0.27 * actively_closing_f * close_progress,
        0.35 * open_ratio,
    )
    reward = (r_reach + r_grip_stage1) * upright_factor

    # --- STAGE 2 & 3: GRASP -> STEEP LIFT -> ROTATE 90 DEG VIA HIGH WAYPOINT [2.30 -> 5.85) ---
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
        2.30
        + up_vel_bonus
        + (1.80 * lift_progress + 1.65 * transport_gate * r_transport) * (0.80 + 0.20 * upright_factor)
    )
    reward = torch.where(is_grasped, stage_grasp_transport, reward)

    # --- STAGE 4: AT TARGET ZONE -> STATIC & UNGRASP (RELEASE) [6.10 -> 8.95) ---
    at_target_zone = (xy_dist_target < 0.038) & (torch.abs(cube_pos[:, 2] - target_pos[:, 2]) < 0.018)

    speed = torch.linalg.norm(cube_lin_vel, dim=-1) + 0.2 * torch.linalg.norm(cube_ang_vel, dim=-1)
    r_static = 1.0 - torch.tanh(8.0 * speed)
    r_ungrasp = 0.5 * open_ratio + 0.5 * (~is_grasped).float()

    stage_release = 6.10 + 1.45 * r_static + 1.40 * (r_static > 0.70).float() * r_ungrasp
    reward = torch.where(at_target_zone, stage_release, reward)

    # --- STAGE 5: SAFE VERTICAL RETRACT & HOLD [9.10 -> 10.00] ---
    is_released_cleanly = at_target_zone & (~is_grasped) & (speed < 0.035) & (finger_width > 0.067)
    retract_height = torch.clamp((tcp_pos[:, 2] - (target_pos[:, 2] + 0.02)) / 0.08, 0.0, 1.0)
    stage_retract = 9.10 + 0.90 * retract_height
    reward = torch.where(is_released_cleanly, stage_retract, reward)

    task_completed = is_released_cleanly & (retract_height > 0.60)
    return reward, at_target_zone, is_released_cleanly, task_completed


def dynamic_conveyor_pnp_reward(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
    table_pick_z: float = CUBE_REST_Z,
    lift_clear_z: float = 0.110,
    cube_size: float = CUBE_SIZE,
) -> torch.Tensor:
    """Manager-based wrapper around ``compute_dynamic_conveyor_pnp_reward`` with telemetry."""
    cube: RigidObject = env.scene[cube_cfg.name]
    origins = env.scene.env_origins

    tcp_pos_w, tcp_quat_w, left_pos_w, right_pos_w = get_tcp_and_fingers_w(env, ee_frame_cfg)
    cube_pos_w = as_torch(cube.data.root_pos_w)

    tcp_pos = tcp_pos_w - origins
    tcp_lin_vel = get_hand_lin_vel_w(env, robot_cfg)
    tcp_z_axis = get_tcp_z_axis_w(tcp_quat_w)
    finger_width = get_finger_width(env, robot_cfg)
    cos_opposing = compute_opposing_finger_cos(cube_pos_w, left_pos_w, right_pos_w)

    cube_pos = cube_pos_w - origins
    cube_lin_vel = as_torch(cube.data.root_lin_vel_w)
    cube_ang_vel = as_torch(cube.data.root_ang_vel_w)
    target = get_target_pos_env(env, target_pos)

    is_grasped = check_is_grasped(env, robot_cfg, ee_frame_cfg, cube_cfg, cube_size=cube_size)
    gripper_cmd = env.action_manager.action[:, -1]

    reward, at_target_zone, is_released_cleanly, task_completed = compute_dynamic_conveyor_pnp_reward(
        tcp_pos=tcp_pos,
        tcp_lin_vel=tcp_lin_vel,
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


def arm_nullspace_posture_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["panda_joint[5-7]"]),
) -> torch.Tensor:
    """Light regularization keeping wrist joints away from hard limits during 90-deg rotation."""
    robot: Articulation = env.scene[asset_cfg.name]
    joint_pos = as_torch(robot.data.joint_pos)[:, asset_cfg.joint_ids]
    default_pos = as_torch(robot.data.default_joint_pos)[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_pos - default_pos), dim=-1)


def cube_missed_on_conveyor(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    miss_y_limit: float = MISS_Y_LIMIT,
) -> torch.Tensor:
    """Terminate episode if ungrasped cube drifts past ``miss_y_limit`` along +Y on the input conveyor."""
    cube: RigidObject = env.scene[cube_cfg.name]
    cube_pos = as_torch(cube.data.root_pos_w) - env.scene.env_origins
    on_pick_side = cube_pos[:, 0] > 0.25
    past_window = cube_pos[:, 1] > miss_y_limit
    is_grasped = check_is_grasped(env, cube_cfg=cube_cfg)
    return on_pick_side & past_window & (~is_grasped)
