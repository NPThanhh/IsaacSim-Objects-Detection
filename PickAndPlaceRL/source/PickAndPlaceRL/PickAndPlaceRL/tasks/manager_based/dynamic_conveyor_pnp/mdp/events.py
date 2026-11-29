# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Moving-conveyor physics transport & 3-mode reset (Ambush + Return-from-Place + Hover-Reverse)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .utils import (
    BELT_SPEED_RANGE,
    CUBE_MAX_YAW,
    CUBE_REST_Z,
    CUBE_SIZE,
    CUBE_SPAWN_X,
    CUBE_SPAWN_Y_READY,
    CUBE_SPAWN_Y_RETURN,
    DEFAULT_TARGET_POS,
    as_torch,
    check_is_grasped,
    solve_franka_topdown_ik,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def step_moving_conveyor_belt(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    rest_z: float = CUBE_REST_Z,
) -> None:
    """GPU-vectorized continuous conveyor traction pushing ungrasped cubes on the input belt along +Y."""
    belt_speeds = getattr(env, "_conveyor_belt_speed", None)
    if belt_speeds is None:
        return

    cube: RigidObject = env.scene[cube_cfg.name]
    pos_w = as_torch(cube.data.root_pos_w)
    quat_w = as_torch(cube.data.root_quat_w)
    cube_pos = pos_w - env.scene.env_origins
    is_grasped = check_is_grasped(env, cube_cfg=cube_cfg)

    on_input_belt = (
        (cube_pos[:, 0] > 0.28)
        & (cube_pos[:, 0] < 0.72)
        & (cube_pos[:, 1] > -0.68)
        & (cube_pos[:, 1] < 0.62)
        & (cube_pos[:, 2] < (rest_z + 0.008))
        & (~is_grasped)
    )
    active_ids = on_input_belt.nonzero(as_tuple=False).squeeze(-1)
    if active_ids.numel() == 0:
        return

    new_pos_w = pos_w[active_ids].clone()
    target_vy = belt_speeds[active_ids]
    new_pos_w[:, 1] += target_vy * float(env.step_dt)

    lin_vel = as_torch(cube.data.root_lin_vel_w)[active_ids].clone()
    ang_vel = as_torch(cube.data.root_ang_vel_w)[active_ids].clone()
    lin_vel[:, 0] = 0.0
    lin_vel[:, 1] = target_vy
    ang_vel[:, :2] = 0.0

    cube.write_root_pose_to_sim(torch.cat([new_pos_w, quat_w[active_ids]], dim=-1), env_ids=active_ids)
    cube.write_root_velocity_to_sim(torch.cat([lin_vel, ang_vel], dim=-1), env_ids=active_ids)


def reset_dynamic_conveyor_episode(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    spawn_x: tuple[float, float] = CUBE_SPAWN_X,
    spawn_y_ready: tuple[float, float] = CUBE_SPAWN_Y_READY,
    spawn_y_return: tuple[float, float] = CUBE_SPAWN_Y_RETURN,
    belt_speed_range: tuple[float, float] = BELT_SPEED_RANGE,
    rest_z: float = CUBE_REST_Z,
    max_yaw: float = CUBE_MAX_YAW,
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
    init_reverse_prob: float = 0.15,
    return_from_place_prob: float = 0.35,
    arm_noise_std: float = 0.015,
) -> None:
    """Reset robot, cube, and per-env conveyor belt speed across 3 complementary training scenarios:

    1. Hover-Reverse (``reverse_prob``, initially 15% -> decays to 0%):
       Cube held 3.5..7 cm above +Y exit belt -> masters deceleration, release, and +8 cm retract.
    2. Return-from-Place Forward (35% of Forward envs):
       Franka starts above +Y exit belt with open gripper (just after dropping previous item!) while
       a new cube glides upstream from y in [-0.48, -0.22] m -> masters seamless return-and-intercept!
    3. Ambush-Ready Forward (65% of Forward envs):
       Franka starts facing +X conveyor while cube glides from y in [-0.36, -0.08] m at v_belt.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]
    device = env.device

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device)
    num = len(env_ids)
    if num == 0:
        return

    # --- 1. Initialize buffers & update EMA of Forward-only success rate ---
    if not hasattr(env, "_is_reverse_env"):
        env._is_reverse_env = torch.zeros(env.scene.num_envs, dtype=torch.bool, device=device)
    if not hasattr(env, "_ep_task_completed"):
        env._ep_task_completed = torch.zeros(env.scene.num_envs, dtype=torch.bool, device=device)
    if not hasattr(env, "_conveyor_belt_speed"):
        env._conveyor_belt_speed = torch.zeros(env.scene.num_envs, dtype=torch.float32, device=device)
    if not hasattr(env, "_reverse_curriculum_prob"):
        env._reverse_curriculum_prob = float(init_reverse_prob)
    if not hasattr(env, "_forward_success_ema"):
        env._forward_success_ema = 0.0

    fwd_mask_done = ~env._is_reverse_env[env_ids]
    if fwd_mask_done.any():
        batch_fwd_succ = env._ep_task_completed[env_ids[fwd_mask_done]].float().mean().item()
        env._forward_success_ema = 0.92 * float(env._forward_success_ema) + 0.08 * batch_fwd_succ
    env._ep_task_completed[env_ids] = False

    # --- 2. Sample scenario masks ---
    rev_prob = float(env._reverse_curriculum_prob) if init_reverse_prob > 0.0 else 0.0
    is_rev = torch.rand(num, device=device) < rev_prob
    is_return_posture = (~is_rev) & (torch.rand(num, device=device) < return_from_place_prob)
    env._is_reverse_env[env_ids] = is_rev

    # Sample conveyor belt speeds: 88% moving in belt_speed_range, 12% stationary (0.0 m/s) for robustness
    spd = torch.empty(num, device=device).uniform_(belt_speed_range[0], belt_speed_range[1])
    if belt_speed_range[0] > 0.0 and init_reverse_prob > 0.0:
        is_static_sample = torch.rand(num, device=device) < 0.12
        spd = torch.where(is_static_sample, torch.zeros_like(spd), spd)
    spd = torch.where(is_rev, torch.zeros_like(spd), spd)
    env._conveyor_belt_speed[env_ids] = spd

    # --- 3. Default Forward Ambush-Ready robot & cube states ---
    joint_pos = as_torch(robot.data.default_joint_pos)[env_ids].clone()
    joint_vel = torch.zeros_like(joint_pos)
    limits = as_torch(robot.data.soft_joint_pos_limits)[env_ids, :7]

    if arm_noise_std > 0.0:
        noise = torch.randn((num, 7), device=device) * arm_noise_std
        joint_pos[:, :7] = torch.clamp(joint_pos[:, :7] + noise, limits[:, :, 0], limits[:, :, 1])
    joint_pos[:, 7:9] = 0.04

    x_fwd = torch.empty(num, device=device).uniform_(spawn_x[0], spawn_x[1])
    y_ready = torch.empty(num, device=device).uniform_(spawn_y_ready[0], spawn_y_ready[1])
    y_ret = torch.empty(num, device=device).uniform_(spawn_y_return[0], spawn_y_return[1])
    y_fwd = torch.where(is_return_posture, y_ret, y_ready)
    z_fwd = torch.full((num,), rest_z, dtype=torch.float32, device=device)
    yaw = torch.empty(num, dtype=torch.float32, device=device).uniform_(-max_yaw, max_yaw)
    cube_pos_local = torch.stack([x_fwd, y_fwd, z_fwd], dim=-1)

    # --- 4. Override Return-from-Place robot posture (just retracted over +Y exit conveyor) ---
    if is_return_posture.any():
        ret_idx = is_return_posture.nonzero(as_tuple=False).squeeze(-1)
        m_ret = ret_idx.numel()
        ret_xy = torch.tensor(target_pos[:2], dtype=torch.float32, device=device).unsqueeze(0) + torch.empty(
            (m_ret, 2), device=device
        ).uniform_(-0.025, 0.025)
        ret_z = torch.empty(m_ret, device=device).uniform_(target_pos[2] + 0.08, target_pos[2] + 0.14)
        q_ret = solve_franka_topdown_ik(ret_xy, ret_z, torch.zeros(m_ret, device=device))
        joint_pos[ret_idx, :7] = torch.clamp(q_ret, limits[ret_idx, :, 0], limits[ret_idx, :, 1])
        joint_pos[ret_idx, 7:9] = 0.04  # Open gripper!

    # --- 5. Override Hover-Reverse envs (holding cube 3.5..7 cm above +Y exit conveyor) ---
    if is_rev.any():
        rev_idx = is_rev.nonzero(as_tuple=False).squeeze(-1)
        m_rev = rev_idx.numel()
        dz = torch.empty(m_rev, device=device).uniform_(0.035, 0.070)
        rev_xy = torch.tensor(target_pos[:2], dtype=torch.float32, device=device).unsqueeze(0) + torch.empty(
            (m_rev, 2), device=device
        ).uniform_(-0.012, 0.012)
        rev_z = torch.full((m_rev,), target_pos[2], dtype=torch.float32, device=device) + dz
        rev_yaw = torch.empty(m_rev, dtype=torch.float32, device=device).uniform_(-0.12, 0.12)

        q_rev = solve_franka_topdown_ik(rev_xy, rev_z, rev_yaw)
        joint_pos[rev_idx, :7] = torch.clamp(q_rev, limits[rev_idx, :, 0], limits[rev_idx, :, 1])
        joint_pos[rev_idx, 7:9] = CUBE_SIZE * 0.5 + 0.0003
        cube_pos_local[rev_idx] = torch.stack([rev_xy[:, 0], rev_xy[:, 1], rev_z], dim=-1)
        yaw[rev_idx] = rev_yaw

    # --- 6. Write robot & cube states (with initial belt velocity!) to simulation ---
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    finger_targets = torch.where(
        is_rev.unsqueeze(-1),
        torch.zeros((num, 2), dtype=joint_pos.dtype, device=device),
        torch.full((num, 2), 0.04, dtype=joint_pos.dtype, device=device),
    )
    robot.set_joint_position_target(torch.cat([joint_pos[:, :7], finger_targets], dim=-1), env_ids=env_ids)

    zeros = torch.zeros(num, dtype=torch.float32, device=device)
    quat_w = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
    pos_w = cube_pos_local + env.scene.env_origins[env_ids]
    cube.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1), env_ids=env_ids)

    init_cube_vel = torch.zeros((num, 6), dtype=torch.float32, device=device)
    init_cube_vel[:, 1] = spd  # Start gliding along +Y immediately!
    cube.write_root_velocity_to_sim(init_cube_vel, env_ids=env_ids)
