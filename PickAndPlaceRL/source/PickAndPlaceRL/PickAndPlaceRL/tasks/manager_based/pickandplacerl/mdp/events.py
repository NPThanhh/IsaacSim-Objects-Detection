# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Coordinated episode reset with Mixed Reverse Curriculum for Franka Pick-Rotate-Release."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .utils import (
    CUBE_MAX_YAW,
    CUBE_REACH_RANGE,
    CUBE_REST_Z,
    CUBE_SIZE,
    CUBE_SPAWN_X,
    CUBE_SPAWN_Y,
    DEFAULT_TARGET_POS,
    as_torch,
    solve_franka_topdown_ik,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv


def reset_pnp_episode_mixed_curriculum(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    spawn_x: tuple[float, float] = CUBE_SPAWN_X,
    spawn_y: tuple[float, float] = CUBE_SPAWN_Y,
    reach_range: tuple[float, float] = CUBE_REACH_RANGE,
    rest_z: float = CUBE_REST_Z,
    max_yaw: float = CUBE_MAX_YAW,
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
    init_reverse_prob: float = 0.30,
    arm_noise_std: float = 0.015,
) -> None:
    """Reset robot and cube together using Adaptive Mixed Reverse Curriculum (BAIR / IndustReal).

    - Forward envs ``(1 - reverse_prob)``: Cube spawns randomly on the front (+X) conveyor;
      Franka starts in its elbow-up ready pose facing +X with open gripper.
    - Reverse envs ``(reverse_prob)``: Split 50/50 between:
        * R1 (On-Target Release & Retract): Cube at ``TargetSlot`` (+Y) with closed fingers -> teaches
          immediate static ungrasp & vertical +8 cm retract from Iteration 1 (prevents gripper entropy collapse).
        * R2 (Hover Lower & Release): Cube held in closed fingers 3..6.5 cm above ``TargetSlot`` (+Y) ->
          teaches gentle lowering into target zone, decelerating, releasing, and retracting.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]
    device = env.device

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=device)
    num = len(env_ids)
    if num == 0:
        return

    # --- 1. Update EMA of true Forward-episode completion rate before clearing flags ---
    if not hasattr(env, "_is_reverse_env"):
        env._is_reverse_env = torch.zeros(env.scene.num_envs, dtype=torch.bool, device=device)
    if not hasattr(env, "_ep_task_completed"):
        env._ep_task_completed = torch.zeros(env.scene.num_envs, dtype=torch.bool, device=device)
    if not hasattr(env, "_reverse_curriculum_prob"):
        env._reverse_curriculum_prob = float(init_reverse_prob)
    if not hasattr(env, "_forward_success_ema"):
        env._forward_success_ema = 0.0

    fwd_mask_done = ~env._is_reverse_env[env_ids]
    if fwd_mask_done.any():
        batch_fwd_succ = env._ep_task_completed[env_ids[fwd_mask_done]].float().mean().item()
        env._forward_success_ema = 0.92 * float(env._forward_success_ema) + 0.08 * batch_fwd_succ
    env._ep_task_completed[env_ids] = False

    # --- 2. Sample Forward vs Reverse-Curriculum assignment for resetting envs ---
    rev_prob = float(env._reverse_curriculum_prob) if init_reverse_prob > 0.0 else 0.0
    is_rev = torch.rand(num, device=device) < rev_prob
    env._is_reverse_env[env_ids] = is_rev

    # Prepare full joint & cube buffers for ``env_ids``
    joint_pos = as_torch(robot.data.default_joint_pos)[env_ids].clone()
    joint_vel = torch.zeros_like(joint_pos)
    limits = as_torch(robot.data.soft_joint_pos_limits)[env_ids, :7]

    if arm_noise_std > 0.0:
        noise = torch.randn((num, 7), device=device) * arm_noise_std
        joint_pos[:, :7] = torch.clamp(joint_pos[:, :7] + noise, limits[:, :, 0], limits[:, :, 1])
    joint_pos[:, 7:9] = 0.04  # Default open gripper for Forward envs

    # Sample Forward conveyor cube poses for all ``num`` envs
    x = torch.empty(num, device=device).uniform_(spawn_x[0], spawn_x[1])
    y = torch.empty(num, device=device).uniform_(spawn_y[0], spawn_y[1])
    xy_fwd = torch.stack([x, y], dim=-1)
    r = torch.linalg.norm(xy_fwd, dim=-1, keepdim=True).clamp(min=1e-6)
    xy_fwd = xy_fwd * (r.clamp(reach_range[0], reach_range[1]) / r)
    z_fwd = torch.full((num,), rest_z, dtype=torch.float32, device=device)
    yaw = torch.empty(num, dtype=torch.float32, device=device).uniform_(-max_yaw, max_yaw)

    cube_pos_local = torch.stack([xy_fwd[:, 0], xy_fwd[:, 1], z_fwd], dim=-1)

    # --- 3. Override Reverse-Curriculum subset (at/above +Y side table TargetSlot) ---
    if is_rev.any():
        rev_idx = is_rev.nonzero(as_tuple=False).squeeze(-1)
        m = rev_idx.numel()

        # 100% Hover-Above-Target (dz in [3.5, 7.0 cm]): forces policy to keep gripper CLOSED in mid-air
        # while lowering onto TargetSlot, and ONLY open once touching down (prevents global always-open bias!)
        dz = torch.empty(m, device=device).uniform_(0.035, 0.070)

        jitter_xy = torch.empty((m, 2), device=device).uniform_(-0.010, 0.010)
        rev_xy = torch.tensor(target_pos[:2], dtype=torch.float32, device=device).unsqueeze(0) + jitter_xy
        rev_z = torch.full((m,), target_pos[2], dtype=torch.float32, device=device) + dz
        rev_yaw = torch.empty(m, dtype=torch.float32, device=device).uniform_(-0.12, 0.12)

        q_rev_arm = solve_franka_topdown_ik(rev_xy, rev_z, rev_yaw)
        joint_pos[rev_idx, :7] = torch.clamp(
            q_rev_arm, limits[rev_idx, :, 0], limits[rev_idx, :, 1]
        )
        # Snug finger width around cube (~0.0412 m total width)
        joint_pos[rev_idx, 7:9] = CUBE_SIZE * 0.5 + 0.0003

        cube_pos_local[rev_idx] = torch.stack([rev_xy[:, 0], rev_xy[:, 1], rev_z], dim=-1)
        yaw[rev_idx] = rev_yaw

    # --- 4. Write robot & cube states and sync PD position targets ---
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    finger_targets = torch.where(
        is_rev.unsqueeze(-1),
        torch.zeros((num, 2), dtype=joint_pos.dtype, device=device),
        torch.full((num, 2), 0.04, dtype=joint_pos.dtype, device=device),
    )
    pd_targets = torch.cat([joint_pos[:, :7], finger_targets], dim=-1)
    robot.set_joint_position_target(pd_targets, env_ids=env_ids)

    zeros = torch.zeros(num, dtype=torch.float32, device=device)
    quat_w = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)
    pos_w = cube_pos_local + env.scene.env_origins[env_ids]
    cube.write_root_pose_to_sim(torch.cat([pos_w, quat_w], dim=-1), env_ids=env_ids)
    cube.write_root_velocity_to_sim(torch.zeros((num, 6), dtype=torch.float32, device=device), env_ids=env_ids)


# Keep backward-compatible aliases
reset_robot_to_ready_pose = reset_pnp_episode_mixed_curriculum
reset_cube_on_conveyor = reset_pnp_episode_mixed_curriculum
