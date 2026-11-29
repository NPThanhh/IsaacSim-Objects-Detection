# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared geometry constants (matched 1:1 to Convoyer_project.usd), analytical IK, and grasp helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.sensors import FrameTransformer

# --- Scene & Object Geometry Constants (matched 1:1 to Convoyer_project.usd relative to panda_link0) ---
GROUND_Z: float = -1.05

# Native blue_block.usd size = 0.0468 m; resting on BELT_TOP_Z = 0.0216 m puts center at z = 0.0450 m
# (matches Cube_03..07 z = +0.0451 m in Convoyer_project.usd with zero offset needed at deploy time!)
CUBE_SCALE: float = 1.0
CUBE_SIZE: float = 0.0468 * CUBE_SCALE
BELT_TOP_Z: float = 0.0216
CUBE_REST_Z: float = BELT_TOP_Z + CUBE_SIZE * 0.5  # 0.0450 m

# Input Moving Conveyor (+X in front of robot, running continuously along +Y)
BELT_CENTER_X: float = 0.50
BELT_WIDTH_X: float = 0.42
BELT_LENGTH_Y: float = 1.40
BELT_THICKNESS: float = 0.06

CUBE_SPAWN_X: tuple[float, float] = (0.44, 0.55)
CUBE_SPAWN_Y_READY: tuple[float, float] = (-0.36, -0.08)
CUBE_SPAWN_Y_RETURN: tuple[float, float] = (-0.48, -0.22)
CUBE_MAX_YAW: float = 0.22  # ~12.6 deg (guided by conveyor rails)
BELT_SPEED_RANGE: tuple[float, float] = (0.06, 0.20)  # m/s along +Y
MISS_Y_LIMIT: float = 0.42  # If cube drifts past +0.42 m without being grasped -> missed!

# Outgoing Side Conveyor (+Y direction, rotated 90 deg left of robot, top at z = 0.0216 m)
SIDE_BELT_CENTER_XY: tuple[float, float] = (0.00, 0.46)
SIDE_BELT_SIZE_XY: tuple[float, float] = (0.44, 0.56)
SIDE_BELT_TOP_Z: float = 0.0216
SIDE_BELT_THICKNESS: float = 0.04
DEFAULT_TARGET_POS: tuple[float, float, float] = (
    SIDE_BELT_CENTER_XY[0],
    SIDE_BELT_CENTER_XY[1],
    SIDE_BELT_TOP_Z + CUBE_SIZE * 0.5 + 0.003,  # ~0.0480 m
)


def as_torch(data) -> torch.Tensor:
    """Unwrap Isaac Lab 3.0 Warp/Backend tensor views into a PyTorch Tensor."""
    return data.torch if hasattr(data, "torch") else data


def get_target_pos_env(
    env: ManagerBasedEnv,
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
) -> torch.Tensor:
    """Return per-env target placement position (N, 3) in env-local frame."""
    buf = getattr(env, "_dyn_target_pos_env", None)
    if buf is None or buf.shape[0] != env.num_envs:
        buf = torch.tensor(target_pos, dtype=torch.float32, device=env.device).unsqueeze(0).repeat(env.num_envs, 1)
        env._dyn_target_pos_env = buf
    return buf


def get_finger_width(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return total opening width between the two Franka fingers in [0.0, 0.08] m, shape (N,)."""
    robot: Articulation = env.scene[robot_cfg.name]
    finger_ids = getattr(env, "_dyn_finger_joint_ids", None)
    if finger_ids is None:
        finger_ids, _ = robot.find_joints(["panda_finger_joint.*"])
        env._dyn_finger_joint_ids = finger_ids
    joint_pos = as_torch(robot.data.joint_pos)
    return joint_pos[:, finger_ids].sum(dim=-1)


def get_tcp_and_fingers_w(
    env: ManagerBasedEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (tcp_pos_w, tcp_quat_w, left_finger_pos_w, right_finger_pos_w) in world frame."""
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    target_pos_w = as_torch(ee_frame.data.target_pos_w)
    target_quat_w = as_torch(ee_frame.data.target_quat_w)
    return (
        target_pos_w[:, 0, :],
        target_quat_w[:, 0, :],
        target_pos_w[:, 1, :],
        target_pos_w[:, 2, :],
    )


def get_hand_lin_vel_w(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return linear velocity (N, 3) of panda_hand in world frame for velocity-matching reward."""
    robot: Articulation = env.scene[robot_cfg.name]
    hand_idx = getattr(env, "_dyn_panda_hand_idx", None)
    if hand_idx is None:
        ids, _ = robot.find_bodies(["panda_hand"])
        hand_idx = ids[0]
        env._dyn_panda_hand_idx = hand_idx
    return as_torch(robot.data.body_lin_vel_w)[:, hand_idx, :]


def get_tcp_z_axis_w(tcp_quat_w: torch.Tensor) -> torch.Tensor:
    """Compute the world-frame Z axis of the end-effector (points [0, 0, -1] when top-down)."""
    z_unit = torch.zeros((tcp_quat_w.shape[0], 3), dtype=tcp_quat_w.dtype, device=tcp_quat_w.device)
    z_unit[:, 2] = 1.0
    return math_utils.quat_apply(tcp_quat_w, z_unit)


def compute_opposing_finger_cos(
    cube_pos_w: torch.Tensor,
    left_pos_w: torch.Tensor,
    right_pos_w: torch.Tensor,
) -> torch.Tensor:
    """Cosine of angle between (left_finger - cube) and (right_finger - cube); ~ -1.0 when opposing."""
    v_left = left_pos_w - cube_pos_w
    v_right = right_pos_w - cube_pos_w
    denom = (torch.linalg.norm(v_left, dim=-1) * torch.linalg.norm(v_right, dim=-1)).clamp(min=1e-6)
    return (v_left * v_right).sum(dim=-1) / denom


def check_is_grasped(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    cube_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
    cube_size: float = CUBE_SIZE,
) -> torch.Tensor:
    """Anti-jamming physical grasp check requiring active closing command + opposing fingers."""
    cube: RigidObject = env.scene[cube_cfg.name]
    cube_pos_w = as_torch(cube.data.root_pos_w)
    tcp_pos_w, _, left_pos_w, right_pos_w = get_tcp_and_fingers_w(env, ee_frame_cfg)
    finger_width = get_finger_width(env, robot_cfg)

    d_tcp_cube = torch.linalg.norm(tcp_pos_w - cube_pos_w, dim=-1)
    cos_opposing = compute_opposing_finger_cos(cube_pos_w, left_pos_w, right_pos_w)
    valid_width = (finger_width > (cube_size - 0.011)) & (finger_width < (cube_size * 1.38))

    gripper_cmd = env.action_manager.action[:, -1]
    at_reset_rev = (env.episode_length_buf == 0) & getattr(
        env, "_is_reverse_env", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    )
    actively_closing = (gripper_cmd < 0.0) | at_reset_rev
    return (d_tcp_cube < 0.044) & (cos_opposing < -0.50) & valid_width & actively_closing


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle tensor to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def solve_franka_topdown_ik(
    target_xy: torch.Tensor,
    target_z: torch.Tensor,
    cube_yaw: torch.Tensor,
) -> torch.Tensor:
    """Vectorized analytical 2D-planar Newton solver for Franka Panda elbow-up top-down IK."""
    device = target_xy.device
    dtype = target_xy.dtype
    m = target_xy.shape[0]

    r_des = torch.linalg.norm(target_xy, dim=-1).clamp(min=0.30, max=0.68)
    lat_offset = 0.00543
    azimuth = torch.atan2(target_xy[:, 1], target_xy[:, 0]) - torch.asin(
        (lat_offset / r_des).clamp(-0.2, 0.2)
    )

    q2 = torch.full((m,), -0.05, dtype=dtype, device=device)
    phi = torch.full((m,), 2.45, dtype=dtype, device=device)

    for _ in range(8):
        s2, c2 = torch.sin(q2), torch.cos(q2)
        alpha = math.pi - phi
        sa, ca = torch.sin(alpha), torch.cos(alpha)

        r_cur = 0.316 * s2 + 0.0825 * c2 + 0.384 * sa + 0.0825 * ca + 0.0862
        z_cur = 0.333 + 0.316 * c2 - 0.0825 * s2 - 0.384 * ca + 0.0825 * sa - 0.2104

        err_r = r_des - r_cur
        err_z = target_z - z_cur

        jr_q2 = 0.316 * c2 - 0.0825 * s2
        jr_phi = -0.384 * ca + 0.0825 * sa
        jz_q2 = -0.316 * s2 - 0.0825 * c2
        jz_phi = -0.384 * sa - 0.0825 * ca

        det = jr_q2 * jz_phi - jr_phi * jz_q2
        inv_det = det / (det * det + 1e-6)
        dq2 = (jz_phi * err_r - jr_phi * err_z) * inv_det
        dphi = (-jz_q2 * err_r + jr_q2 * err_z) * inv_det

        q2 = (q2 + dq2).clamp(-1.65, 1.65)
        phi = (phi + dphi).clamp(0.80, 3.40)

    q4 = (q2 - phi).clamp(-3.00, -0.15)
    q6 = (q2 - q4).clamp(0.05, 3.65)
    rel_yaw = wrap_angle(azimuth - (math.pi * 0.5)) - cube_yaw
    q7 = (0.7854 + rel_yaw).clamp(-2.80, 2.80)

    zeros = torch.zeros(m, dtype=dtype, device=device)
    return torch.stack([azimuth.clamp(-2.80, 2.80), q2, zeros, q4, zeros, q6, q7], dim=-1)
