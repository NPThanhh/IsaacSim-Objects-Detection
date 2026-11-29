# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared geometry constants, analytical Franka top-down IK, and grasp helpers."""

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

# --- Scene & Object Geometry Constants (in env-local frame, robot base at [0, 0, 0]) ---
GROUND_Z: float = -1.05

# Note: Props/Blocks/blue_block.usd native edge length at scale 1.0 is 0.0468 m (resting z = 0.0234 m).
# Setting CUBE_SCALE = 0.86 yields an exact ~4.02 cm cube (matching design guide & giving generous 2 cm/side jaw clearance).
NATIVE_BLOCK_SIZE: float = 0.0468
CUBE_SCALE: float = 0.86
CUBE_SIZE: float = NATIVE_BLOCK_SIZE * CUBE_SCALE  # ~0.04025 m
CUBE_REST_Z: float = CUBE_SIZE * 0.5               # ~0.02013 m when resting on z = 0 belt surface

# Front Pick Conveyor Belt (+X direction, top surface at z = 0.0)
BELT_CENTER_X: float = 0.52
BELT_WIDTH_X: float = 0.44
BELT_LENGTH_Y: float = 0.90
BELT_THICKNESS: float = 0.06
CUBE_SPAWN_X: tuple[float, float] = (0.42, 0.56)
CUBE_SPAWN_Y: tuple[float, float] = (-0.12, 0.12)
CUBE_REACH_RANGE: tuple[float, float] = (0.40, 0.58)
CUBE_MAX_YAW: float = 0.28  # rad (~16 deg; max projected span ~0.050 m << 0.080 m open gripper)

# Side Place Table (+Y direction, rotated ~90 deg left of robot)
SIDE_TABLE_CENTER_XY: tuple[float, float] = (0.00, 0.46)
SIDE_TABLE_SIZE_XY: tuple[float, float] = (0.44, 0.44)
SIDE_TABLE_TOP_Z: float = 0.0812
SIDE_TABLE_THICKNESS: float = 0.04
DEFAULT_TARGET_POS: tuple[float, float, float] = (
    SIDE_TABLE_CENTER_XY[0],
    SIDE_TABLE_CENTER_XY[1],
    SIDE_TABLE_TOP_Z + CUBE_REST_Z,
)


def as_torch(data) -> torch.Tensor:
    """Unwrap Isaac Lab 3.0 Warp/Backend tensor views into a PyTorch Tensor."""
    return data.torch if hasattr(data, "torch") else data


def get_target_pos_env(
    env: ManagerBasedEnv,
    target_pos: tuple[float, float, float] = DEFAULT_TARGET_POS,
) -> torch.Tensor:
    """Return per-env target placement position (N, 3) in env-local frame."""
    buf = getattr(env, "_pnp_target_pos_env", None)
    if buf is None or buf.shape[0] != env.num_envs:
        buf = torch.tensor(target_pos, dtype=torch.float32, device=env.device).unsqueeze(0).repeat(env.num_envs, 1)
        env._pnp_target_pos_env = buf
    return buf


def get_finger_width(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return total opening width between the two Franka fingers in [0.0, 0.08] m, shape (N,)."""
    robot: Articulation = env.scene[robot_cfg.name]
    finger_ids = getattr(env, "_franka_finger_joint_ids", None)
    if finger_ids is None:
        finger_ids, _ = robot.find_joints(["panda_finger_joint.*"])
        env._franka_finger_joint_ids = finger_ids
    joint_pos = as_torch(robot.data.joint_pos)
    return joint_pos[:, finger_ids].sum(dim=-1)


def get_tcp_and_fingers_w(
    env: ManagerBasedEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (tcp_pos_w, tcp_quat_w, left_finger_pos_w, right_finger_pos_w) in world frame.

    Expects ``ee_frame`` target_frames ordered as:
    0: end_effector (TCP), 1: tool_leftfinger, 2: tool_rightfinger.
    """
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    target_pos_w = as_torch(ee_frame.data.target_pos_w)
    target_quat_w = as_torch(ee_frame.data.target_quat_w)
    tcp_pos_w = target_pos_w[:, 0, :]
    tcp_quat_w = target_quat_w[:, 0, :]
    left_pos_w = target_pos_w[:, 1, :]
    right_pos_w = target_pos_w[:, 2, :]
    return tcp_pos_w, tcp_quat_w, left_pos_w, right_pos_w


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
    """Robust physical/geometric grasp check that stays True throughout dynamic lift & 90-deg rotation.

    Requires simultaneously:
    1. TCP stays near cube center (``d_tcp_cube < 0.042 m`` allowing slight PD lag during fast lift).
    2. Left & right finger pads remain on opposing sides of the cube (``cos_opposing < -0.50``).
    3. Finger opening width matches clamping the ~4.0 cm cube at any yaw up to ~25 deg
       (``cube_size - 0.010 < width < cube_size * 1.45``, i.e. ``0.030 < width < 0.058 m``),
       rejecting both empty-closed fingers (< 0.02 m) and open grippers (> 0.065 m).
    """
    cube: RigidObject = env.scene[cube_cfg.name]
    cube_pos_w = as_torch(cube.data.root_pos_w)
    tcp_pos_w, _, left_pos_w, right_pos_w = get_tcp_and_fingers_w(env, ee_frame_cfg)
    finger_width = get_finger_width(env, robot_cfg)

    d_tcp_cube = torch.linalg.norm(tcp_pos_w - cube_pos_w, dim=-1)
    cos_opposing = compute_opposing_finger_cos(cube_pos_w, left_pos_w, right_pos_w)
    valid_width = (finger_width > (cube_size - 0.010)) & (finger_width < (cube_size * 1.45))

    # Must actively command gripper CLOSE (action[-1] < 0), preventing table-friction wedging with open command!
    # On reset frame (episode_length_buf == 0), allow Reverse-Curriculum pre-grasped envs before first action step.
    gripper_cmd = env.action_manager.action[:, -1]
    at_reset_rev = (env.episode_length_buf == 0) & getattr(
        env, "_is_reverse_env", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    )
    actively_closing = (gripper_cmd < 0.0) | at_reset_rev
    return (d_tcp_cube < 0.042) & (cos_opposing < -0.50) & valid_width & actively_closing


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


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle tensor to [-pi, pi]."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
