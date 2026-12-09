"""Shared Franka Panda kinematics, ROS 2 image decoding, and PPO Actor loader (47-dim & 50-dim)."""

from __future__ import annotations

import numpy as np
from sensor_msgs.msg import Image
import torch
import torch.nn as nn

DOF_NAMES = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
AMBUSH_JOINT_POS = np.array([0.0, -0.35, 0.0, -2.45, 0.0, 2.10, 0.7854, 0.04, 0.04], dtype=np.float32)
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float32)
JOINT_UPPER = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973], dtype=np.float32)

ACTION_CLIP = 2.5
ARM_ACTION_SCALE = 0.08
ARM_DELTA_CLIP = 0.16

_DH_PARAMS = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2.0),
    (0.0, 0.316, np.pi / 2.0),
    (0.0825, 0.0, np.pi / 2.0),
    (-0.0825, 0.384, -np.pi / 2.0),
    (0.0, 0.0, np.pi / 2.0),
    (0.088, 0.0, np.pi / 2.0),
)


class FrankaActorPolicy(nn.Module):
    """Auto-detects input observation dimension (47-dim static or 50-dim dynamic) from checkpoint."""

    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        super().__init__()
        if not torch.cuda.is_available() and device.startswith("cuda"):
            device = "cpu"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["actor_state_dict"]

        mean = sd["obs_normalizer._mean"].clone()
        self.obs_dim = int(mean.shape[-1])
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_std", sd["obs_normalizer._std"].clone())
        self.mlp = nn.Sequential(
            nn.Linear(self.obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 8),
        )
        self.mlp.load_state_dict({k.replace("mlp.", ""): v for k, v in sd.items() if k.startswith("mlp.")})
        self.to(device).eval()

    @torch.no_grad()
    def act_inference(self, obs_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(obs_np).to(self.obs_mean.device).unsqueeze(0)
        x_norm = (x - self.obs_mean) / (self.obs_std + 1e-2)
        return torch.clamp(self.mlp(x_norm)[0], -ACTION_CLIP, ACTION_CLIP).cpu().numpy()


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_z(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw, qx, qy, qz = (R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw, qx, qy, qz = (R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw, qx, qy, qz = (R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S
    q = np.array([qx, qy, qz, qw], dtype=np.float32)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def franka_tcp_pose(q7: np.ndarray, ref_quat: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute Franka TCP position & quaternion (x, y, z, w) in panda_link0 frame."""
    R, p = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    for j in range(7):
        a, d, alpha = _DH_PARAMS[j]
        p = p + R @ np.array([a, -d * np.sin(alpha), d * np.cos(alpha)], dtype=np.float32)
        R = R @ _rot_x(alpha) @ _rot_z(float(q7[j]))

    p_hand = p + R @ np.array([0.0, 0.0, 0.107], dtype=np.float32)
    R_hand = R @ _rot_z(-np.pi / 4.0)
    tcp_pos = p_hand + R_hand @ np.array([0.0, 0.0, 0.1034], dtype=np.float32)
    tcp_quat = _rotmat_to_quat_xyzw(R_hand)
    if ref_quat is not None and np.dot(tcp_quat, ref_quat) < 0.0:
        tcp_quat = -tcp_quat
    return tcp_pos, tcp_quat


def franka_fk_and_jacobian(q7: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Franka TCP pose and 6x7 geometric Jacobian in panda_link0 frame (for IK-Rel policies)."""
    R, p = np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
    j_pos, j_ax = [], []
    for j in range(7):
        a, d, alpha = _DH_PARAMS[j]
        p = p + R @ np.array([a, -d * np.sin(alpha), d * np.cos(alpha)], dtype=np.float32)
        R = R @ _rot_x(alpha)
        j_pos.append(p.copy())
        j_ax.append(R[:, 2].copy())
        R = R @ _rot_z(float(q7[j]))

    p_hand = p + R @ np.array([0.0, 0.0, 0.107], dtype=np.float32)
    R_hand = R @ _rot_z(-np.pi / 4.0)
    quat = _rotmat_to_quat_xyzw(R_hand)
    if quat[0] < 0.0:
        quat = -quat

    eef_pos = p_hand + R_hand @ np.array([0.0, 0.0, 0.1034], dtype=np.float32)
    ik_pos = p_hand + R_hand @ np.array([0.0, 0.0, 0.107], dtype=np.float32)
    jac = np.zeros((6, 7), dtype=np.float32)
    for j in range(7):
        jac[:3, j] = np.cross(j_ax[j], ik_pos - j_pos[j])
        jac[3:, j] = j_ax[j]
    return eef_pos, quat, jac


def canonical_cube_quat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Wrap symmetric cube yaw into [-45 deg, +45 deg]."""
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    half = 0.125 * np.arctan2(np.sin(4.0 * yaw), np.cos(4.0 * yaw))
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float32)


def decode_relative_joint_action(dof_pos: np.ndarray, act: np.ndarray) -> np.ndarray:
    """Apply RelativeJointPositionAction (scale=0.08, clip=0.16) + BinaryJointPositionAction."""
    dq = np.clip(act[:7] * ARM_ACTION_SCALE, -ARM_DELTA_CLIP, ARM_DELTA_CLIP)
    cmd = np.empty(9, dtype=np.float32)
    cmd[:7] = np.clip(dof_pos[:7] + dq, JOINT_LOWER, JOINT_UPPER)
    cmd[7:] = 0.04 if act[7] >= 0.0 else 0.0
    return cmd


def ros_img_to_rgb(msg: Image) -> np.ndarray | None:
    """Convert ROS 2 sensor_msgs/Image (rgb8/rgba8/bgr8/bgra8) to HxWx3 uint8 RGB."""
    enc = msg.encoding.lower()
    channels = 4 if ("rgba" in enc or "bgra" in enc) else 3
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    if arr.size != msg.height * msg.width * channels:
        return None
    img = arr.reshape((msg.height, msg.width, channels))[:, :, :3]
    return img[:, :, ::-1].copy() if "bgr" in enc else img.copy()
