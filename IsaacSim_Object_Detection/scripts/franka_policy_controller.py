#!/usr/bin/env python3
"""Compact ROS 2 Franka Robomimic BC-RNN Pick-and-Place Controller (via Action Graph).

Replaces the legacy 833-line Isaac Sim Script Editor script with a clean ROS 2 node
subscribing to /franka/joint_states & /franka/cubes_tf and publishing /franka/joint_command.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import sys

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
import torch

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from franka_kinematics import (
    DOF_NAMES,
    JOINT_LOWER,
    JOINT_UPPER,
    canonical_cube_quat,
    franka_fk_and_jacobian,
)

DEFAULT_JOINT_POS = np.array(
    [0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952, 0.0400, 0.0400], dtype=np.float32
)
GRASP_WRIST_YAW_OFFSET = -np.pi / 2.0
SIDE_TABLE_TOP_Z = 0.048
TARGET_XY = np.array([0.00, 0.46], dtype=np.float32)
PICK_X, PICK_Y = (0.33, 0.72), (-0.12, 0.14)
CONTROL_DT, IK_SCALE, IK_DAMPING = 0.05, 0.5, 0.05


def _default_bc_ckpt() -> str:
    hits = sorted(
        glob.glob("/home/npthanh/My_Project_VsCode/Robot_Mimic/logs/robomimic/*/*/*/models/model_best.pth")
    )
    return hits[-1] if hits else ""


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float32,
    )


def _delta_rot_error(q_curr: np.ndarray, drot: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(drot))
    dq = (
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if ang < 1e-8
        else np.array([*(drot * (np.sin(0.5 * ang) / ang)), np.cos(0.5 * ang)], dtype=np.float32)
    )
    q_des = _quat_mul_xyzw(dq, q_curr)
    q_err = _quat_mul_xyzw(q_des, np.array([-q_curr[0], -q_curr[1], -q_curr[2], q_curr[3]], dtype=np.float32))
    if q_err[3] < 0.0:
        q_err = -q_err
    sh = float(np.linalg.norm(q_err[:3]))
    return np.zeros(3, dtype=np.float32) if sh < 1e-8 else (2.0 * np.arctan2(sh, q_err[3]) / sh) * q_err[:3]


def _home_dof() -> np.ndarray:
    h = DEFAULT_JOINT_POS.copy()
    h[6] = np.clip(h[6] + GRASP_WRIST_YAW_OFFSET, JOINT_LOWER[6], JOINT_UPPER[6])
    return h


class FrankaBCRos2Controller(Node):
    def __init__(self, ckpt_path: str):
        super().__init__("franka_bc_policy_controller")
        import robomimic.utils.file_utils as FileUtils
        import robomimic.utils.torch_utils as TorchUtils

        self.device = TorchUtils.get_torch_device(try_to_use_cuda=True)
        self.policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=ckpt_path, device=self.device, verbose=False)
        self.policy.start_episode()
        self.get_logger().info(f"Loaded BC-RNN policy: {ckpt_path}")

        self.dof_pos: np.ndarray | None = None
        self.dof_vel = np.zeros(9, dtype=np.float32)
        self.cubes_pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.placed_cubes: set[str] = set()

        self.state = "WAIT_CUBE"
        self.target_cube: str | None = None
        self.attempt_steps = 0
        self.place_ok_steps = 0
        self.prev_cube_z: float | None = None
        self.retract_steps = 0
        self.retract_q = DEFAULT_JOINT_POS[:7].copy()
        self.home_start_dof = _home_dof()
        self.home_steps = 0
        self.placed_count = 0

        self.create_subscription(JointState, "/franka/joint_states", self.on_joints, 10)
        self.create_subscription(TFMessage, "/franka/cubes_tf", self.on_cubes_tf, 10)
        self.cmd_pub = self.create_publisher(JointState, "/franka/joint_command", 10)
        self.create_timer(CONTROL_DT, self.step_control)

    def on_joints(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in idx for n in DOF_NAMES):
            self.dof_pos = np.array([msg.position[idx[n]] for n in DOF_NAMES], dtype=np.float32)
            if len(msg.velocity) == len(msg.name):
                self.dof_vel = np.array([msg.velocity[idx[n]] for n in DOF_NAMES], dtype=np.float32)

    def on_cubes_tf(self, msg: TFMessage):
        for tf in msg.transforms:
            cid = tf.child_frame_id.strip("/")
            if cid:
                tr, rot = tf.transform.translation, tf.transform.rotation
                self.cubes_pose[cid] = (
                    np.array([tr.x, tr.y, tr.z], dtype=np.float32),
                    canonical_cube_quat(rot.x, rot.y, rot.z, rot.w),
                )

    def _publish_cmd(self, dof9: np.ndarray):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = DOF_NAMES
        msg.position = [float(v) for v in dof9]
        self.cmd_pub.publish(msg)

    def _enter_retract(self, steps: int):
        q_pol = self.dof_pos[:7].copy()
        q_pol[6] -= GRASP_WRIST_YAW_OFFSET
        self.retract_q, self.retract_steps, self.state = q_pol, steps, "RETRACT_UP"

    def step_control(self):
        if self.dof_pos is None:
            return
        home = _home_dof()

        if self.state == "WAIT_CUBE":
            self._publish_cmd(home)
            cands = [
                (abs(p[1]), cid)
                for cid, (p, _) in self.cubes_pose.items()
                if cid not in self.placed_cubes and PICK_X[0] <= p[0] <= PICK_X[1] and PICK_Y[0] <= p[1] <= PICK_Y[1]
            ]
            if cands:
                cands.sort(key=lambda x: x[0])
                self.target_cube = cands[0][1]
                self.attempt_steps = self.place_ok_steps = 0
                self.prev_cube_z = None
                self.policy.start_episode()
                self.state = "PICK_AND_PLACE"
            return

        if self.state == "RETRACT_UP":
            self.retract_steps -= 1
            _, _, jac = franka_fk_and_jacobian(self.retract_q)
            jjt = jac @ jac.T + (IK_DAMPING**2) * np.eye(6, dtype=np.float32)
            self.retract_q = np.clip(
                self.retract_q + jac.T @ np.linalg.solve(jjt, np.array([0, 0, 0.018, 0, 0, 0], dtype=np.float32)),
                JOINT_LOWER,
                JOINT_UPPER,
            )
            cmd = home.copy()
            cmd[:7] = self.retract_q
            cmd[6] = np.clip(self.retract_q[6] + GRASP_WRIST_YAW_OFFSET, JOINT_LOWER[6], JOINT_UPPER[6])
            cmd[7:] = 0.04
            self._publish_cmd(cmd)
            if self.retract_steps <= 0:
                self.home_start_dof, self.home_steps, self.state = self.dof_pos.copy(), 0, "RETURN_HOME"
            return

        if self.state == "RETURN_HOME":
            self.home_steps += 1
            ramp = min(1.0, self.home_steps / 18.0)
            cmd = home.copy()
            cmd[:7] = (1.0 - ramp) * self.home_start_dof[:7] + ramp * home[:7]
            cmd[7:] = 0.04
            self._publish_cmd(cmd)
            if (ramp >= 1.0 and np.max(np.abs(self.dof_pos[:7] - home[:7])) < 0.03) or self.home_steps >= 65:
                self.policy.start_episode()
                self.target_cube, self.state = None, "WAIT_CUBE"
            return

        pose = self.cubes_pose.get(self.target_cube)
        if pose is None or pose[0][2] < -0.10:
            if self.target_cube:
                self.placed_cubes.add(self.target_cube)
            self._enter_retract(6)
            return

        c_pos, c_quat = pose
        q_pol = self.dof_pos.copy()
        q_pol[6] -= GRASP_WRIST_YAW_OFFSET
        eef_pos, eef_quat, jac = franka_fk_and_jacobian(q_pol[:7])
        finger_mean = 0.5 * float(self.dof_pos[7] + self.dof_pos[8])

        dz = abs(float(c_pos[2]) - self.prev_cube_z) if self.prev_cube_z is not None else 1.0
        self.prev_cube_z = float(c_pos[2])
        on_target = (np.linalg.norm(c_pos[:2] - TARGET_XY) < 0.11 or (c_pos[1] > 0.34 and abs(c_pos[0]) < 0.18)) and (
            SIDE_TABLE_TOP_Z - 0.015 <= c_pos[2] <= SIDE_TABLE_TOP_Z + 0.095
        )
        self.place_ok_steps = (self.place_ok_steps + 1) if (on_target and dz < 0.004 and finger_mean > 0.0355) else 0
        if self.place_ok_steps >= 9:
            self.placed_count += 1
            self.placed_cubes.add(self.target_cube)
            self.get_logger().info(f"Placed #{self.placed_count}: {self.target_cube}")
            self._enter_retract(10)
            return

        obs = {
            "joint_pos": torch.from_numpy(q_pol - DEFAULT_JOINT_POS).float().to(self.device),
            "joint_vel": torch.from_numpy(self.dof_vel).float().to(self.device),
            "eef_pos": torch.from_numpy(eef_pos).float().to(self.device),
            "eef_quat": torch.from_numpy(eef_quat).float().to(self.device),
            "gripper_pos": torch.tensor([self.dof_pos[7], -self.dof_pos[8]], dtype=torch.float32, device=self.device),
            "object": torch.from_numpy(np.concatenate([c_pos, c_quat, c_pos - eef_pos])).float().to(self.device),
        }
        with torch.no_grad():
            act = np.asarray(self.policy(obs), dtype=np.float32).reshape(-1)

        self.attempt_steps += 1
        if self.attempt_steps >= 240:
            self._enter_retract(6)
            return

        task_err = np.concatenate([act[:3] * IK_SCALE, _delta_rot_error(eef_quat, act[3:6] * IK_SCALE)])
        jjt = jac @ jac.T + (IK_DAMPING**2) * np.eye(6, dtype=np.float32)
        q_next = np.clip(q_pol[:7] + jac.T @ np.linalg.solve(jjt, task_err), JOINT_LOWER, JOINT_UPPER)

        cmd = self.dof_pos.copy()
        cmd[:7] = q_next
        cmd[6] = np.clip(q_next[6] + GRASP_WRIST_YAW_OFFSET, JOINT_LOWER[6], JOINT_UPPER[6])
        cmd[7:] = 0.04 if act[6] >= 0.0 else 0.0
        self._publish_cmd(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=_default_bc_ckpt())
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = FrankaBCRos2Controller(args.checkpoint)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
