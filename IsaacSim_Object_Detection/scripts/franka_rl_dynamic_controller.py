#!/usr/bin/env python3
"""Unified ROS 2 Franka RL Conveyor Controller (supports both 50-dim dynamic & 47-dim static checkpoints).

Communicates 100% via Isaac Sim GUI Action Graphs:
  - Subscribes: /franka/joint_states  (sensor_msgs/msg/JointState)
  - Subscribes: /franka/cubes_tf      (tf2_msgs/msg/TFMessage, parentPrim = panda_link0)
  - Publishes : /franka/joint_command (sensor_msgs/msg/JointState, rad for arm & m for fingers)
  - Optional  : /franka/table_cam/rgb & /franka/wrist_cam/rgb when --record-dir is set
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from tf2_msgs.msg import TFMessage

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from franka_kinematics import (
    ACTION_CLIP,
    AMBUSH_JOINT_POS,
    ARM_ACTION_SCALE,
    DOF_NAMES,
    FrankaActorPolicy,
    canonical_cube_quat,
    decode_relative_joint_action,
    franka_tcp_pose,
    ros_img_to_rgb,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_PATH = str(
    REPO_ROOT / "PickAndPlaceRL/logs/rsl_rl/franka_dynamic_conveyor_pnp/2026-11-27_21-08-33/model_2499.pt"
)

PICK_WINDOW_X = (0.32, 0.72)
PICK_WINDOW_Y = (-0.42, 0.24)
CONTROL_DT = 0.02  # 50 Hz

# 50-dim Dynamic Conveyor target vs 47-dim Rotate-Release target & Z offset
DYNAMIC_TARGET_POS = np.array([0.00, 0.46, 0.0480], dtype=np.float32)
STATIC_TARGET_POS = np.array([0.00, 0.46, 0.1013], dtype=np.float32)
STATIC_BELT_Z_OFFSET = 0.024


class FrankaRLRos2Controller(Node):
    """ROS 2 50 Hz closed-loop controller executing PPO policies over Action Graphs."""

    def __init__(
        self,
        ckpt_path: str,
        joints_topic: str = "/franka/joint_states",
        cmd_topic: str = "/franka/joint_command",
        cubes_tf_topic: str = "/franka/cubes_tf",
        record_dir: str | None = None,
        target_color: str = "any",
    ):
        super().__init__("franka_rl_controller")
        self.policy = FrankaActorPolicy(ckpt_path, device="cuda:0")
        self.get_logger().info(f"Loaded {self.policy.obs_dim}-dim RL policy: {ckpt_path}")

        self.dof_pos: np.ndarray | None = None
        self.dof_vel = np.zeros(9, dtype=np.float32)
        self.prev_dof_pos: np.ndarray | None = None
        self.prev_joint_t: float | None = None

        # Cube states expressed in the panda_link0 base frame (from IsaacComputeTransformTree)
        self.cubes_pose: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.cubes_vel: dict[str, np.ndarray] = {}
        self.cubes_last_t: dict[str, float] = {}

        self.active_cube: str | None = None
        self.placed_cubes: set[str] = set()
        self.last_action = np.zeros(8, dtype=np.float32)
        self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.release_hold_steps = 0
        self.attempt_steps = 0
        self.placed_count = 0
        self.last_sim_t = 0.0

        # Optional RGB + proprioception recorder for downstream VLA (SmolVLA / GR00T) fine-tuning
        self.record_dir = record_dir
        self.color_mode = target_color.lower()
        self.current_target_color = (
            random.choice(["red", "green", "white"]) if self.color_mode == "random" else self.color_mode
        )
        self.latest_table_rgb: np.ndarray | None = None
        self.latest_wrist_rgb: np.ndarray | None = None
        self.ep_buf: dict[str, list[np.ndarray]] = {"table": [], "wrist": [], "state": [], "action": []}

        self.create_subscription(JointState, joints_topic, self.on_joint_states, 10)
        self.create_subscription(TFMessage, cubes_tf_topic, self.on_cubes_tf, 10)
        self.cmd_pub = self.create_publisher(JointState, cmd_topic, 10)

        if self.record_dir:
            os.makedirs(self.record_dir, exist_ok=True)
            self.create_subscription(Image, "/franka/table_cam/rgb", self._on_table_cam, 5)
            self.create_subscription(Image, "/franka/wrist_cam/rgb", self._on_wrist_cam, 5)
            self.get_logger().info(f"[VLA Recorder] Saving .npz demos to {self.record_dir}")

        self.create_timer(CONTROL_DT, self.step_control)

    def _reset_session_state(self):
        """Clear per-episode cube history when Isaac Sim timeline resets (STOP -> PLAY)."""
        self.placed_cubes.clear()
        self.cubes_pose.clear()
        self.cubes_vel.clear()
        self.cubes_last_t.clear()
        self.active_cube = None
        self.last_action[:] = 0.0
        self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.release_hold_steps = 0
        self.attempt_steps = 0
        for buf in self.ep_buf.values():
            buf.clear()
        self.get_logger().info("Simulation timeline reset -> Cleared cube tracking state.")

    def _on_table_cam(self, msg: Image):
        img = ros_img_to_rgb(msg)
        if img is not None:
            self.latest_table_rgb = img

    def _on_wrist_cam(self, msg: Image):
        img = ros_img_to_rgb(msg)
        if img is not None:
            self.latest_wrist_rgb = img

    def on_joint_states(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in DOF_NAMES):
            return
        t_now = (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9) or time.monotonic()
        pos = np.array([msg.position[idx[n]] for n in DOF_NAMES], dtype=np.float32)
        if len(msg.velocity) == len(msg.name):
            vel = np.array([msg.velocity[idx[n]] for n in DOF_NAMES], dtype=np.float32)
        elif self.prev_dof_pos is not None and self.prev_joint_t and (t_now - self.prev_joint_t) > 1e-4:
            vel = (pos - self.prev_dof_pos) / float(t_now - self.prev_joint_t)
        else:
            vel = self.dof_vel
        self.dof_pos, self.dof_vel = pos, vel
        self.prev_dof_pos, self.prev_joint_t = pos, t_now

    def on_cubes_tf(self, msg: TFMessage):
        """Update cube poses, reset on timeline rewind, and estimate conveyor velocity via EMA."""
        if not msg.transforms:
            return
        st = msg.transforms[0].header.stamp
        t_pkt = (st.sec + st.nanosec * 1e-9) or time.monotonic()
        # Backward jump in simulation timestamp indicates the user restarted playback in Isaac Sim
        if self.last_sim_t > 0.5 and t_pkt < self.last_sim_t - 0.2:
            self._reset_session_state()
        self.last_sim_t = t_pkt

        for tf in msg.transforms:
            cid = tf.child_frame_id.strip("/")
            if not cid:
                continue
            tr, rot = tf.transform.translation, tf.transform.rotation
            pos = np.array([tr.x, tr.y, tr.z], dtype=np.float32)
            quat = canonical_cube_quat(rot.x, rot.y, rot.z, rot.w)

            # Re-enable a cube if a loop/spawner recycles it back onto the upstream input belt
            if cid in self.placed_cubes and (0.30 <= pos[0] <= 0.75) and (pos[1] < -0.05) and (pos[2] > 0.01):
                self.placed_cubes.discard(cid)

            if -0.95 <= pos[1] <= 0.65 and -0.20 <= pos[0] <= 0.85:
                prev_pose, prev_t = self.cubes_pose.get(cid), self.cubes_last_t.get(cid)
                if prev_pose is not None and prev_t is not None and (1e-3 < (t_pkt - prev_t) < 0.25):
                    raw_v = np.clip((pos - prev_pose[0]) / (t_pkt - prev_t), -1.5, 1.5)
                    self.cubes_vel[cid] = 0.65 * self.cubes_vel.get(cid, raw_v) + 0.35 * raw_v

            self.cubes_pose[cid] = (pos, quat)
            self.cubes_last_t[cid] = t_pkt

    def _publish_cmd(self, dof9: np.ndarray):
        """Publish target joint positions (rad for 7 arm joints, meters for 2 fingers)."""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = DOF_NAMES
        msg.position = [float(v) for v in dof9]
        self.cmd_pub.publish(msg)

    def _select_fifo_cube(self) -> tuple[str | None, bool]:
        """Select the furthest downstream unplaced cube inside the pick window."""
        cands, any_in_view = [], False
        for cid, (pos, _) in self.cubes_pose.items():
            if cid in self.placed_cubes:
                continue
            if PICK_WINDOW_X[0] <= pos[0] <= PICK_WINDOW_X[1] and -0.45 <= pos[1] <= 0.35:
                any_in_view = True
            if self.current_target_color not in ("any", "all") and self.current_target_color not in cid.lower():
                continue
            if PICK_WINDOW_X[0] <= pos[0] <= PICK_WINDOW_X[1] and PICK_WINDOW_Y[0] <= pos[1] <= PICK_WINDOW_Y[1]:
                cands.append((pos[1], cid))
        if not cands:
            return None, any_in_view
        cands.sort(key=lambda item: item[0], reverse=True)
        return cands[0][1], any_in_view

    def _record_step(self, act: np.ndarray, is_idle: bool = False):
        if not self.record_dir or self.dof_pos is None or self.latest_table_rgb is None or self.latest_wrist_rgb is None:
            return
        if is_idle and len(self.ep_buf["action"]) >= 100:
            for buf in self.ep_buf.values():
                buf.pop(0)
        self.ep_buf["table"].append(self.latest_table_rgb)
        self.ep_buf["wrist"].append(self.latest_wrist_rgb)
        self.ep_buf["state"].append(self.dof_pos.copy())
        self.ep_buf["action"].append(act.copy())

    def _save_episode(self):
        if not self.record_dir or not self.ep_buf["action"]:
            return
        label = self.current_target_color if self.current_target_color not in ("any", "all") else "target"
        out_path = os.path.join(self.record_dir, f"ep_{self.placed_count:04d}_{label}.npz")
        np.savez_compressed(
            out_path,
            table=np.stack(self.ep_buf["table"]),
            wrist=np.stack(self.ep_buf["wrist"]),
            state=np.stack(self.ep_buf["state"]),
            action=np.stack(self.ep_buf["action"]),
            prompt=f"Pick the {label} cube from the moving conveyor and place it on the exit belt.",
        )
        self.get_logger().info(f"[VLA Recorder] Saved {out_path} ({len(self.ep_buf['action'])} frames)")
        for buf in self.ep_buf.values():
            buf.clear()
        if self.color_mode == "random":
            self.current_target_color = random.choice(["red", "green", "white"])

    def _build_obs(self, tcp_pos: np.ndarray, tcp_quat: np.ndarray, finger_w: float, c_pos: np.ndarray, c_quat: np.ndarray, c_vel: np.ndarray) -> np.ndarray:
        if self.policy.obs_dim == 47:
            tcp_obs = tcp_pos.copy()
            c_obs = c_pos.copy()
            tcp_obs[2] -= STATIC_BELT_Z_OFFSET
            c_obs[2] -= STATIC_BELT_Z_OFFSET
            parts = [
                self.dof_pos - AMBUSH_JOINT_POS,
                self.dof_vel,
                tcp_obs,
                tcp_quat,
                np.array([finger_w], np.float32),
                c_obs,
                c_quat,
                c_obs - tcp_obs,
                STATIC_TARGET_POS - c_obs,
                self.last_action,
            ]
        else:
            parts = [
                self.dof_pos - AMBUSH_JOINT_POS,
                self.dof_vel,
                tcp_pos,
                tcp_quat,
                np.array([finger_w], np.float32),
                c_pos,
                c_quat,
                c_vel,
                c_pos - tcp_pos,
                DYNAMIC_TARGET_POS - c_pos,
                self.last_action,
            ]
        return np.concatenate(parts).astype(np.float32)

    def step_control(self):
        if self.dof_pos is None:
            return
        fifo_cand, any_in_view = self._select_fifo_cube()

        if self.active_cube is None:
            if fifo_cand is None:
                dq_idle = 0.12 * (AMBUSH_JOINT_POS[:7] - self.dof_pos[:7])
                act_idle = np.zeros(8, dtype=np.float32)
                act_idle[:7] = np.clip(dq_idle / ARM_ACTION_SCALE, -ACTION_CLIP, ACTION_CLIP)
                act_idle[7] = 1.0
                if any_in_view:
                    self._record_step(act_idle, is_idle=True)

                cmd = AMBUSH_JOINT_POS.copy()
                cmd[:7] = 0.88 * self.dof_pos[:7] + 0.12 * AMBUSH_JOINT_POS[:7]
                self._publish_cmd(cmd)
                return

            self.active_cube = fifo_cand
            self.attempt_steps = 0
            self.release_hold_steps = 0
            vy = self.cubes_vel.get(fifo_cand, np.zeros(3, dtype=np.float32))[1]
            self.get_logger().info(f"Intercepting {self.active_cube} (vel_y={vy:+.3f} m/s)")

        pose = self.cubes_pose.get(self.active_cube)
        c_pos, c_quat = pose if pose is not None else (None, None)
        finger_w = float(self.dof_pos[7] + self.dof_pos[8])

        if (c_pos is None) or (c_pos[2] < -0.10) or (c_pos[0] > 0.28 and c_pos[1] > 0.38 and c_pos[2] < 0.07):
            self.get_logger().warn(f"Skipped passed cube {self.active_cube} -> Hunting next cube.")
            self.placed_cubes.add(self.active_cube)
            self.active_cube = None
            for buf in self.ep_buf.values():
                buf.clear()
            return

        c_vel = self.cubes_vel.get(self.active_cube, np.zeros(3, dtype=np.float32))
        tcp_pos, tcp_quat = franka_tcp_pose(self.dof_pos[:7], self.ref_tcp_quat)
        self.ref_tcp_quat = tcp_quat

        act = self.policy.act_inference(self._build_obs(tcp_pos, tcp_quat, finger_w, c_pos, c_quat, c_vel))
        self.last_action = act
        self.attempt_steps += 1
        self._record_step(act, is_idle=False)
        self._publish_cmd(decode_relative_joint_action(self.dof_pos, act))

        at_exit = (c_pos[1] > 0.34) and (abs(c_pos[0]) < 0.18) and (c_pos[2] < 0.12)
        self.release_hold_steps = (self.release_hold_steps + 1) if (at_exit and act[7] >= 0.0 and finger_w > 0.062) else 0

        if self.release_hold_steps >= 8 or self.attempt_steps >= 350:
            if self.release_hold_steps >= 8:
                self.placed_count += 1
                self.get_logger().info(f"Placed #{self.placed_count}: {self.active_cube}")
                self._save_episode()
            else:
                for buf in self.ep_buf.values():
                    buf.clear()
            self.placed_cubes.add(self.active_cube)
            self.active_cube = None


def parse_args(argv: list[str] | None = None, default_ckpt: str = DEFAULT_CHECKPOINT_PATH):
    parser = argparse.ArgumentParser(description="Franka RL Conveyor Controller over ROS 2 Action Graph")
    parser.add_argument("--checkpoint", default=default_ckpt, help="Path to rsl_rl model_*.pt checkpoint")
    parser.add_argument("--joints-topic", default="/franka/joint_states")
    parser.add_argument("--cmd-topic", default="/franka/joint_command")
    parser.add_argument("--cubes-tf-topic", default="/franka/cubes_tf")
    parser.add_argument("--record-dir", default=None, help="Optional directory to record VLA .npz episodes")
    parser.add_argument("--target-color", default="any", choices=["any", "red", "green", "white", "random"])
    return parser.parse_known_args(argv)


def main(argv: list[str] | None = None, default_ckpt: str = DEFAULT_CHECKPOINT_PATH):
    args, ros_args = parse_args(argv, default_ckpt=default_ckpt)
    rclpy.init(args=ros_args)
    node = FrankaRLRos2Controller(
        ckpt_path=args.checkpoint,
        joints_topic=args.joints_topic,
        cmd_topic=args.cmd_topic,
        cubes_tf_topic=args.cubes_tf_topic,
        record_dir=args.record_dir,
        target_color=args.target_color,
    )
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
