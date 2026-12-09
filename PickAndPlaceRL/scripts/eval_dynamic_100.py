#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Đánh giá tự động 100 lần thử (Headless, không bật viz) cho bài Dynamic Conveyor PnP.

Cách chạy tại thư mục `PickAndPlaceRL` (môi trường `env_isaaclab`):
    # 1. Test 100 lần trên dải tốc độ băng chuyền ngẫu nhiên [0.06 -> 0.20 m/s]:
    python scripts/eval_dynamic_100.py

    # 2. Hoặc test 100 lần ở tốc độ cố định 0.14 m/s:
    python scripts/eval_dynamic_100.py --speed_range 0.14 0.14
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
from pathlib import Path
import sys
import time

# Đảm bảo luôn tìm thấy package PickAndPlaceRL từ thư mục source/
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_PKG = _PROJECT_ROOT / "source" / "PickAndPlaceRL"
if str(_SOURCE_PKG) not in sys.path:
    sys.path.insert(0, str(_SOURCE_PKG))

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import PickAndPlaceRL.tasks  # noqa: F401
from PickAndPlaceRL.tasks.manager_based.dynamic_conveyor_pnp.mdp.utils import (
    CUBE_REST_Z,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
    as_torch,
    check_is_grasped,
    get_finger_width,
    get_target_pos_env,
)

_DEFAULT_CKPT = str(
    _PROJECT_ROOT
    / "logs"
    / "rsl_rl"
    / "franka_dynamic_conveyor_pnp"
    / "2026-11-27_21-08-33"
    / "model_2499.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Headless 100-trial evaluation for Dynamic Conveyor PnP.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Franka-PnP-Dynamic-Conveyor-Play-v0",
        help="Gym task ID to evaluate.",
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=100,
        help="Tổng số lần thử độc lập cần thống kê (mặc định: 100).",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=20,
        help="Số môi trường chạy song song để gom đủ num_trials nhanh (mặc định: 20).",
    )
    parser.add_argument(
        "--speed_range",
        type=float,
        nargs=2,
        default=[0.06, 0.20],
        metavar=("V_MIN", "V_MAX"),
        help="Dải tốc độ băng chuyền (m/s) dọc trục +Y (mặc định: 0.06 0.20).",
    )
    parser.add_argument(
        "--return_prob",
        type=float,
        default=0.0,
        help="Xác suất khởi tạo cánh tay vừa đặt hàng xong quay về đón gạch mới (mặc định: 0.0).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed đánh giá.")
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)

    # Mặc định chạy Headless hoàn toàn (không mở cửa sổ viz)
    parser.set_defaults(headless=True, checkpoint=_DEFAULT_CKPT)
    args_cli, hydra_args = setup_preset_cli(parser, agent_library="rsl_rl")
    sys.argv = [sys.argv[0]] + hydra_args
    return args_cli


def main() -> None:
    args_cli = parse_args()
    torch.manual_seed(args_cli.seed)
    installed_rsl_ver = metadata.version("rsl-rl-lib")

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_rsl_ver)

    # Cấu hình môi trường 100% Forward (không dùng Reverse Curriculum mồi)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.ee_frame.debug_vis = False
    env_cfg.seed = args_cli.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    reset_params = env_cfg.events.reset_episode.params
    reset_params["init_reverse_prob"] = 0.0
    reset_params["return_from_place_prob"] = float(args_cli.return_prob)
    reset_params["belt_speed_range"] = (float(args_cli.speed_range[0]), float(args_cli.speed_range[1]))
    reset_params["arm_noise_std"] = 0.0
    env_cfg.curriculum.reverse_curriculum.params["init_prob"] = 0.0

    resume_path = retrieve_file_path(args_cli.checkpoint)
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Không tìm thấy file checkpoint tại: {resume_path}")

    print("=" * 74)
    print(f"[EVAL] Bắt đầu test {args_cli.num_trials} lần thử (Headless, num_envs={args_cli.num_envs})")
    print(f"[EVAL] Checkpoint : {resume_path}")
    print(f"[EVAL] Tốc độ băng: {args_cli.speed_range[0]:.2f} -> {args_cli.speed_range[1]:.2f} m/s")
    print("=" * 74)

    t_start = time.time()
    with launch_simulation(env_cfg, args_cli):
        raw_env = gym.make(args_cli.task, cfg=env_cfg)
        base_env = raw_env.unwrapped
        vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)

        runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(resume_path)
        policy = runner.get_inference_policy(device=base_env.device)
        if version.parse(installed_rsl_ver) < version.parse("4.0.0"):
            policy_nn = runner.alg.policy if version.parse(installed_rsl_ver) >= version.parse("2.3.0") else runner.alg.actor_critic
        else:
            policy_nn = None

        obs = vec_env.get_observations()
        device = base_env.device
        num_envs = base_env.num_envs

        # Bộ nhớ theo dõi từng pha đạt được trong mỗi episode trước khi môi trường tự reset
        ever_grasped = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ever_picked_lifted = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ever_at_target = torch.zeros(num_envs, dtype=torch.bool, device=device)
        ever_released_clean = torch.zeros(num_envs, dtype=torch.bool, device=device)

        records: list[dict[str, float | bool]] = []
        orig_reset_idx = base_env._reset_idx

        robot_cfg = SceneEntityCfg("robot")
        ee_cfg = SceneEntityCfg("ee_frame")
        cube_cfg = SceneEntityCfg("cube")
        cube_obj = base_env.scene["cube"]
        target_env = get_target_pos_env(base_env, DEFAULT_TARGET_POS)

        def _update_step_flags() -> None:
            cube_pos = as_torch(cube_obj.data.root_pos_w) - base_env.scene.env_origins
            cube_lin_vel = as_torch(cube_obj.data.root_lin_vel_w)
            cube_ang_vel = as_torch(cube_obj.data.root_ang_vel_w)
            is_grasped = check_is_grasped(base_env, robot_cfg, ee_cfg, cube_cfg, cube_size=CUBE_SIZE)
            finger_w = get_finger_width(base_env, robot_cfg)

            lifted = is_grasped & (cube_pos[:, 2] > (CUBE_REST_Z + 0.025))
            xy_err = torch.linalg.norm(cube_pos[:, :2] - target_env[:, :2], dim=-1)
            at_target = (xy_err < 0.038) & (torch.abs(cube_pos[:, 2] - target_env[:, 2]) < 0.018)
            spd = torch.linalg.norm(cube_lin_vel, dim=-1) + 0.2 * torch.linalg.norm(cube_ang_vel, dim=-1)
            rel_clean = at_target & (~is_grasped) & (spd < 0.035) & (finger_w > 0.067)

            ever_grasped.logical_or_(is_grasped)
            ever_picked_lifted.logical_or_(lifted)
            ever_at_target.logical_or_(at_target)
            ever_released_clean.logical_or_(rel_clean)

        def _hooked_reset_idx(env_ids: torch.Tensor | None) -> None:
            if env_ids is None:
                ids = torch.arange(num_envs, device=device)
            else:
                ids = env_ids
            # Chỉ ghi nhận các episode đã thực sự chạy (>= 1 bước)
            valid_mask = base_env.episode_length_buf[ids] > 0
            valid_ids = ids[valid_mask]

            if valid_ids.numel() > 0 and len(records) < args_cli.num_trials:
                _update_step_flags()
                ep_comp = getattr(base_env, "_ep_task_completed", torch.zeros(num_envs, dtype=torch.bool, device=device))
                belt_spd = getattr(base_env, "_conveyor_belt_speed", torch.zeros(num_envs, device=device))
                missed_t = base_env.termination_manager.get_term("cube_missed")
                dropped_t = base_env.termination_manager.get_term("cube_dropping")

                for idx_val in valid_ids.tolist():
                    if len(records) >= args_cli.num_trials:
                        break
                    records.append(
                        {
                            "speed": float(belt_spd[idx_val].item()),
                            "grasped": bool(ever_grasped[idx_val].item()),
                            "picked": bool(ever_picked_lifted[idx_val].item()),
                            "at_target": bool(ever_at_target[idx_val].item()),
                            "released": bool(ever_released_clean[idx_val].item()),
                            "full_success": bool(ep_comp[idx_val].item()),
                            "missed": bool(missed_t[idx_val].item()),
                            "dropped": bool(dropped_t[idx_val].item()),
                        }
                    )
                print(f"  -> Đã hoàn tất: {len(records)}/{args_cli.num_trials} lần thử...")

            ever_grasped[ids] = False
            ever_picked_lifted[ids] = False
            ever_at_target[ids] = False
            ever_released_clean[ids] = False
            orig_reset_idx(env_ids)

        base_env._reset_idx = _hooked_reset_idx

        while len(records) < args_cli.num_trials:
            with torch.inference_mode():
                _update_step_flags()
                actions = policy(obs)
                obs, _, dones, _ = vec_env.step(actions)
                if version.parse(installed_rsl_ver) >= version.parse("4.0.0"):
                    policy.reset(dones)
                elif policy_nn is not None:
                    policy_nn.reset(dones)

        elapsed = time.time() - t_start
        n = len(records)
        n_grasp = sum(1 for r in records if r["grasped"])
        n_pick = sum(1 for r in records if r["picked"])
        n_targ = sum(1 for r in records if r["at_target"])
        n_rel = sum(1 for r in records if r["released"])
        n_succ = sum(1 for r in records if r["full_success"])
        n_miss = sum(1 for r in records if r["missed"])
        n_drop = sum(1 for r in records if r["dropped"])
        n_tout_fail = n - n_succ - n_miss - n_drop

        print("\n" + "=" * 74)
        print(f" KẾT QUẢ THỐNG KÊ {n} LẦN THỬ — DYNAMIC CONVEYOR PICK-AND-PLACE")
        print("=" * 74)
        print(f"  Thời gian chạy đánh giá          : {elapsed:.1f} giây")
        print(f"  1. Chạm & Bóp kẹp dính gạch      : {n_grasp:3d}/{n}  ({100.0 * n_grasp / n:5.1f}%)")
        print(f"  2. Gắp & Nhấc bổng khỏi băng tải : {n_pick:3d}/{n}  ({100.0 * n_pick / n:5.1f}%)  <-- Tỉ lệ Gắp OK")
        print(f"  3. Đưa sang trúng ô băng tải ra  : {n_targ:3d}/{n}  ({100.0 * n_targ / n:5.1f}%)")
        print(f"  4. Hạ tĩnh & Mở kẹp nhả sạch     : {n_rel:3d}/{n}  ({100.0 * n_rel / n:5.1f}%)")
        print(f"  5. Hoàn tất trọn vẹn (+ Rút tay) : {n_succ:3d}/{n}  ({100.0 * n_succ / n:5.1f}%)  <-- Tỉ lệ Full PnP OK")
        print("-" * 74)
        print("  Phân loại các pha chưa trọn vẹn:")
        print(f"    - Trôi lọt qua cửa sổ gắp (Missed)  : {n_miss:3d}/{n}  ({100.0 * n_miss / n:5.1f}%)")
        print(f"    - Rơi gạch xuống sàn (Dropped)      : {n_drop:3d}/{n}  ({100.0 * n_drop / n:5.1f}%)")
        print(f"    - Hết giờ chưa rút tay kịp (Timeout): {n_tout_fail:3d}/{n}  ({100.0 * n_tout_fail / n:5.1f}%)")

        if args_cli.speed_range[1] - args_cli.speed_range[0] > 0.01:
            print("-" * 74)
            print("  Tỉ lệ theo dải tốc độ băng chuyền:")
            tiers = [
                ("Chậm       (0.06 – 0.11 m/s)", 0.00, 0.11),
                ("Trung bình (0.11 – 0.16 m/s)", 0.11, 0.16),
                ("Nhanh      (0.16 – 0.21 m/s)", 0.16, 0.25),
            ]
            for name, lo, hi in tiers:
                sub = [r for r in records if lo <= float(r["speed"]) < hi]
                if sub:
                    sp_pick = sum(1 for r in sub if r["picked"])
                    sp_succ = sum(1 for r in sub if r["full_success"])
                    print(
                        f"    * {name}: {len(sub):2d} mẫu | "
                        f"Gắp OK: {100.0 * sp_pick / len(sub):5.1f}% | "
                        f"Full PnP OK: {100.0 * sp_succ / len(sub):5.1f}%"
                    )
        print("=" * 74, flush=True)

        vec_env.close()


if __name__ == "__main__":
    main()
