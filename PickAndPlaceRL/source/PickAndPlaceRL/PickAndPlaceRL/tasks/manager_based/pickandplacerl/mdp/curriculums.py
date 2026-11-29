# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Performance-gated curriculum terms for Franka Pick-Rotate-Release."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def adaptive_reverse_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    init_prob: float = 0.15,
    min_warmup_steps: int = 4800,
    full_forward_steps: int = 48000,
) -> float:
    """Performance-gated Reverse Curriculum: ONLY decays to 0 once Forward episodes actually succeed!

    Previously, decaying purely by step count caused the policy to forget Stage 4/5 release before
    Forward episodes reached the +Y side table. Now ``reverse_prob`` stays >= 0.15 until
    ``_forward_success_ema`` climbs past 15%, then smoothly anneals to 0.0 at >= 65% success.
    """
    if init_prob <= 0.0:
        env._reverse_curriculum_prob = 0.0
        return 0.0

    step = int(env.common_step_counter)
    if step < min_warmup_steps:
        env._reverse_curriculum_prob = float(init_prob)
        return float(init_prob)

    fwd_ema = float(getattr(env, "_forward_success_ema", 0.0))
    # Purely performance-driven decay: 1.0 at <= 10% forward success -> 0.0 at >= 65% forward success
    perf_scale = max(0.0, min(1.0, (0.65 - fwd_ema) / 0.55))
    new_prob = float(init_prob) * perf_scale

    prev_prob = float(getattr(env, "_reverse_curriculum_prob", init_prob))
    cur_prob = min(prev_prob, new_prob)
    if cur_prob < 0.02:
        cur_prob = 0.0

    env._reverse_curriculum_prob = cur_prob
    return cur_prob
