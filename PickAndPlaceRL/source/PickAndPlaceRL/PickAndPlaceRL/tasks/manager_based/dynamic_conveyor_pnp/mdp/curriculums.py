# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Performance-gated Reverse Curriculum for Dynamic Conveyor Pick-and-Place."""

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
) -> float:
    """Decay Reverse-Curriculum ratio from ``init_prob`` -> ``0.0`` purely as Forward PnP succeeds."""
    if init_prob <= 0.0:
        env._reverse_curriculum_prob = 0.0
        return 0.0

    if int(env.common_step_counter) < min_warmup_steps:
        env._reverse_curriculum_prob = float(init_prob)
        return float(init_prob)

    fwd_ema = float(getattr(env, "_forward_success_ema", 0.0))
    perf_scale = max(0.0, min(1.0, (0.65 - fwd_ema) / 0.55))
    new_prob = float(init_prob) * perf_scale

    prev_prob = float(getattr(env, "_reverse_curriculum_prob", init_prob))
    cur_prob = min(prev_prob, new_prob)
    if cur_prob < 0.02:
        cur_prob = 0.0

    env._reverse_curriculum_prob = cur_prob
    return cur_prob
