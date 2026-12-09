# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registrations for Ablation 2: Sequentially Gated Cumulative Reward (Future = 0, Past Active)."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Franka-PnP-Gated-Additive-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gated_additive_pnp_env_cfg:GatedAdditivePnpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:GatedAdditivePnpPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-PnP-Gated-Additive-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.gated_additive_pnp_env_cfg:GatedAdditivePnpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:GatedAdditivePnpPPORunnerCfg",
    },
)
