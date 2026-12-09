# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registrations for Ablation Baseline: Linear Additive Reward Pick-and-Place."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Franka-PnP-Additive-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.additive_pnp_env_cfg:AdditivePnpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AdditivePnpPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-PnP-Additive-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.additive_pnp_env_cfg:AdditivePnpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:AdditivePnpPPORunnerCfg",
    },
)
