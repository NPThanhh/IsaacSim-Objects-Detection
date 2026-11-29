# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Gym registrations for Problem 2: Continuous Dynamic Moving-Conveyor Pick-and-Place."""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Franka-PnP-Dynamic-Conveyor-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dynamic_conveyor_env_cfg:DynamicConveyorEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DynamicConveyorPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Franka-PnP-Dynamic-Conveyor-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dynamic_conveyor_env_cfg:DynamicConveyorEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DynamicConveyorPPORunnerCfg",
    },
)
