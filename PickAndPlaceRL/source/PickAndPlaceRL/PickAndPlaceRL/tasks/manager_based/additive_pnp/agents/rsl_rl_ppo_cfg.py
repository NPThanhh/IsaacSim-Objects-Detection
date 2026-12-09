# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Asymmetric Actor-Critic PPO configuration (rsl_rl) for the Additive Reward Baseline."""

from isaaclab.utils.configclass import configclass

from PickAndPlaceRL.tasks.manager_based.pickandplacerl.agents.rsl_rl_ppo_cfg import PPORunnerCfg


@configclass
class AdditivePnpPPORunnerCfg(PPORunnerCfg):
    """Identical PPO hyperparameters as ``PPORunnerCfg``, logged under a dedicated experiment name."""

    experiment_name = "franka_pnp_additive_baseline"
