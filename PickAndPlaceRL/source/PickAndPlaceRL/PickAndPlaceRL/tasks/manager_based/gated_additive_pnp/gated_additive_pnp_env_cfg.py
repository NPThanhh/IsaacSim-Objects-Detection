# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Pick-Rotate-90-Release Gated Cumulative Reward Baseline (Ablation 2).

Uses the EXACT SAME 5 stage sub-formulas and sequential unlock gates (future stages = 0)
as ``PickandplacerlEnvCfg``, EXCEPT earlier stages remain active in a cumulative sum (`+`)
instead of being replaced by frozen constants via ``torch.where``.
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from PickAndPlaceRL.tasks.manager_based.pickandplacerl.mdp.utils import (
    CUBE_REST_Z,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
)
from PickAndPlaceRL.tasks.manager_based.pickandplacerl.pickandplacerl_env_cfg import PickandplacerlEnvCfg

from . import mdp


@configclass
class GatedAdditiveRewardsCfg:
    """Sequentially gated cumulative reward (future = 0, past stays active) + identical penalties."""

    gated_cumulative_pnp = RewTerm(
        func=mdp.gated_cumulative_pnp_reward,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "target_pos": DEFAULT_TARGET_POS,
            "table_pick_z": CUBE_REST_Z,
            "lift_clear_z": 0.100,
            "cube_size": CUBE_SIZE,
        },
    )
    arm_action_rate = RewTerm(func=mdp.arm_action_rate_l2, weight=-0.003)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )
    wrist_posture = RewTerm(
        func=mdp.arm_nullspace_posture_l2,
        weight=-0.002,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint[5-7]"])},
    )
    cube_dropped_penalty = RewTerm(
        func=mdp.is_terminated_term,
        weight=-5.0,
        params={"term_keys": "cube_dropping"},
    )


@configclass
class GatedAdditivePnpEnvCfg(PickandplacerlEnvCfg):
    """Training configuration for the Sequentially Gated Cumulative Baseline (2048 envs)."""

    rewards: GatedAdditiveRewardsCfg = GatedAdditiveRewardsCfg()


@configclass
class GatedAdditivePnpEnvCfg_PLAY(GatedAdditivePnpEnvCfg):
    """Evaluation / visualization config: 100% Forward conveyor spawns + EEF coordinate frames."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.scene.ee_frame.debug_vis = True
        self.events.reset_episode.params["init_reverse_prob"] = 0.0
        self.events.reset_episode.params["arm_noise_std"] = 0.0
        self.curriculum.reverse_curriculum.params["init_prob"] = 0.0
