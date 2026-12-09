# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Pick-Rotate-90-Release Linear Additive Reward Baseline (Ablation Study).

Keeps Scene, Robot, Observations, Actions, Events, Terminations, and Curriculum 100% identical
to ``PickandplacerlEnvCfg``, changing ONLY ``RewardsCfg`` from a 5-stage monotonic override
to a 6-term linear sum to empirically demonstrate Reward Cliff & Holding Local Optimum collapse.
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
class AdditiveRewardsCfg:
    """Classic 6-term linear additive reward + identical smoothness & drop penalties."""

    # --- 6 Linearly Summed Task Reward Terms ---
    reaching_cube = RewTerm(
        func=mdp.reaching_cube,
        weight=1.0,
        params={
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
        },
    )
    open_before_grasp = RewTerm(
        func=mdp.open_before_grasp,
        weight=0.35,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
        },
    )
    grasping_cube = RewTerm(
        func=mdp.grasping_cube,
        weight=1.5,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "target_pos": DEFAULT_TARGET_POS,
            "table_pick_z": CUBE_REST_Z,
            "cube_size": CUBE_SIZE,
        },
    )
    lifting_cube = RewTerm(
        func=mdp.lifting_cube,
        weight=1.5,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "table_pick_z": CUBE_REST_Z,
            "lift_clear_z": 0.100,
            "cube_size": CUBE_SIZE,
        },
    )
    cube_to_target = RewTerm(
        func=mdp.cube_to_target,
        weight=3.0,
        params={
            "cube_cfg": SceneEntityCfg("cube"),
            "target_pos": DEFAULT_TARGET_POS,
        },
    )
    release_at_target = RewTerm(
        func=mdp.release_at_target,
        weight=2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "target_pos": DEFAULT_TARGET_POS,
            "cube_size": CUBE_SIZE,
        },
    )

    # --- Identical Regularization & Drop Penalties as Staged Baseline ---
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
class AdditivePnpEnvCfg(PickandplacerlEnvCfg):
    """Training configuration for the Linear Additive Reward Baseline (2048 envs)."""

    rewards: AdditiveRewardsCfg = AdditiveRewardsCfg()


@configclass
class AdditivePnpEnvCfg_PLAY(AdditivePnpEnvCfg):
    """Evaluation / visualization config: 100% Forward conveyor spawns + EEF coordinate frames."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.scene.ee_frame.debug_vis = True
        self.events.reset_episode.params["init_reverse_prob"] = 0.0
        self.events.reset_episode.params["arm_noise_std"] = 0.0
        self.curriculum.reverse_curriculum.params["init_prob"] = 0.0
