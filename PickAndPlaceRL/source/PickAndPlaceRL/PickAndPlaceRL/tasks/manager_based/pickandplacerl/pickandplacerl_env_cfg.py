# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka Pick-and-Place Rotate 90 deg & Release environment configuration.

Scene layout (env origin at robot base [0, 0, 0], ground at z = -1.05):
  - Robot: Gravity-compensated Franka Emika Panda mounted on a pedestal at (0, 0, 0).
  - Pick zone (+X): Conveyor belt surface at z = 0.0 with a ~4 cm cube spawned in front of the robot.
  - Place & Release zone (+Y, rotated 90 deg left): Side table at (0.00, 0.46), top at z = 0.0812 m,
    with a visual green target pad indicating the placement slot.
"""

from __future__ import annotations

import os

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG  # isort: skip

from . import mdp
from .mdp.utils import (
    BELT_CENTER_X,
    BELT_LENGTH_Y,
    BELT_THICKNESS,
    BELT_WIDTH_X,
    CUBE_REST_Z,
    CUBE_SCALE,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
    GROUND_Z,
    SIDE_TABLE_CENTER_XY,
    SIDE_TABLE_SIZE_XY,
    SIDE_TABLE_THICKNESS,
    SIDE_TABLE_TOP_Z,
)

##
# Local Offline USD Asset Resolution (falls back to Nucleus if absent)
##

_LOCAL_ISAAC_CANDIDATE = "/home/npthanh/isaacsim_assets/Assets/Isaac/6.0/Isaac"


def _asset(rel_path: str) -> str:
    local = f"{_LOCAL_ISAAC_CANDIDATE}/{rel_path}"
    return local if os.path.isfile(local) else f"{ISAAC_NUCLEUS_DIR}/{rel_path}"


LOCAL_FRANKA_USD: str | None = (
    f"{_LOCAL_ISAAC_CANDIDATE}/IsaacLab/Robots/FrankaEmika/panda_instanceable.usd"
    if os.path.isfile(f"{_LOCAL_ISAAC_CANDIDATE}/IsaacLab/Robots/FrankaEmika/panda_instanceable.usd")
    else None
)
PEDESTAL_USD: str = _asset("Props/Mounts/ur10_mount.usd")
USE_PEDESTAL_USD: bool = os.path.isfile(PEDESTAL_USD)

# Elbow-up ready pose facing +X with J7 centered (0.7854 rad) for smooth +90 deg rotation to +Y
_FRANKA_READY_JOINT_POS: dict[str, float] = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.35,
    "panda_joint3": 0.0,
    "panda_joint4": -2.45,
    "panda_joint5": 0.0,
    "panda_joint6": 2.10,
    "panda_joint7": 0.7854,
    "panda_finger_joint.*": 0.04,
}

_HIGH_FRICTION_MAT = sim_utils.RigidBodyMaterialCfg(static_friction=1.2, dynamic_friction=1.0, restitution=0.0)


def _static_box(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    color: tuple[float, float, float],
) -> AssetBaseCfg:
    """Create a static collidable box primitive with high-friction surface."""
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=list(center), rot=[0.0, 0.0, 0.0, 1.0]),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.55),
            physics_material=_HIGH_FRICTION_MAT,
        ),
    )


def _static_column(
    name: str,
    x: float,
    y: float,
    size_x: float,
    size_y: float,
    top_z: float,
    color: tuple[float, float, float],
) -> AssetBaseCfg:
    """Create a support column extending from GROUND_Z up to top_z."""
    height = top_z - GROUND_Z
    return _static_box(name, (size_x, size_y, height), (x, y, GROUND_Z + height * 0.5), color)


def _make_franka_cfg() -> ArticulationCfg:
    """Gravity-compensated high-PD Franka config (matches real Franka FCI controller & holds pose cleanly)."""
    cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=_FRANKA_READY_JOINT_POS),
    )
    if LOCAL_FRANKA_USD is not None:
        cfg.spawn.usd_path = LOCAL_FRANKA_USD
    return cfg


def _make_ee_frame_cfg() -> FrameTransformerCfg:
    marker_cfg = FRAME_MARKER_CFG.copy()
    marker_cfg.markers["frame"].scale = (0.08, 0.08, 0.08)
    marker_cfg.markers["frame"].usd_path = _asset("Props/UIElements/frame_prim.usd")
    marker_cfg.prim_path = "/Visuals/FrameTransformer"
    return FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        visualizer_cfg=marker_cfg,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                name="end_effector",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.1034)),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_leftfinger",
                name="tool_leftfinger",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.046)),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_rightfinger",
                name="tool_rightfinger",
                offset=OffsetCfg(pos=(0.0, 0.0, 0.046)),
            ),
        ],
    )


##
# Scene Definition
##


@configclass
class PickandplacerlSceneCfg(InteractiveSceneCfg):
    """Franka on pedestal + front pick conveyor (+X) + 90-deg side place table (+Y) + cube."""

    # 1. Robot & EEF / finger frame tracker
    robot: ArticulationCfg = _make_franka_cfg()
    ee_frame: FrameTransformerCfg = _make_ee_frame_cfg()

    # 2. Robot mount pedestal
    pedestal: AssetBaseCfg = (
        AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/RobotPedestal",
            init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, GROUND_Z], rot=[0.0, 0.0, 0.0, 1.0]),
            spawn=UsdFileCfg(usd_path=PEDESTAL_USD, scale=(1.0, 1.0, 1.0)),
        )
        if USE_PEDESTAL_USD
        else _static_column("RobotPedestal", 0.0, 0.0, 0.28, 0.28, -0.001, (0.35, 0.35, 0.38))
    )

    # 3. Front Pick Conveyor Belt (+X, top surface at z = 0.0)
    belt_surface: AssetBaseCfg = _static_box(
        "ConveyorSurface",
        (BELT_WIDTH_X, BELT_LENGTH_Y, BELT_THICKNESS),
        (BELT_CENTER_X, 0.0, -BELT_THICKNESS * 0.5),
        (0.14, 0.15, 0.17),
    )
    belt_leg_left: AssetBaseCfg = _static_column(
        "ConveyorLegLeft",
        BELT_CENTER_X,
        BELT_LENGTH_Y * 0.5 - 0.08,
        BELT_WIDTH_X - 0.08,
        0.06,
        -BELT_THICKNESS,
        (0.45, 0.46, 0.49),
    )
    belt_leg_right: AssetBaseCfg = _static_column(
        "ConveyorLegRight",
        BELT_CENTER_X,
        -BELT_LENGTH_Y * 0.5 + 0.08,
        BELT_WIDTH_X - 0.08,
        0.06,
        -BELT_THICKNESS,
        (0.45, 0.46, 0.49),
    )

    # 4. Side Place Table (+Y, rotated 90 deg left of robot, top surface at SIDE_TABLE_TOP_Z)
    table_side: AssetBaseCfg = _static_box(
        "TableSide",
        (SIDE_TABLE_SIZE_XY[0], SIDE_TABLE_SIZE_XY[1], SIDE_TABLE_THICKNESS),
        (SIDE_TABLE_CENTER_XY[0], SIDE_TABLE_CENTER_XY[1], SIDE_TABLE_TOP_Z - SIDE_TABLE_THICKNESS * 0.5),
        (0.78, 0.68, 0.52),
    )
    table_side_leg: AssetBaseCfg = _static_column(
        "TableSideLeg",
        SIDE_TABLE_CENTER_XY[0],
        SIDE_TABLE_CENTER_XY[1],
        0.10,
        0.10,
        SIDE_TABLE_TOP_Z - SIDE_TABLE_THICKNESS,
        (0.45, 0.46, 0.49),
    )

    # Visual-only target marker pad on the side table
    target_slot: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TargetSlot",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[DEFAULT_TARGET_POS[0], DEFAULT_TARGET_POS[1], SIDE_TABLE_TOP_Z + 0.001],
            rot=[0.0, 0.0, 0.0, 1.0],
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.070, 0.070, 0.0015),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.80, 0.38), roughness=0.35),
        ),
    )

    # 5. Manipulated Cube (~4.02 cm blue block with high-friction surface)
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.48, 0.0, CUBE_REST_Z], rot=[0.0, 0.0, 0.0, 1.0]),
        spawn=UsdFileCfg(
            usd_path=_asset("Props/Blocks/blue_block.usd"),
            scale=(CUBE_SCALE, CUBE_SCALE, CUBE_SCALE),
            rigid_props=RigidBodyPropertiesCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
        ),
    )

    # 6. Ground plane & lighting
    plane: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, GROUND_Z]),
        spawn=GroundPlaneCfg(usd_path=_asset("Environments/Grid/default_environment.usd")),
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.80, 0.80, 0.80), intensity=2500.0),
    )


##
# MDP Settings
##


@configclass
class ActionsCfg:
    """Relative joint-position arm control (workspace-neutral across 90-deg rotation) + binary gripper."""

    arm_action: (
        mdp.RelativeJointPositionActionCfg | mdp.JointPositionActionCfg | DifferentialInverseKinematicsActionCfg
    ) = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        scale=0.08,
        use_zero_offset=True,
        clip={"panda_joint.*": (-0.16, 0.16)},
    )
    gripper_action: mdp.BinaryJointPositionActionCfg = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_finger.*"],
        open_command_expr={"panda_finger_.*": 0.04},
        close_command_expr={"panda_finger_.*": 0.0},
    )


@configclass
class ObservationsCfg:
    """Asymmetric Actor-Critic observation groups."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Deployable Actor observations using relative guidance vectors."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        eef_pos = ObsTerm(func=mdp.ee_pos_env)
        eef_quat = ObsTerm(func=mdp.ee_quat_w)
        finger_width = ObsTerm(func=mdp.gripper_width_obs)
        cube_pos = ObsTerm(func=mdp.cube_pos_env)
        cube_quat = ObsTerm(func=mdp.cube_quat_w)
        eef_to_cube = ObsTerm(func=mdp.eef_to_cube_vec)
        cube_to_target = ObsTerm(func=mdp.cube_to_target_vec)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        """Privileged Critic observations (adds object velocities, target pose, and physical grasp flag)."""

        cube_lin_vel = ObsTerm(func=mdp.cube_lin_vel_w)
        cube_ang_vel = ObsTerm(func=mdp.cube_ang_vel_w)
        is_grasped = ObsTerm(func=mdp.cube_is_grasped_obs)
        target_pos = ObsTerm(func=mdp.target_pos_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Coordinated episode reset with Adaptive Mixed Reverse Curriculum (30% Reverse -> 0%)."""

    reset_episode = EventTerm(
        func=mdp.reset_pnp_episode_mixed_curriculum,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "cube_cfg": SceneEntityCfg("cube"),
            "target_pos": DEFAULT_TARGET_POS,
            "init_reverse_prob": 0.15,
            "arm_noise_std": 0.015,
        },
    )


@configclass
class RewardsCfg:
    """5-stage strictly monotonic reward + arm-only smoothness & drop penalties."""

    staged_pnp = RewTerm(
        func=mdp.pnp_rotate_release_staged_reward,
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
class TerminationsCfg:
    """No early success termination (prevents Bellman paradox); terminate only on timeout or dropped cube."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    cube_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube")},
    )


@configclass
class CurriculumCfg:
    """Automatically decay Mixed Reverse Curriculum from 30% -> 0% as Forward PnP succeeds."""

    reverse_curriculum = CurrTerm(
        func=mdp.adaptive_reverse_curriculum,
        params={
            "init_prob": 0.15,
            "min_warmup_steps": 4800,
            "full_forward_steps": 48000,
        },
    )


##
# Environment Configurations
##


@configclass
class PickandplacerlEnvCfg(ManagerBasedRLEnvCfg):
    """Default Franka Pick-Rotate-90-Release RL Environment (tuned for 8GB+ GPU VRAM at 2048 envs)."""

    scene: PickandplacerlSceneCfg = PickandplacerlSceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        # 100 Hz physics / decimation 2 -> 50 Hz control, 5.0 s = 250 steps per episode
        self.decimation = 2
        self.episode_length_s = 5.0
        self.viewer.eye = (1.35, 0.95, 0.85)
        self.viewer.lookat = (0.25, 0.20, 0.05)

        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.01,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=2**20,
            friction_correlation_distance=0.00625,
            solve_articulation_contact_last=True,
        )


@configclass
class PickandplacerlIkRelEnvCfg(PickandplacerlEnvCfg):
    """Differential IK-Relative (DLS) variant aligned with Robot_Mimic task-space controllers."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(
                command_type="pose",
                use_relative_mode=True,
                ik_method="dls",
                ik_params={"lambda_val": 0.05},
            ),
            scale=(0.05, 0.05, 0.05, 0.02, 0.02, 0.08),
            body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=(0.0, 0.0, 0.1034)),
        )


@configclass
class PickandplacerlEnvCfg_PLAY(PickandplacerlEnvCfg):
    """Evaluation / visualization config: 100% Forward conveyor spawns + EEF coordinate frames."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.scene.ee_frame.debug_vis = True
        # Always evaluate 100% end-to-end from the front conveyor belt
        self.events.reset_episode.params["init_reverse_prob"] = 0.0
        self.events.reset_episode.params["arm_noise_std"] = 0.0
        self.curriculum.reverse_curriculum.params["init_prob"] = 0.0
