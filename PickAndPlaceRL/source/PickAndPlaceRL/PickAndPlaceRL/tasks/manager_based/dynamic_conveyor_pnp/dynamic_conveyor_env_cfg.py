# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isolated Dynamic Moving-Conveyor Pick-and-Place RL Environment (Problem 2 — No Laser Stop).

Matches Convoyer_project.usd heights 1:1 (pick belt top z = 0.0216 m, resting cube z = 0.0450 m,
outgoing +Y belt at [0.00, 0.46] top z = 0.0216 m) while continuously gliding cubes along +Y.
"""

from __future__ import annotations

import os

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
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
    BELT_SPEED_RANGE,
    BELT_THICKNESS,
    BELT_TOP_Z,
    BELT_WIDTH_X,
    CUBE_REST_Z,
    CUBE_SCALE,
    CUBE_SIZE,
    DEFAULT_TARGET_POS,
    GROUND_Z,
    MISS_Y_LIMIT,
    SIDE_BELT_CENTER_XY,
    SIDE_BELT_SIZE_XY,
    SIDE_BELT_THICKNESS,
    SIDE_BELT_TOP_Z,
)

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

_FRANKA_AMBUSH_JOINT_POS: dict[str, float] = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.35,
    "panda_joint3": 0.0,
    "panda_joint4": -2.45,
    "panda_joint5": 0.0,
    "panda_joint6": 2.10,
    "panda_joint7": 0.7854,
    "panda_finger_joint.*": 0.04,
}

# Low-drag belt surface + high-friction exit belt
_BELT_MAT = sim_utils.RigidBodyMaterialCfg(
    static_friction=0.05,
    dynamic_friction=0.05,
    restitution=0.0,
    friction_combine_mode="min",
)
_HIGH_FRICTION_MAT = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.2,
    dynamic_friction=1.0,
    restitution=0.0,
)


def _static_box(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    color: tuple[float, float, float],
    physics_material: sim_utils.RigidBodyMaterialCfg = _HIGH_FRICTION_MAT,
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=list(center), rot=[0.0, 0.0, 0.0, 1.0]),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.50),
            physics_material=physics_material,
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
    height = top_z - GROUND_Z
    return _static_box(name, (size_x, size_y, height), (x, y, GROUND_Z + height * 0.5), color)


def _make_franka_cfg() -> ArticulationCfg:
    cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=_FRANKA_AMBUSH_JOINT_POS),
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


@configclass
class DynamicConveyorSceneCfg(InteractiveSceneCfg):
    """Franka + continuous moving input conveyor (+X, gliding along +Y) + 90-deg exit conveyor (+Y)."""

    robot: ArticulationCfg = _make_franka_cfg()
    ee_frame: FrameTransformerCfg = _make_ee_frame_cfg()

    pedestal: AssetBaseCfg = (
        AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/RobotPedestal",
            init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, GROUND_Z], rot=[0.0, 0.0, 0.0, 1.0]),
            spawn=UsdFileCfg(usd_path=PEDESTAL_USD, scale=(1.0, 1.0, 1.0)),
        )
        if USE_PEDESTAL_USD
        else _static_column("RobotPedestal", 0.0, 0.0, 0.28, 0.28, -0.001, (0.35, 0.35, 0.38))
    )

    # Long Moving Input Conveyor (+X, top at BELT_TOP_Z = 0.0216 m)
    belt_surface: AssetBaseCfg = _static_box(
        "MovingConveyorSurface",
        (BELT_WIDTH_X, BELT_LENGTH_Y, BELT_THICKNESS),
        (BELT_CENTER_X, -0.05, BELT_TOP_Z - BELT_THICKNESS * 0.5),
        (0.12, 0.14, 0.18),
        physics_material=_BELT_MAT,
    )
    belt_leg_upstream: AssetBaseCfg = _static_column(
        "ConveyorLegUpstream",
        BELT_CENTER_X,
        -0.65,
        BELT_WIDTH_X - 0.08,
        0.06,
        BELT_TOP_Z - BELT_THICKNESS,
        (0.42, 0.44, 0.48),
    )
    belt_leg_downstream: AssetBaseCfg = _static_column(
        "ConveyorLegDownstream",
        BELT_CENTER_X,
        0.55,
        BELT_WIDTH_X - 0.08,
        0.06,
        BELT_TOP_Z - BELT_THICKNESS,
        (0.42, 0.44, 0.48),
    )

    # Visual cyan zone lines marking the optimal dynamic pick window on the moving belt
    pick_window_marker: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/PickWindowMarker",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[BELT_CENTER_X, 0.02, BELT_TOP_Z + 0.0008],
            rot=[0.0, 0.0, 0.0, 1.0],
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.24, 0.56, 0.001),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.50, 0.72), roughness=0.6),
        ),
    )

    # Side Exit Conveyor (+Y, rotated 90 deg left of robot, top at SIDE_BELT_TOP_Z = 0.0216 m)
    exit_belt: AssetBaseCfg = _static_box(
        "ExitConveyorSide",
        (SIDE_BELT_SIZE_XY[0], SIDE_BELT_SIZE_XY[1], SIDE_BELT_THICKNESS),
        (SIDE_BELT_CENTER_XY[0], SIDE_BELT_CENTER_XY[1], SIDE_BELT_TOP_Z - SIDE_BELT_THICKNESS * 0.5),
        (0.22, 0.24, 0.27),
    )
    exit_belt_leg: AssetBaseCfg = _static_column(
        "ExitConveyorLeg",
        SIDE_BELT_CENTER_XY[0],
        SIDE_BELT_CENTER_XY[1],
        0.12,
        0.12,
        SIDE_BELT_TOP_Z - SIDE_BELT_THICKNESS,
        (0.42, 0.44, 0.48),
    )
    target_slot: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TargetSlot",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=[DEFAULT_TARGET_POS[0], DEFAULT_TARGET_POS[1], SIDE_BELT_TOP_Z + 0.001],
            rot=[0.0, 0.0, 0.0, 1.0],
        ),
        spawn=sim_utils.CuboidCfg(
            size=(0.080, 0.080, 0.0015),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.82, 0.38), roughness=0.35),
        ),
    )

    # Moving Cube (~4.68 cm block)
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.49, -0.25, CUBE_REST_Z], rot=[0.0, 0.0, 0.0, 1.0]),
        spawn=UsdFileCfg(
            usd_path=_asset("Props/Blocks/red_block.usd"),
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

    plane: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.0, 0.0, GROUND_Z]),
        spawn=GroundPlaneCfg(usd_path=_asset("Environments/Grid/default_environment.usd")),
    )
    light: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.80, 0.80, 0.80), intensity=2500.0),
    )


@configclass
class ActionsCfg:
    """Relative joint-position arm control + binary gripper."""

    arm_action: mdp.RelativeJointPositionActionCfg = mdp.RelativeJointPositionActionCfg(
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
    """50-dim Actor (with cube velocity for Lead-Pursuit) + 60-dim Privileged Critic."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)          # (9,)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)          # (9,)
        eef_pos = ObsTerm(func=mdp.ee_pos_env)               # (3,)
        eef_quat = ObsTerm(func=mdp.ee_quat_w)               # (4,)
        finger_width = ObsTerm(func=mdp.gripper_width_obs)   # (1,)
        cube_pos = ObsTerm(func=mdp.cube_pos_env)            # (3,)
        cube_quat = ObsTerm(func=mdp.cube_quat_w)            # (4,)
        cube_lin_vel = ObsTerm(func=mdp.cube_lin_vel_w)      # (3,) <-- Key velocity input for moving belt!
        eef_to_cube = ObsTerm(func=mdp.eef_to_cube_vec)      # (3,)
        cube_to_target = ObsTerm(func=mdp.cube_to_target_vec)  # (3,)
        actions = ObsTerm(func=mdp.last_action)              # (8,)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        cube_ang_vel = ObsTerm(func=mdp.cube_ang_vel_w)      # (3,)
        eef_lin_vel = ObsTerm(func=mdp.eef_lin_vel_w)        # (3,)
        is_grasped = ObsTerm(func=mdp.cube_is_grasped_obs)   # (1,)
        target_pos = ObsTerm(func=mdp.target_pos_obs)        # (3,)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Episode reset + GPU-vectorized variable-speed conveyor belt transport (50 Hz)."""

    reset_episode = EventTerm(
        func=mdp.reset_dynamic_conveyor_episode,
        mode="reset",
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "cube_cfg": SceneEntityCfg("cube"),
            "belt_speed_range": BELT_SPEED_RANGE,
            "target_pos": DEFAULT_TARGET_POS,
            "init_reverse_prob": 0.15,
            "return_from_place_prob": 0.35,
            "arm_noise_std": 0.015,
        },
    )

    conveyor_drive = EventTerm(
        func=mdp.step_moving_conveyor_belt,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"cube_cfg": SceneEntityCfg("cube"), "rest_z": CUBE_REST_Z},
    )


@configclass
class RewardsCfg:
    """Lead-Pursuit & Velocity-Matched 5-stage reward + smoothness & miss/drop penalties."""

    staged_dynamic_pnp = RewTerm(
        func=mdp.dynamic_conveyor_pnp_reward,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "ee_frame_cfg": SceneEntityCfg("ee_frame"),
            "cube_cfg": SceneEntityCfg("cube"),
            "target_pos": DEFAULT_TARGET_POS,
            "table_pick_z": CUBE_REST_Z,
            "lift_clear_z": 0.110,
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
    failure_penalty = RewTerm(
        func=mdp.is_terminated_term,
        weight=-5.0,
        params={"term_keys": ["cube_dropping", "cube_missed"]},
    )


@configclass
class TerminationsCfg:
    """Terminate on timeout, cube dropped off belt/table, or cube missed past pick window."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    cube_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube")},
    )
    cube_missed = DoneTerm(
        func=mdp.cube_missed_on_conveyor,
        params={"cube_cfg": SceneEntityCfg("cube"), "miss_y_limit": MISS_Y_LIMIT},
    )


@configclass
class CurriculumCfg:
    """Decay Hover-Reverse ratio purely as Forward moving-belt PnP succeeds."""

    reverse_curriculum = CurrTerm(
        func=mdp.adaptive_reverse_curriculum,
        params={"init_prob": 0.15, "min_warmup_steps": 4800},
    )


@configclass
class DynamicConveyorEnvCfg(ManagerBasedRLEnvCfg):
    """Training configuration for Continuous Moving-Conveyor Pick-and-Place (2048 envs for 8GB VRAM)."""

    scene: DynamicConveyorSceneCfg = DynamicConveyorSceneCfg(num_envs=2048, env_spacing=2.6)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        self.decimation = 2
        self.episode_length_s = 6.0  # 300 steps at 50 Hz
        self.viewer.eye = (1.40, 0.95, 0.85)
        self.viewer.lookat = (0.25, 0.15, 0.05)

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
class DynamicConveyorEnvCfg_PLAY(DynamicConveyorEnvCfg):
    """Play / Zero-Agent visualization config: 100% Forward moving-belt spawns + EEF coordinate frames."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.6
        self.scene.ee_frame.debug_vis = True
        self.events.reset_episode.params["init_reverse_prob"] = 0.0
        self.events.reset_episode.params["return_from_place_prob"] = 0.0
        self.events.reset_episode.params["belt_speed_range"] = (0.14, 0.14)
        self.events.reset_episode.params["arm_noise_std"] = 0.0
        self.curriculum.reverse_curriculum.params["init_prob"] = 0.0
