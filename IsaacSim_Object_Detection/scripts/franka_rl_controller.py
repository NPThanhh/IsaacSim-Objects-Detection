"""
Franka RL PPO Conveyor Pick-and-Place Controller cho Isaac Sim 6.0 GUI (Convoyer_project.usd).
How to run: Open Convoyer_project.usd -> Window -> Script Editor -> Load this file -> Run -> Press PLAY (▶).
"""

import numpy as np
import omni.graph.core as og
import omni.kit.app
import omni.timeline
import omni.usd
import torch
import torch.nn as nn
import usdrt.Gf
import usdrt.Usd
from isaacsim.core.prims import SingleArticulation
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

# ============================================================
# DIRECT CONFIGURATION
# ============================================================

CHECKPOINT_PATH = (
    "/home/npthanh/My_Project_VsCode/PickAndPlaceRL/logs/rsl_rl/"
    "franka_pnp_rotate_release/2026-11-27_19-07-23/model_1999.pt"
)

ROBOT_PATH = "/World/Franka_Station/factory_franka"
LASER_BEAM_PATH = "/World/Franka_Station/GuideAndBeam/LaserBeamVisual"
BEAM_STOPPER_PATH = "/World/Franka_Station/GuideAndBeam/BeamTrigger"
INPUT_CONVEYORS = ["/World/ConveyorTrack_12", "/World/ConveyorTrack_13"]
OUTPUT_CONVEYORS = ["/World/ConveyorTrack_17"]

CONVEYOR_SPEED = 0.45
OUTPUT_CONVEYOR_SPEED = 0.35
SENSOR_X_RANGE = (0.34, 0.70)
BEAM_CLEAR_Z = 0.090               # Cube lifted > 9 cm -> input conveyor resumes for the next cube

# Target coordinates & conveyor surface height offset (USD conveyor is ~2.4 cm higher than training plane)
PICK_BELT_Z_OFFSET = 0.024
TRAIN_TARGET_POS = np.array([0.00, 0.46, 0.1013], dtype=np.float32)

CONTROL_DT = 0.02                  # 50 Hz matching RL training control frequency
ACTION_CLIP = 2.5
ARM_ACTION_SCALE = 0.08
ARM_DELTA_CLIP = 0.16

DOF_NAMES = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
READY_JOINT_POS = np.array([0.0, -0.35, 0.0, -2.45, 0.0, 2.10, 0.7854, 0.04, 0.04], dtype=np.float32)
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float32)
JOINT_UPPER = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973], dtype=np.float32)


# ============================================================
# PURE PYTORCH PPO ACTOR NETWORK (47 -> 256 -> 256 -> 128 -> 8)
# ============================================================

class RLActorPolicy(nn.Module):
    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["actor_state_dict"]

        self.register_buffer("obs_mean", sd["obs_normalizer._mean"].clone())
        self.register_buffer("obs_std", sd["obs_normalizer._std"].clone())
        self.mlp = nn.Sequential(
            nn.Linear(47, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 8),
        )
        mlp_sd = {k.replace("mlp.", ""): v for k, v in sd.items() if k.startswith("mlp.")}
        self.mlp.load_state_dict(mlp_sd)
        self.to(device).eval()

    @torch.no_grad()
    def act_inference(self, obs_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(obs_np).to(self.obs_mean.device).unsqueeze(0)
        x_norm = (x - self.obs_mean) / (self.obs_std + 1e-2)
        act = torch.clamp(self.mlp(x_norm)[0], -ACTION_CLIP, ACTION_CLIP)
        return act.cpu().numpy()


# ============================================================
# FRANKA FORWARD KINEMATICS (IN PANDA_LINK0 FRAME)
# ============================================================

def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rot_z(t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw, qx, qy, qz = (R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw, qx, qy, qz = (R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw, qx, qy, qz = (R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S
    q = np.array([qx, qy, qz, qw], dtype=np.float32)
    return q / np.linalg.norm(q)


def franka_tcp_pose(q7: np.ndarray, ref_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dh = (
        (0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2.0), (0.0, 0.316, np.pi / 2.0),
        (0.0825, 0.0, np.pi / 2.0), (-0.0825, 0.384, -np.pi / 2.0),
        (0.0, 0.0, np.pi / 2.0), (0.088, 0.0, np.pi / 2.0),
    )
    R = np.eye(3, dtype=np.float32)
    p = np.zeros(3, dtype=np.float32)
    for j in range(7):
        a, d, alpha = dh[j]
        p = p + R @ np.array([a, -d * np.sin(alpha), d * np.cos(alpha)], dtype=np.float32)
        R = R @ _rot_x(alpha) @ _rot_z(float(q7[j]))

    p_hand = p + R @ np.array([0.0, 0.0, 0.107], dtype=np.float32)
    R_hand = R @ _rot_z(-np.pi / 4.0)
    tcp_pos = p_hand + R_hand @ np.array([0.0, 0.0, 0.1034], dtype=np.float32)
    tcp_quat = _rotmat_to_quat_xyzw(R_hand)
    if np.dot(tcp_quat, ref_quat) < 0.0:
        tcp_quat = -tcp_quat
    return tcp_pos, tcp_quat


def canonical_cube_quat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Wrap cube yaw angle into the symmetric [-45 deg, +45 deg] range matching training distribution."""
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    half = 0.125 * np.arctan2(np.sin(4.0 * yaw), np.cos(4.0 * yaw))
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float32)


# ============================================================
# CONTINUOUS CONVEYOR LINE CONTROLLER
# ============================================================

if "_franka_rl_controller" in globals():
    _franka_rl_controller.stop()


class FrankaRLConveyorController:
    def __init__(self):
        self.stage = omni.usd.get_context().get_stage()
        self.usdrt_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        self.timeline = omni.timeline.get_timeline_interface()

        self.policy = RLActorPolicy(CHECKPOINT_PATH, device="cuda:0")
        print(f"[RLController] Loaded RL policy: {CHECKPOINT_PATH}")

        # Configure PD stiffness/damping gains matching FRANKA_PANDA_HIGH_PD_CFG from training
        self.arm_drives, self.finger_drives = [], []
        self._configure_robot_drives_and_friction()

        # Disable temporary physical barrier at the laser line (virtual sensor stops the conveyor)
        stopper = self.stage.GetPrimAtPath(BEAM_STOPPER_PATH)
        if stopper.IsValid():
            stopper.GetAttribute("physics:collisionEnabled").Set(False)
            stopper.GetAttribute("visibility").Set("invisible")

        xc = UsdGeom.XformCache()
        link0 = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/panda_link0")
        self.base_mat_inv = xc.GetLocalToWorldTransform(link0).GetInverse()

        beam_prim = self.stage.GetPrimAtPath(LASER_BEAM_PATH)
        beam_y = float((xc.GetLocalToWorldTransform(beam_prim) * self.base_mat_inv).ExtractTranslation()[1])
        self.sensor_y_window = (beam_y - 0.04, beam_y + 0.08)

        self.art = None
        self.dof_idx = None
        self.was_playing = False
        self.running = True
        self.acc_dt = 0.0
        self.step_count = 0

        self.state = "WAIT_CUBE"           # WAIT_CUBE -> PICK_AND_PLACE -> RETRACT_AND_HOME
        self.target_cube_path = None
        self.placed_cubes = set()
        self.cube_paths = []
        self.last_action = np.zeros(8, dtype=np.float32)
        self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.last_input_speed = None

        self.settle_steps = 0
        self.attempt_steps = 0
        self.release_hold_steps = 0
        self.return_steps = 0
        self.return_start_q = READY_JOINT_POS[:7].copy()
        self.placed_count = 0

        self.sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self.on_update, name="FrankaRLControllerUpdate")
        )
        print("[RLController] READY! Press PLAY (▶) to run the conveyor line.")

    def _configure_robot_drives_and_friction(self):
        for j in range(1, 8):
            jp = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/panda_link{j-1}/panda_joint{j}")
            drv = UsdPhysics.DriveAPI.Get(jp, "angular")
            drv.GetStiffnessAttr().Set(400.0)
            drv.GetDampingAttr().Set(80.0)
            self.arm_drives.append(drv)

        for f in (1, 2):
            fp = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/panda_hand/panda_finger_joint{f}")
            drv = UsdPhysics.DriveAPI.Get(fp, "linear")
            drv.GetStiffnessAttr().Set(2000.0)
            drv.GetDampingAttr().Set(100.0)
            self.finger_drives.append(drv)

        mat = UsdShade.Material.Define(self.stage, "/World/FrankaWorkspace/RLFingerGripMat")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(1.8)
        pm.CreateDynamicFrictionAttr(1.5)
        pm.CreateRestitutionAttr(0.0)
        pxm = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        pxm.CreateFrictionCombineModeAttr("max")
        for fn in ("panda_leftfinger", "panda_rightfinger"):
            fprim = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/{fn}")
            UsdShade.MaterialBindingAPI.Apply(fprim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    def _scan_cubes(self):
        skip = ("conveyor", "table", "ground", "pedestal", "targetslot", "guide", "beam", "rail", "rollers", "sorter")
        prune = ("Looks", "Physics_materials", "ConveyorBeltGraph", "OmniverseKit", "Render")
        found = []
        it = iter(Usd.PrimRange(self.stage.GetPseudoRoot()))
        for prim in it:
            pstr = str(prim.GetPath())
            pname = prim.GetName()
            if pstr == ROBOT_PATH or pname in prune or pname.startswith("SM_ConveyorBelt"):
                it.PruneChildren()
                continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and not any(t in pstr.lower() for t in skip):
                found.append(pstr)
        self.cube_paths = found

    def _set_tracks_speed(self, tracks: list[str], speed: float):
        spd = float(speed)
        running = abs(spd) > 1e-4
        for track in tracks:
            gpath = f"{track}/ConveyorBeltGraph"
            bpath = f"{track}/Belt"

            graph = og.get_graph_by_path(gpath)
            if graph is not None:
                var = graph.find_variable("Velocity")
                if var:
                    var.set(graph.get_default_graph_context(), spd)

            gprim = self.stage.GetPrimAtPath(gpath)
            if gprim.IsValid():
                gprim.GetAttribute("graph:variable:Velocity").Set(spd)

            bprim = self.stage.GetPrimAtPath(bpath)
            if bprim.IsValid():
                bprim.GetAttribute("physxSurfaceVelocity:surfaceVelocity").Set(Gf.Vec3f(spd, 0.0, 0.0))
                bprim.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled").Set(running)

            rbp = self.usdrt_stage.GetPrimAtPath(bpath)
            if rbp.IsValid() and rbp.GetAttribute("physxSurfaceVelocity:surfaceVelocity").IsValid():
                rbp.GetAttribute("physxSurfaceVelocity:surfaceVelocity").Set(usdrt.Gf.Vec3f(spd, 0.0, 0.0))
                rbp.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled").Set(running)

    def _read_cube_pose(self, path: str) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
        m = None
        rp = self.usdrt_stage.GetPrimAtPath(path)
        if rp.IsValid():
            pa = rp.GetAttribute("_worldPosition")
            oa = rp.GetAttribute("_worldOrientation")
            if pa.IsValid() and pa.HasValue() and oa.IsValid() and oa.HasValue():
                p = pa.Get()
                q = oa.Get()
                m = Gf.Matrix4d(1.0)
                m.SetRotateOnly(Gf.Quatd(float(q.GetReal()), Gf.Vec3d(*[float(v) for v in q.GetImaginary()])))
                m.SetTranslateOnly(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        if m is None:
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                return None, None
            m = UsdGeom.XformCache().GetLocalToWorldTransform(prim)

        rel = m * self.base_mat_inv
        t = rel.ExtractTranslation()
        rq = rel.ExtractRotationQuat()
        im = rq.GetImaginary()
        pos = np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float32)
        quat = canonical_cube_quat(float(im[0]), float(im[1]), float(im[2]), float(rq.GetReal()))
        return pos, quat

    def _update_laser_gate(self) -> str | None:
        if not self.cube_paths or self.step_count % 50 == 0:
            self._scan_cubes()

        y0, y1 = self.sensor_y_window
        blocked = False
        candidates = []
        for p in self.cube_paths:
            pos, _ = self._read_cube_pose(p)
            if pos is None:
                continue
            if SENSOR_X_RANGE[0] <= pos[0] <= SENSOR_X_RANGE[1] and y0 <= pos[1] <= y1 and -0.02 <= pos[2] < BEAM_CLEAR_Z:
                blocked = True
                if p not in self.placed_cubes:
                    candidates.append((abs(pos[1]), p))

        desired_speed = 0.0 if blocked else CONVEYOR_SPEED
        if self.last_input_speed != desired_speed:
            self.last_input_speed = desired_speed
            self._set_tracks_speed(INPUT_CONVEYORS, desired_speed)

        candidates.sort(key=lambda x: x[0])
        return candidates[0][1] if candidates else None

    def _send_joint_targets(self, dof9: np.ndarray):
        for j in range(7):
            self.arm_drives[j].GetTargetPositionAttr().Set(float(np.degrees(dof9[j])))
        for f in range(2):
            self.finger_drives[f].GetTargetPositionAttr().Set(float(dof9[7 + f]))

    def _reset_session(self):
        self._scan_cubes()
        self.art = SingleArticulation(prim_path=ROBOT_PATH)
        self.art.initialize()
        self.dof_idx = [list(self.art.dof_names).index(n) for n in DOF_NAMES]

        init_full = np.asarray(self.art.get_joint_positions(), dtype=np.float32).reshape(-1)
        for i, idx in enumerate(self.dof_idx):
            init_full[idx] = READY_JOINT_POS[i]
        self.art.set_joint_positions(init_full)
        self._send_joint_targets(READY_JOINT_POS)

        self._set_tracks_speed(OUTPUT_CONVEYORS, OUTPUT_CONVEYOR_SPEED)
        self.last_input_speed = None
        self.placed_cubes.clear()
        self.target_cube_path = None
        self.state = "WAIT_CUBE"
        self.last_action[:] = 0.0
        self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.step_count = 0

    def step_control(self):
        dof_pos = np.asarray(self.art.get_joint_positions(), dtype=np.float32).reshape(-1)[self.dof_idx]
        dof_vel = np.asarray(self.art.get_joint_velocities(), dtype=np.float32).reshape(-1)[self.dof_idx]
        beam_cube = self._update_laser_gate()

        # 1. WAIT FOR CUBE TO HIT THE FRONT (+X) LASER BEAM
        if self.state == "WAIT_CUBE":
            self._send_joint_targets(READY_JOINT_POS)
            if beam_cube is not None:
                if self.target_cube_path != beam_cube:
                    self.target_cube_path = beam_cube
                    self.settle_steps = 8
                elif self.settle_steps > 0:
                    self.settle_steps -= 1
                else:
                    self.last_action[:] = 0.0
                    self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    self.attempt_steps = 0
                    self.release_hold_steps = 0
                    self.state = "PICK_AND_PLACE"
                    cpos, _ = self._read_cube_pose(self.target_cube_path)
                    print(f"[RLController] Picking {self.target_cube_path} at ({cpos[0]:.3f}, {cpos[1]:.3f}, {cpos[2]:.3f})")
            return

        # 2. RETRACT SAFELY UPWARD & RETURN TO READY POSE FOR NEXT CUBE
        if self.state == "RETRACT_AND_HOME":
            self.return_steps += 1
            cmd = READY_JOINT_POS.copy()
            if self.return_steps <= 15:
                # First 0.3s: keep yaw angle, lift shoulder joint J2 slightly
                cmd[:7] = self.return_start_q
                cmd[1] = max(JOINT_LOWER[1], self.return_start_q[1] - 0.18)
            else:
                alpha = min(1.0, (self.return_steps - 15) / 35.0)
                lifted_q = self.return_start_q.copy()
                lifted_q[1] = max(JOINT_LOWER[1], self.return_start_q[1] - 0.18)
                cmd[:7] = (1.0 - alpha) * lifted_q + alpha * READY_JOINT_POS[:7]
            cmd[7:] = 0.04
            self._send_joint_targets(cmd)

            err = float(np.max(np.abs(dof_pos[:7] - READY_JOINT_POS[:7])))
            if self.return_steps > 50 and (err < 0.04 or self.return_steps >= 85):
                self.target_cube_path = None
                self.state = "WAIT_CUBE"
                print("[RLController] Returned HOME -> Ready for next cube!")
            return

        # 3. RUN PPO RL POLICY: PICK (+X) -> ROTATE 90 DEG -> PLACE & RELEASE ON EXIT CONVEYOR (+Y)
        c_pos_raw, c_quat = self._read_cube_pose(self.target_cube_path)
        if c_pos_raw is None or c_pos_raw[2] < -0.10:
            self.placed_cubes.add(self.target_cube_path)
            self.return_start_q = dof_pos[:7].copy()
            self.return_steps = 0
            self.state = "RETRACT_AND_HOME"
            return

        tcp_raw, tcp_quat = franka_tcp_pose(dof_pos[:7], self.ref_tcp_quat)
        self.ref_tcp_quat = tcp_quat

        # Reference USD conveyor height to the RL training ground plane height
        tcp_obs = tcp_raw.copy()
        c_pos_obs = c_pos_raw.copy()
        tcp_obs[2] -= PICK_BELT_Z_OFFSET
        c_pos_obs[2] -= PICK_BELT_Z_OFFSET

        finger_width = float(dof_pos[7] + dof_pos[8])
        obs = np.concatenate([
            dof_pos - READY_JOINT_POS,                # (9,) joint_pos_rel
            dof_vel,                                  # (9,) joint_vel_rel
            tcp_obs,                                  # (3,) eef_pos
            tcp_quat,                                 # (4,) eef_quat
            np.array([finger_width], np.float32),     # (1,) finger_width
            c_pos_obs,                                # (3,) cube_pos
            c_quat,                                   # (4,) cube_quat
            c_pos_obs - tcp_obs,                      # (3,) eef_to_cube
            TRAIN_TARGET_POS - c_pos_obs,             # (3,) cube_to_target
            self.last_action,                         # (8,) last_action
        ]).astype(np.float32)

        act = self.policy.act_inference(obs)
        self.last_action = act
        self.attempt_steps += 1

        # Apply RelativeJointPositionAction + BinaryJointPositionAction matching RL env
        dq = np.clip(act[:7] * ARM_ACTION_SCALE, -ARM_DELTA_CLIP, ARM_DELTA_CLIP)
        cmd = np.empty(9, dtype=np.float32)
        cmd[:7] = np.clip(dof_pos[:7] + dq, JOINT_LOWER, JOINT_UPPER)
        cmd[7:] = 0.04 if act[7] >= 0.0 else 0.0
        self._send_joint_targets(cmd)

        # Detect when the RL policy has placed the cube on the +Y conveyor and opened the gripper
        at_exit_belt = (c_pos_raw[1] > 0.35) and (abs(c_pos_raw[0]) < 0.16) and (c_pos_raw[2] < 0.14)
        if at_exit_belt and act[7] >= 0.0 and finger_width > 0.062:
            self.release_hold_steps += 1
        else:
            self.release_hold_steps = 0

        if self.release_hold_steps >= 10 or self.attempt_steps >= 350:
            if self.release_hold_steps >= 10:
                self.placed_count += 1
                self.placed_cubes.add(self.target_cube_path)
                print(f"[RLController] Placed #{self.placed_count}: {self.target_cube_path} -> Returning HOME.")
            else:
                print(f"[RLController] Timeout on {self.target_cube_path} -> Returning HOME to retry.")
            self.return_start_q = dof_pos[:7].copy()
            self.return_steps = 0
            self.state = "RETRACT_AND_HOME"

    def on_update(self, event):
        if not self.running:
            return
        if not self.timeline.is_playing():
            self.was_playing = False
            return
        if not self.was_playing:
            self._reset_session()
            self.was_playing = True
            return

        self.acc_dt += float(event.payload.get("dt", 1.0 / 60.0))
        if self.acc_dt < CONTROL_DT:
            return
        self.acc_dt = 0.0
        self.step_count += 1
        self.step_control()

    def stop(self):
        self.running = False
        self.sub = None
        print("[RLController] Stopped.")


_franka_rl_controller = FrankaRLConveyorController()
