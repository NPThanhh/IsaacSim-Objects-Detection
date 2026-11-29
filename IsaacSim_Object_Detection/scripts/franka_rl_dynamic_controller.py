"""
Franka Dynamic Moving-Conveyor RL Controller (Problem 2: Keep 100% of the Scene conveyor speed).
How to run: Open Convoyer_project.usd -> Window -> Script Editor -> Load this file -> Run -> Press PLAY (▶).
"""

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
import torch
import torch.nn as nn
import usdrt.Usd
from isaacsim.core.prims import SingleArticulation
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

# ============================================================
# DIRECT CONFIGURATION (DO NOT OVERRIDE CONVEYOR SPEED)
# ============================================================

CHECKPOINT_PATH = (
    "/home/npthanh/My_Project_VsCode/PickAndPlaceRL/logs/rsl_rl/"
    "franka_dynamic_conveyor_pnp/2026-11-27_21-08-33/model_2499.pt"
)

ROBOT_PATH = "/World/Franka_Station/factory_franka"
BEAM_STOPPER_PATH = "/World/Franka_Station/GuideA].ndBeam/BeamTrigger"

# FIFO window for selecting moving cubes on the conveyor (in panda_link0 frame)
PICK_WINDOW_X = (0.32, 0.72)
PICK_WINDOW_Y = (-0.42, 0.24)      # Prioritize the cube farthest into the pickup zone (largest +Y)
TARGET_POS = np.array([0.00, 0.46, 0.0480], dtype=np.float32)

CONTROL_DT = 0.02                  # 50 Hz
ACTION_CLIP = 2.5
ARM_ACTION_SCALE = 0.08
ARM_DELTA_CLIP = 0.16

DOF_NAMES = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
AMBUSH_JOINT_POS = np.array([0.0, -0.35, 0.0, -2.45, 0.0, 2.10, 0.7854, 0.04, 0.04], dtype=np.float32)
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float32)
JOINT_UPPER = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973], dtype=np.float32)


# ============================================================
# 50-DIM PPO ACTOR NETWORK (INCLUDES OBJECT VELOCITY CUBE_LIN_VEL)
# ============================================================

class DynamicRLActorPolicy(nn.Module):
    def __init__(self, ckpt_path: str, device: str = "cuda:0"):
        super().__init__()
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["actor_state_dict"]

        self.register_buffer("obs_mean", sd["obs_normalizer._mean"].clone())
        self.register_buffer("obs_std", sd["obs_normalizer._std"].clone())
        self.mlp = nn.Sequential(
            nn.Linear(50, 256),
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
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    half = 0.125 * np.arctan2(np.sin(4.0 * yaw), np.cos(4.0 * yaw))
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float32)


# ============================================================
# FRANKA ROBOT CONTROLLER (PRESERVING SCENE CONVEYOR SPEED)
# ============================================================

if "_franka_rl_controller" in globals():
    _franka_rl_controller.stop()
if "_franka_dynamic_controller" in globals():
    _franka_dynamic_controller.stop()


class FrankaDynamicConveyorController:
    def __init__(self):
        self.stage = omni.usd.get_context().get_stage()
        self.usdrt_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        self.timeline = omni.timeline.get_timeline_interface()

        self.policy = DynamicRLActorPolicy(CHECKPOINT_PATH, device="cuda:0")
        print(f"[DynamicRL] Loaded 50-dim moving-conveyor policy: {CHECKPOINT_PATH}")

        self.arm_drives, self.finger_drives = [], []
        self._configure_robot_drives_and_friction()

        stopper = self.stage.GetPrimAtPath(BEAM_STOPPER_PATH)
        if stopper.IsValid():
            stopper.GetAttribute("physics:collisionEnabled").Set(False)
            stopper.GetAttribute("visibility").Set("invisible")

        xc = UsdGeom.XformCache()
        link0 = self.stage.GetPrimAtPath(f"{ROBOT_PATH}/panda_link0")
        self.base_mat_inv = xc.GetLocalToWorldTransform(link0).GetInverse()

        self.art = None
        self.dof_idx = None
        self.was_playing = False
        self.running = True
        self.acc_dt = 0.0
        self.step_count = 0

        self.active_cube_path = None
        self.placed_cubes = set()
        self.cube_paths = []
        self.cube_pos_hist: dict[str, np.ndarray] = {}
        self.cube_vel_hist: dict[str, np.ndarray] = {}
        self.last_action = np.zeros(8, dtype=np.float32)
        self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.release_hold_steps = 0
        self.attempt_steps = 0
        self.placed_count = 0

        self.sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self.on_update, name="FrankaDynamicRLUpdate")
        )
        print("[DynamicRL] READY! Preserving 100% of Stage conveyor speed. Press PLAY (▶) to run.")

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

        mat = UsdShade.Material.Define(self.stage, "/World/FrankaWorkspace/DynamicRLGripMat")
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

    def _update_cube_tracking_and_select_fifo(self, dt: float) -> str | None:
        """Measure actual velocities of nearby cubes and pick the FIFO cube inside the pickup window."""
        if not self.cube_paths or self.step_count % 40 == 0:
            self._scan_cubes()

        candidates = []
        inv_dt = 1.0 / max(dt, 1e-3)
        for p in self.cube_paths:
            if p in self.placed_cubes:
                continue
            pos, _ = self._read_cube_pose(p)
            if pos is None:
                continue
            # Update velocity history for cubes near the station so velocity is immediately available upon target lock
            if -0.95 <= pos[1] <= 0.65 and -0.20 <= pos[0] <= 0.85:
                prev_p = self.cube_pos_hist.get(p)
                if prev_p is not None:
                    raw_v = np.clip((pos - prev_p) * inv_dt, -1.5, 1.5)
                    prev_v = self.cube_vel_hist.get(p, raw_v)
                    self.cube_vel_hist[p] = 0.65 * prev_v + 0.35 * raw_v
                self.cube_pos_hist[p] = pos.copy()

            if PICK_WINDOW_X[0] <= pos[0] <= PICK_WINDOW_X[1] and PICK_WINDOW_Y[0] <= pos[1] <= PICK_WINDOW_Y[1]:
                candidates.append((pos[1], p))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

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
            init_full[idx] = AMBUSH_JOINT_POS[i]
        self.art.set_joint_positions(init_full)
        self._send_joint_targets(AMBUSH_JOINT_POS)

        self.placed_cubes.clear()
        self.cube_pos_hist.clear()
        self.cube_vel_hist.clear()
        self.active_cube_path = None
        self.last_action[:] = 0.0
        self.ref_tcp_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.step_count = 0

    def step_control(self, dt: float):
        dof_pos = np.asarray(self.art.get_joint_positions(), dtype=np.float32).reshape(-1)[self.dof_idx]
        dof_vel = np.asarray(self.art.get_joint_velocities(), dtype=np.float32).reshape(-1)[self.dof_idx]

        fifo_cand = self._update_cube_tracking_and_select_fifo(dt)

        if self.active_cube_path is None:
            if fifo_cand is None:
                cmd = AMBUSH_JOINT_POS.copy()
                cmd[:7] = 0.88 * dof_pos[:7] + 0.12 * AMBUSH_JOINT_POS[:7]
                self._send_joint_targets(cmd)
                return
            self.active_cube_path = fifo_cand
            self.attempt_steps = 0
            self.release_hold_steps = 0
            v_now = self.cube_vel_hist.get(fifo_cand, np.zeros(3, dtype=np.float32))
            print(f"[DynamicRL] Intercepting {self.active_cube_path} (measured vel_y={v_now[1]:+.3f} m/s)")

        c_pos, c_quat = self._read_cube_pose(self.active_cube_path)
        finger_width = float(dof_pos[7] + dof_pos[8])

        # If the current cube drifts past reach (+0.38 m) without being lifted -> skip and catch the next one
        missed = (c_pos is None) or (c_pos[2] < -0.10) or (c_pos[0] > 0.28 and c_pos[1] > 0.38 and c_pos[2] < 0.07)
        if missed:
            print(f"[DynamicRL] Skipped passed cube {self.active_cube_path} -> Switching to next FIFO cube.")
            self.placed_cubes.add(self.active_cube_path)
            self.active_cube_path = None
            return

        c_vel = self.cube_vel_hist.get(self.active_cube_path, np.zeros(3, dtype=np.float32))
        tcp_pos, tcp_quat = franka_tcp_pose(dof_pos[:7], self.ref_tcp_quat)
        self.ref_tcp_quat = tcp_quat

        obs = np.concatenate([
            dof_pos - AMBUSH_JOINT_POS,               # (9,) joint_pos_rel
            dof_vel,                                  # (9,) joint_vel_rel
            tcp_pos,                                  # (3,) eef_pos
            tcp_quat,                                 # (4,) eef_quat
            np.array([finger_width], np.float32),     # (1,) finger_width
            c_pos,                                    # (3,) cube_pos
            c_quat,                                   # (4,) cube_quat
            c_vel,                                    # (3,) cube_lin_vel (measured directly from real motion)
            c_pos - tcp_pos,                          # (3,) eef_to_cube
            TARGET_POS - c_pos,                       # (3,) cube_to_target
            self.last_action,                         # (8,) last_action
        ]).astype(np.float32)

        act = self.policy.act_inference(obs)
        self.last_action = act
        self.attempt_steps += 1

        dq = np.clip(act[:7] * ARM_ACTION_SCALE, -ARM_DELTA_CLIP, ARM_DELTA_CLIP)
        cmd = np.empty(9, dtype=np.float32)
        cmd[:7] = np.clip(dof_pos[:7] + dq, JOINT_LOWER, JOINT_UPPER)
        cmd[7:] = 0.04 if act[7] >= 0.0 else 0.0
        self._send_joint_targets(cmd)

        at_exit_belt = (c_pos[1] > 0.34) and (abs(c_pos[0]) < 0.18) and (c_pos[2] < 0.10)
        if at_exit_belt and act[7] >= 0.0 and finger_width > 0.064:
            self.release_hold_steps += 1
        else:
            self.release_hold_steps = 0

        if self.release_hold_steps >= 8 or self.attempt_steps >= 350:
            if self.release_hold_steps >= 8:
                self.placed_count += 1
                print(f"[DynamicRL] Placed #{self.placed_count}: {self.active_cube_path} -> Hunting next cube!")
            self.placed_cubes.add(self.active_cube_path)
            self.active_cube_path = None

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
        step_dt = min(self.acc_dt, 0.05)
        self.acc_dt = 0.0
        self.step_count += 1
        self.step_control(step_dt)

    def stop(self):
        self.running = False
        self.sub = None
        print("[DynamicRL] Stopped.")


_franka_dynamic_controller = FrankaDynamicConveyorController()
