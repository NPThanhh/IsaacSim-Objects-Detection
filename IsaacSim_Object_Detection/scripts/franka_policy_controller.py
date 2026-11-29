"""
Franka BC-RNN Conveyor Pick-and-Place Controller cho Isaac Sim 6.0.1 GUI.
How to run: Window -> Script Editor -> File -> Load -> Run -> Press PLAY (▶).
"""

import glob
import json
import os
import sys

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

try:
    from pxr import PhysxSchema
except Exception:
    PhysxSchema = None

try:
    import omni.graph.core as og
    HAS_OG = True
except Exception:
    HAS_OG = False

try:
    import omni.physics.tensors
    HAS_TENSORS = True
except Exception:
    HAS_TENSORS = False

try:
    import usdrt.Gf
    import usdrt.Usd
    HAS_USDRT = True
except Exception:
    HAS_USDRT = False

CONDA_SITE = "/home/npthanh/miniconda3/envs/env_isaaclab/lib/python3.12/site-packages"
if os.path.isdir(CONDA_SITE) and CONDA_SITE not in sys.path:
    sys.path.append(CONDA_SITE)

import torch
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils


# ============================================================
# CLEAN & CONCISE CONFIGURATION
# ============================================================

def _find_checkpoint() -> str:
    for pat in (
        "/home/npthanh/My_Project_VsCode/Robot_Mimic/logs/robomimic/Isaac-Arrange-Cube-Franka-IK-Rel-v0/bc_rnn_1cube_1080_v2/*/models/model_best.pth",
        "/home/npthanh/My_Project_VsCode/Robot_Mimic/logs/robomimic/Isaac-Arrange-Cube-Franka-IK-Rel-v0/*/*/models/model_best.pth",
    ):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return "/home/npthanh/My_Project_VsCode/Robot_Mimic/logs/robomimic/Isaac-Arrange-Cube-Franka-IK-Rel-v0/bc_rnn_1cube_1080_v2/20261123000103/models/model_best.pth"


CHECKPOINT_PATH = _find_checkpoint()
WORKSPACE_ROOT = "/World/FrankaWorkspace"
INPUT_CONVEYOR_TRACKS = ["/World/ConveyorTrack_13", "/World/ConveyorTrack_12"]

CONVEYOR_RUN_SPEED = 0.50          # Conveyor speed when laser beam is clear
SENSOR_TRIGGER_X = (0.33, 0.72)    # X range in front of robot (m)
SENSOR_TRIGGER_Y = (-0.04, 0.10)   # Y range of laser line (auto-aligned to LaserBeamVisual)
BEAM_CLEAR_HEIGHT_Z = 0.075        # Lift cube > 7.5 cm -> conveyor resumes immediately

GRASP_WRIST_YAW_OFFSET = -np.pi / 2.0  # Rotate gripper -90 deg to open across conveyor (+/-X)
SIDE_TABLE_TOP_Z = 0.048               # Target table surface height relative to panda_link0 (m)
TARGET_XY = np.array([0.00, 0.46], dtype=np.float32)

CONTROL_DT = 0.05                  # 20 Hz
IK_SCALE = 0.5
IK_DAMPING = 0.05

DEFAULT_JOINT_POS = np.array(
    [0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952, 0.0400, 0.0400], dtype=np.float32
)
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float32)
JOINT_UPPER = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973], dtype=np.float32)


# ============================================================
# FRANKA KINEMATICS (FK + JACOBIAN + QUATERNION XYZW)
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
    return q / max(np.linalg.norm(q), 1e-8)


def franka_fk_and_jacobian(q7: np.ndarray):
    dh = [
        (0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2.0), (0.0, 0.316, np.pi / 2.0),
        (0.0825, 0.0, np.pi / 2.0), (-0.0825, 0.384, -np.pi / 2.0),
        (0.0, 0.0, np.pi / 2.0), (0.088, 0.0, np.pi / 2.0),
    ]
    R = np.eye(3, dtype=np.float32)
    p = np.zeros(3, dtype=np.float32)
    j_pos, j_ax = [], []
    for j in range(7):
        a, d, alpha = dh[j]
        p = p + R @ np.array([a, -d * np.sin(alpha), d * np.cos(alpha)], dtype=np.float32)
        R = R @ _rot_x(alpha)
        j_pos.append(p.copy())
        j_ax.append(R[:, 2].copy())
        R = R @ _rot_z(float(q7[j]))

    p_hand = p + R @ np.array([0.0, 0.0, 0.107], dtype=np.float32)
    R_hand = R @ _rot_z(-np.pi / 4.0)
    quat = _rotmat_to_quat_xyzw(R_hand)
    if quat[0] < 0.0:
        quat = -quat

    eef_pos = p_hand + R_hand @ np.array([0.0, 0.0, 0.1034], dtype=np.float32)
    ik_pos = p_hand + R_hand @ np.array([0.0, 0.0, 0.107], dtype=np.float32)
    jac = np.zeros((6, 7), dtype=np.float32)
    for j in range(7):
        jac[:3, j] = np.cross(j_ax[j], ik_pos - j_pos[j])
        jac[3:, j] = j_ax[j]
    return eef_pos, quat, jac


def canonical_cube_quat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    half = 0.125 * np.arctan2(np.sin(4.0 * yaw), np.cos(4.0 * yaw))
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float32)


def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float32)


def delta_rot_error(q_curr: np.ndarray, drot: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(drot))
    dq = (
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if ang < 1e-8
        else np.array([*(drot * (np.sin(0.5 * ang) / ang)), np.cos(0.5 * ang)], dtype=np.float32)
    )
    q_des = quat_mul_xyzw(dq, q_curr)
    q_err = quat_mul_xyzw(q_des, np.array([-q_curr[0], -q_curr[1], -q_curr[2], q_curr[3]], dtype=np.float32))
    if q_err[3] < 0.0:
        q_err = -q_err
    sh = float(np.linalg.norm(q_err[:3]))
    return np.zeros(3, dtype=np.float32) if sh < 1e-8 else (2.0 * np.arctan2(sh, q_err[3]) / sh) * q_err[:3]


def home_dof_physical() -> np.ndarray:
    h = DEFAULT_JOINT_POS.copy()
    h[6] = np.clip(h[6] + GRASP_WRIST_YAW_OFFSET, JOINT_LOWER[6], JOINT_UPPER[6])
    return h


# ============================================================
# MAIN CONTROLLER (4 CLEAR STATES)
# ============================================================

if "_franka_controller" in globals():
    try:
        _franka_controller.stop()
    except Exception:
        pass


class FrankaPolicyController:
    def __init__(self):
        # 1. Initialize ALL state variables up front (never missing an attribute)
        self.running = True
        self.was_playing = False
        self.acc_dt = 0.0
        self.step_count = 0
        self.state = "WAIT_CUBE"   # WAIT_CUBE -> PICK_AND_PLACE -> RETRACT_UP -> RETURN_HOME
        self.target_cube_path = None
        self.placed_cubes = set()
        self.cached_cube_paths = []
        self.sensor_y_window = SENSOR_TRIGGER_Y
        self._last_belt_speed = None

        self.settle_steps = 0
        self.attempt_steps = 0
        self.empty_close_steps = 0
        self.missed_lift_steps = 0
        self.place_ok_steps = 0
        self.prev_cube_z = None
        self.retract_steps = 0
        self.retract_q = DEFAULT_JOINT_POS[:7].copy()
        self.home_start_dof = home_dof_physical()
        self.home_steps = 0
        self.placed_count = 0
        self.retry_count = 0

        self.current_dof_pos = home_dof_physical()
        self.current_dof_vel = np.zeros(9, dtype=np.float32)
        self.sim_view = None
        self.art_view = None
        self.single_art = None
        self.dof_order = None

        # 2. Connect to Stage & Robot
        self.stage = omni.usd.get_context().get_stage()
        self.timeline = omni.timeline.get_timeline_interface()
        self.usdrt_stage = None
        if HAS_USDRT:
            try:
                self.usdrt_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
            except Exception:
                self.usdrt_stage = None

        self.robot_path = self._find_robot()
        self.link0_prim = self.stage.GetPrimAtPath(f"{self.robot_path}/panda_link0")
        print(f"[FrankaController] Robot: {self.robot_path}")

        self.joint_prims, self.arm_drives, self.finger_drives = [], [], []
        self._setup_drives_and_friction()
        self._setup_visual_slot()
        self._refresh_scene_info()

        # 3. Load BC-RNN Policy
        self.device = TorchUtils.get_torch_device(try_to_use_cuda=True)
        print(f"[FrankaController] Loading policy: {CHECKPOINT_PATH}")
        self.policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=CHECKPOINT_PATH, device=self.device, verbose=False)
        self.act_min, self.act_max = None, None
        norm_file = os.path.join(os.path.dirname(CHECKPOINT_PATH), "action_norm_params.json")
        if os.path.exists(norm_file):
            with open(norm_file, "r") as f:
                nd = json.load(f)
            self.act_min = np.array(nd.get("min", nd.get("act_min")), dtype=np.float32)
            self.act_max = np.array(nd.get("max", nd.get("act_max")), dtype=np.float32)

        self._send_joint_targets(self.current_dof_pos)
        self.sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self.on_update, name="FrankaPolicyControllerUpdate")
        )
        print("[FrankaController] READY! Press PLAY (▶) to run.")

    # ---------------- SETUP HELPERS ----------------

    def _find_robot(self) -> str:
        default_p = "/World/Franka_Station/factory_franka"
        if self.stage.GetPrimAtPath(f"{default_p}/panda_link0").IsValid():
            return default_p
        it = iter(Usd.PrimRange(self.stage.GetPseudoRoot()))
        for prim in it:
            if prim.GetName() in ("Looks", "ConveyorBeltGraph"):
                it.PruneChildren()
                continue
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                p = str(prim.GetPath())
                if self.stage.GetPrimAtPath(f"{p}/panda_link0").IsValid():
                    return p
        raise RuntimeError("Franka robot not found on Stage!")

    def _find_child(self, name: str):
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(self.robot_path)):
            if p.GetName() == name:
                return p
        return Usd.Prim()

    def _setup_drives_and_friction(self):
        for j in range(1, 8):
            jp = self.stage.GetPrimAtPath(f"{self.robot_path}/panda_link{j-1}/panda_joint{j}")
            if not jp.IsValid():
                jp = self._find_child(f"panda_joint{j}")
            self.joint_prims.append(jp)
            drv = UsdPhysics.DriveAPI.Get(jp, "angular") if jp.IsValid() else None
            if drv:
                drv.GetStiffnessAttr().Set(400.0)
                drv.GetDampingAttr().Set(80.0)
            self.arm_drives.append(drv)

        for f in (1, 2):
            fp = self.stage.GetPrimAtPath(f"{self.robot_path}/panda_hand/panda_finger_joint{f}")
            if not fp.IsValid():
                fp = self._find_child(f"panda_finger_joint{f}")
            self.joint_prims.append(fp)
            drv = UsdPhysics.DriveAPI.Get(fp, "linear") if fp.IsValid() else None
            if drv:
                drv.GetStiffnessAttr().Set(900.0)
                drv.GetDampingAttr().Set(100.0)
                if drv.GetMaxForceAttr().IsValid():
                    drv.GetMaxForceAttr().Set(45.0)
            self.finger_drives.append(drv)

        try:
            if not self.stage.GetPrimAtPath(WORKSPACE_ROOT).IsValid():
                UsdGeom.Xform.Define(self.stage, WORKSPACE_ROOT)
            mat = UsdShade.Material.Define(self.stage, f"{WORKSPACE_ROOT}/FingerGripMaterial")
            pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pm.CreateStaticFrictionAttr(2.0)
            pm.CreateDynamicFrictionAttr(2.0)
            pm.CreateRestitutionAttr(0.0)
            if PhysxSchema is not None:
                pxm = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
                pxm.CreateFrictionCombineModeAttr("max")
                pxm.CreateRestitutionCombineModeAttr("min")
            for fn in ("panda_leftfinger", "panda_rightfinger"):
                fprim = self._find_child(fn)
                if fprim.IsValid():
                    UsdShade.MaterialBindingAPI.Apply(fprim).Bind(
                        mat, UsdShade.Tokens.weakerThanDescendants, "physics"
                    )
        except Exception:
            pass

    def _setup_visual_slot(self):
        xc = UsdGeom.XformCache()
        base_mat = xc.GetLocalToWorldTransform(self.link0_prim)
        ws = self.stage.GetPrimAtPath(WORKSPACE_ROOT)
        if not ws.IsValid():
            UsdGeom.Xform.Define(self.stage, WORKSPACE_ROOT).MakeMatrixXform().Set(base_mat)
        else:
            xf = UsdGeom.Xformable(ws)
            xf.ClearXformOpOrder()
            xf.MakeMatrixXform().Set(base_mat)

        slot_path = f"{WORKSPACE_ROOT}/TargetSlot_1"
        if self.stage.GetPrimAtPath(slot_path).IsValid():
            self.stage.RemovePrim(slot_path)
        g = UsdGeom.Cube.Define(self.stage, slot_path)
        g.GetSizeAttr().Set(1.0)
        g.GetDisplayColorAttr().Set([Gf.Vec3f(0.25, 0.75, 0.45)])
        xf = UsdGeom.Xformable(g.GetPrim())
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Vec3d(float(TARGET_XY[0]), float(TARGET_XY[1]), SIDE_TABLE_TOP_Z + 0.001)
        )
        xf.AddScaleOp().Set(Gf.Vec3f(0.068, 0.068, 0.0015))

    def _refresh_scene_info(self):
        xc = UsdGeom.XformCache()
        self.base_mat = xc.GetLocalToWorldTransform(self.link0_prim)
        self.base_mat_inv = self.base_mat.GetInverse()

        # Disable temporary BeamTrigger barrier collision (if present) so the gripper does not snag
        stopper = self.stage.GetPrimAtPath("/World/Franka_Station/GuideAndBeam/BeamTrigger")
        if stopper.IsValid():
            ca = stopper.GetAttribute("physics:collisionEnabled")
            if ca and ca.IsValid() and ca.Get() is not False:
                ca.Set(False)
            va = stopper.GetAttribute("visibility")
            if va and va.IsValid():
                va.Set("invisible")

        # Align stop line to LaserBeamVisual
        self.sensor_y_window = SENSOR_TRIGGER_Y
        beam_prim = self.stage.GetPrimAtPath("/World/Franka_Station/GuideAndBeam/LaserBeamVisual")
        if beam_prim.IsValid():
            by = float((xc.GetLocalToWorldTransform(beam_prim) * self.base_mat_inv).ExtractTranslation()[1])
            self.sensor_y_window = (by - 0.038, by + 0.085)
            print(f"[BeamSensor] Aligned to LaserBeamVisual at Y={by:+.3f}m -> window={np.round(self.sensor_y_window, 3)}")

        self._scan_dynamic_cubes()

    def _scan_dynamic_cubes(self):
        skip = ("conveyor", "table", "ground", "pedestal", "targetslot", "guide", "beam", "rail", "rollers", "sorter")
        prune = ("Looks", "Physics_materials", "ConveyorBeltGraph", "OmniverseKit", "Render")
        found = []
        it = iter(Usd.PrimRange(self.stage.GetPseudoRoot()))
        for prim in it:
            pstr = str(prim.GetPath())
            pname = prim.GetName()
            if pstr == self.robot_path or pname in prune or pname.startswith("SM_ConveyorBelt"):
                it.PruneChildren()
                continue
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            ka = prim.GetAttribute("physics:kinematicEnabled")
            if ka and ka.IsValid() and bool(ka.Get()):
                continue
            if any(t in pstr.lower() for t in skip):
                continue
            found.append(pstr)
        self.cached_cube_paths = found

    # ---------------- CONVEYOR & POSE IO ----------------

    def set_conveyor_speed(self, speed: float):
        spd = float(speed)
        running = abs(spd) > 1e-4
        changed = (self._last_belt_speed is None) or (abs(self._last_belt_speed - spd) > 1e-5)
        self._last_belt_speed = spd

        for track in INPUT_CONVEYOR_TRACKS:
            gpath = f"{track}/ConveyorBeltGraph"
            bpath = f"{track}/Belt"
            if changed and HAS_OG:
                try:
                    g = og.get_graph_by_path(gpath)
                    if g is not None and g.is_valid():
                        v = g.find_variable("Velocity")
                        if v is not None and v.is_valid():
                            v.set(spd)
                except Exception:
                    pass
                for spec, val in ((f"{gpath}.graph:variable:Velocity", spd), (f"{gpath}/ConveyorNode.inputs:enabled", running)):
                    try:
                        a = og.Controller.attribute(spec)
                        if a.is_valid():
                            og.Controller.set(a, val)
                    except Exception:
                        pass

            if changed:
                gp = self.stage.GetPrimAtPath(gpath)
                if gp.IsValid() and gp.GetAttribute("graph:variable:Velocity").IsValid():
                    gp.GetAttribute("graph:variable:Velocity").Set(spd)

            bp = self.stage.GetPrimAtPath(bpath)
            if bp.IsValid():
                if bp.GetAttribute("physxSurfaceVelocity:surfaceVelocity").IsValid():
                    bp.GetAttribute("physxSurfaceVelocity:surfaceVelocity").Set(Gf.Vec3f(spd, 0.0, 0.0))
                if bp.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled").IsValid():
                    bp.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled").Set(running)

            if self.usdrt_stage is not None:
                try:
                    rbp = self.usdrt_stage.GetPrimAtPath(bpath)
                    if rbp and rbp.IsValid():
                        rsv = rbp.GetAttribute("physxSurfaceVelocity:surfaceVelocity")
                        if rsv and rsv.IsValid():
                            rsv.Set(usdrt.Gf.Vec3f(spd, 0.0, 0.0))
                        ren = rbp.GetAttribute("physxSurfaceVelocity:surfaceVelocityEnabled")
                        if ren and ren.IsValid():
                            ren.Set(running)
                except Exception:
                    pass

        if changed:
            print(f"[ConveyorSensor] Belt -> {'STOPPED (0.0)' if not running else f'RUNNING ({spd:.2f})'}")

    def read_cube_local_pose(self, path: str):
        m = None
        if self.usdrt_stage is not None:
            try:
                rp = self.usdrt_stage.GetPrimAtPath(path)
                if rp and rp.IsValid():
                    pa = rp.GetAttribute("_worldPosition")
                    if pa and pa.IsValid() and pa.HasValue():
                        p = pa.Get()
                        m = Gf.Matrix4d(1.0)
                        oa = rp.GetAttribute("_worldOrientation")
                        if oa and oa.IsValid() and oa.HasValue():
                            q = oa.Get()
                            m.SetRotateOnly(Gf.Quatd(float(q.GetReal()), Gf.Vec3d(*[float(v) for v in q.GetImaginary()])))
                        m.SetTranslateOnly(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
            except Exception:
                m = None
        if m is None:
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                return None, None
            m = UsdGeom.XformCache().GetLocalToWorldTransform(prim)

        rel = m * self.base_mat_inv
        t = rel.ExtractTranslation()
        q = rel.ExtractRotationQuat()
        im = q.GetImaginary()
        pos = np.array([float(t[0]), float(t[1]), float(t[2])], dtype=np.float32)
        quat = canonical_cube_quat(float(im[0]), float(im[1]), float(im[2]), float(q.GetReal()))
        return pos, quat

    def update_laser_and_find_cube(self):
        if not self.cached_cube_paths or self.step_count % 60 == 0:
            self._scan_dynamic_cubes()

        y0, y1 = self.sensor_y_window
        beam_blocked = False
        beam_candidates = []

        for p in self.cached_cube_paths:
            pos, _ = self.read_cube_local_pose(p)
            if pos is None:
                continue
            x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
            if SENSOR_TRIGGER_X[0] <= x <= SENSOR_TRIGGER_X[1] and y0 <= y <= y1 and -0.03 <= z < BEAM_CLEAR_HEIGHT_Z:
                beam_blocked = True
                if p not in self.placed_cubes:
                    beam_candidates.append((abs(y), p))

        self.set_conveyor_speed(0.0 if beam_blocked else CONVEYOR_RUN_SPEED)
        if beam_candidates:
            beam_candidates.sort(key=lambda item: item[0])
            return beam_candidates[0][1]
        return None

    # ---------------- ROBOT JOINT IO ----------------

    def _send_joint_targets(self, dof9: np.ndarray):
        for j in range(7):
            if self.arm_drives[j]:
                self.arm_drives[j].GetTargetPositionAttr().Set(float(np.degrees(dof9[j])))
        for f in range(2):
            if self.finger_drives[f] and self.finger_drives[f].GetTargetPositionAttr().IsValid():
                self.finger_drives[f].GetTargetPositionAttr().Set(float(dof9[7 + f]))

    def _init_articulation(self):
        names_9 = [f"panda_joint{j}" for j in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
        if HAS_TENSORS:
            for backend in ("numpy", "torch"):
                try:
                    sv = omni.physics.tensors.create_simulation_view(backend)
                    av = sv.create_articulation_view(self.robot_path)
                    if av is not None and av.count > 0:
                        raw = getattr(av, "dof_names", None) or getattr(av.shared_metatype, "dof_names", None)
                        dnames = list(raw[0]) if isinstance(raw[0], (list, tuple)) else list(raw)
                        self.dof_order = [dnames.index(n) for n in names_9]
                        self.sim_view, self.art_view, self.single_art = sv, av, None
                        print(f"[FrankaController] Attached ArticulationView ({backend}) -> RealPhysX=True")
                        return
                except Exception:
                    pass
        try:
            from isaacsim.core.prims import SingleArticulation
            art = SingleArticulation(prim_path=self.robot_path)
            art.initialize()
            self.dof_order = [list(art.dof_names).index(n) for n in names_9]
            self.single_art, self.art_view = art, None
            print("[FrankaController] Attached SingleArticulation -> RealPhysX=True")
        except Exception:
            pass

    def _read_dof_state(self, dt: float) -> bool:
        if self.art_view is None and self.single_art is None and (self.step_count <= 3 or self.step_count % 20 == 0):
            self._init_articulation()

        if self.art_view is not None and self.dof_order is not None:
            try:
                p = self.art_view.get_dof_positions()[0]
                v = self.art_view.get_dof_velocities()[0]
                if isinstance(p, torch.Tensor):
                    p, v = p.detach().cpu().numpy(), v.detach().cpu().numpy()
                self.current_dof_pos = np.asarray(p[self.dof_order], dtype=np.float32)
                self.current_dof_vel = np.asarray(v[self.dof_order], dtype=np.float32)
                return True
            except Exception:
                self.art_view = None

        if self.single_art is not None and self.dof_order is not None:
            try:
                p = np.asarray(self.single_art.get_joint_positions(), dtype=np.float32).reshape(-1)
                v = np.asarray(self.single_art.get_joint_velocities(), dtype=np.float32).reshape(-1)
                self.current_dof_pos = p[self.dof_order]
                self.current_dof_vel = v[self.dof_order]
                return True
            except Exception:
                self.single_art = None

        try:
            vals = []
            for idx, jp in enumerate(self.joint_prims):
                aname = "state:angular:physics:position" if idx < 7 else "state:linear:physics:position"
                val = None
                if self.usdrt_stage is not None and jp.IsValid():
                    rjp = self.usdrt_stage.GetPrimAtPath(str(jp.GetPath()))
                    if rjp and rjp.IsValid():
                        ra = rjp.GetAttribute(aname)
                        if ra and ra.IsValid() and ra.HasValue():
                            val = float(ra.Get())
                if val is None and jp.IsValid():
                    ua = jp.GetAttribute(aname)
                    if ua and ua.IsValid() and ua.Get() is not None:
                        val = float(ua.Get())
                if val is None:
                    return False
                vals.append(np.radians(val) if idx < 7 else val)
            new_p = np.asarray(vals, dtype=np.float32)
            self.current_dof_vel = (new_p - self.current_dof_pos) / max(dt, 1e-3)
            self.current_dof_pos = new_p
            return True
        except Exception:
            return False

    def _enter_retract_then_home(self, retract_steps: int):
        q_pol = self.current_dof_pos[:7].copy()
        q_pol[6] -= GRASP_WRIST_YAW_OFFSET
        self.retract_q = q_pol
        self.retract_steps = retract_steps
        self.state = "RETRACT_UP"

    # ---------------- 20 HZ CONTROL LOOP ----------------

    def step_control(self, dt: float):
        real_physx = self._read_dof_state(dt)
        home_dof = home_dof_physical()
        beam_cube = self.update_laser_and_find_cube()

        # STATE 1: WAIT FOR CUBE TO HIT LASER BEAM & STOP SMOOTHLY
        if self.state == "WAIT_CUBE":
            self._send_joint_targets(home_dof)
            if beam_cube is not None:
                if self.target_cube_path != beam_cube:
                    self.target_cube_path = beam_cube
                    self.settle_steps = 5
                elif self.settle_steps > 0:
                    self.settle_steps -= 1
                else:
                    self.attempt_steps = 0
                    self.empty_close_steps = 0
                    self.missed_lift_steps = 0
                    self.place_ok_steps = 0
                    self.prev_cube_z = None
                    self.policy.start_episode()
                    self.state = "PICK_AND_PLACE"
                    cpos, _ = self.read_cube_local_pose(self.target_cube_path)
                    print(f"[BeamSensor] Pick {self.target_cube_path} at ({cpos[0]:.3f}, {cpos[1]:.3f}, {cpos[2]:.3f})")
            else:
                self.target_cube_path = None
            return

        # STATE 2: RETRACT GRIPPER STRAIGHT UP (+Z) AFTER RELEASE / RETRY
        if self.state == "RETRACT_UP":
            self.retract_steps -= 1
            _, _, jac = franka_fk_and_jacobian(self.retract_q)
            jjt = jac @ jac.T + (IK_DAMPING ** 2) * np.eye(6, dtype=np.float32)
            dq = jac.T @ np.linalg.solve(jjt, np.array([0.0, 0.0, 0.018, 0.0, 0.0, 0.0], dtype=np.float32))
            self.retract_q = np.clip(self.retract_q + dq, JOINT_LOWER, JOINT_UPPER)

            cmd = home_dof.copy()
            cmd[:7] = self.retract_q
            cmd[6] = np.clip(self.retract_q[6] + GRASP_WRIST_YAW_OFFSET, JOINT_LOWER[6], JOINT_UPPER[6])
            cmd[7:] = 0.04
            self._send_joint_targets(cmd)
            if not real_physx:
                self.current_dof_pos = cmd
            if self.retract_steps <= 0:
                self.home_start_dof = self.current_dof_pos.copy()
                self.home_steps = 0
                self.state = "RETURN_HOME"
            return

        # STATE 3: RETURN TO EXACT HOME POSE BEFORE PICKING NEXT CUBE
        if self.state == "RETURN_HOME":
            self.home_steps += 1
            ramp = min(1.0, self.home_steps / 18.0)
            cmd = home_dof.copy()
            cmd[:7] = (1.0 - ramp) * self.home_start_dof[:7] + ramp * home_dof[:7]
            cmd[7:] = 0.04
            self._send_joint_targets(cmd)
            if not real_physx:
                self.current_dof_pos = cmd
                self.current_dof_vel[:] = 0.0

            err = float(np.max(np.abs(self.current_dof_pos[:7] - home_dof[:7])))
            vel = float(np.max(np.abs(self.current_dof_vel[:7])))
            if (ramp >= 1.0 and err < 0.025 and vel < 0.05) or self.home_steps >= 65:
                self.policy.start_episode()
                self.target_cube_path = None
                self.state = "WAIT_CUBE"
                print(f"[FrankaController] Home converged (err={err:.3f} rad) -> Ready for next cube!")
            return

        # STATE 4: RUN BC-RNN PICK & PLACE POLICY
        c_pos, c_quat = self.read_cube_local_pose(self.target_cube_path)
        if c_pos is None or c_pos[2] < -0.10:
            if self.target_cube_path:
                self.placed_cubes.add(self.target_cube_path)
            self._enter_retract_then_home(6)
            return

        q_pol = self.current_dof_pos.copy()
        q_pol[6] -= GRASP_WRIST_YAW_OFFSET
        eef_pos, eef_quat, jac = franka_fk_and_jacobian(q_pol[:7])
        finger_mean = 0.5 * (float(self.current_dof_pos[7]) + float(self.current_dof_pos[8]))

        # Check if cube has touched the target table and settled stably
        dz = abs(float(c_pos[2]) - self.prev_cube_z) if self.prev_cube_z is not None else 1.0
        self.prev_cube_z = float(c_pos[2])
        xy_dist = float(np.linalg.norm(c_pos[:2] - TARGET_XY))
        on_target = (
            (xy_dist < 0.11 or (c_pos[1] > 0.34 and abs(c_pos[0]) < 0.18))
            and c_pos[0] < 0.20
            and (SIDE_TABLE_TOP_Z - 0.015 <= c_pos[2] <= SIDE_TABLE_TOP_Z + 0.095)
        )
        if on_target and dz < 0.004 and finger_mean > 0.0355:
            self.place_ok_steps += 1
        else:
            self.place_ok_steps = 0

        if self.place_ok_steps >= 9:
            self.placed_count += 1
            self.placed_cubes.add(self.target_cube_path)
            print(f"[FrankaController] SUCCESS #{self.placed_count}! Placed {self.target_cube_path} -> Retracting UP & HOME.")
            self._enter_retract_then_home(10)
            return

        obs = {
            "joint_pos": torch.from_numpy(q_pol - DEFAULT_JOINT_POS).float().to(self.device),
            "joint_vel": torch.from_numpy(self.current_dof_vel).float().to(self.device),
            "eef_pos": torch.from_numpy(eef_pos).float().to(self.device),
            "eef_quat": torch.from_numpy(eef_quat).float().to(self.device),
            "gripper_pos": torch.from_numpy(
                np.array([self.current_dof_pos[7], -self.current_dof_pos[8]], dtype=np.float32)
            ).float().to(self.device),
            "object": torch.from_numpy(np.concatenate([c_pos, c_quat, c_pos - eef_pos]).astype(np.float32)).float().to(self.device),
        }
        with torch.no_grad():
            act = self.policy(obs)
        if isinstance(act, torch.Tensor):
            act = act.detach().cpu().numpy()
        act = np.asarray(act, dtype=np.float32).reshape(-1)
        if self.act_min is not None:
            act = 0.5 * (act + 1.0) * (self.act_max - self.act_min) + self.act_min

        # Auto-retry if gripper closed empty or missed lift
        self.attempt_steps += 1
        self.empty_close_steps = (self.empty_close_steps + 1) if (real_physx and act[6] < 0.0 and finger_mean < 0.015) else 0
        self.missed_lift_steps = (
            (self.missed_lift_steps + 1)
            if (self.attempt_steps > 45 and act[6] < 0.0 and eef_pos[2] > 0.13 and c_pos[2] < 0.055 and c_pos[0] > 0.25)
            else 0
        )
        if self.empty_close_steps >= 14 or self.missed_lift_steps >= 8 or self.attempt_steps >= 240:
            self.retry_count += 1
            print(f"[FrankaController] RETRY #{self.retry_count} on {self.target_cube_path} -> Retracting & trying again.")
            self._enter_retract_then_home(6)
            return

        # Differential IK + -90 deg wrist yaw offset
        task_err = np.concatenate([act[:3] * IK_SCALE, delta_rot_error(eef_quat, act[3:6] * IK_SCALE)])
        jjt = jac @ jac.T + (IK_DAMPING ** 2) * np.eye(6, dtype=np.float32)
        q_next = np.clip(q_pol[:7] + jac.T @ np.linalg.solve(jjt, task_err), JOINT_LOWER, JOINT_UPPER)

        cmd = self.current_dof_pos.copy()
        cmd[:7] = q_next
        cmd[6] = np.clip(q_next[6] + GRASP_WRIST_YAW_OFFSET, JOINT_LOWER[6], JOINT_UPPER[6])
        cmd[7:] = 0.04 if act[6] >= 0.0 else 0.0
        self._send_joint_targets(cmd)

        if not real_physx:
            nxt = self.current_dof_pos.copy()
            nxt[:7] = 0.74 * self.current_dof_pos[:7] + 0.26 * cmd[:7]
            nxt[7:] = 0.04 if act[6] >= 0.0 else 0.025
            self.current_dof_vel = (nxt - self.current_dof_pos) / max(dt, 1e-3)
            self.current_dof_pos = nxt

        if self.step_count % 20 == 0:
            print(
                f"[Step {self.step_count:4d}] EEF=({eef_pos[0]:+.2f},{eef_pos[1]:+.2f},{eef_pos[2]:+.2f}) "
                f"Cube=({c_pos[0]:+.2f},{c_pos[1]:+.2f},{c_pos[2]:+.2f}) Grip={act[6]:+.1f} f={finger_mean:.3f} PhysX={real_physx}"
            )

    def on_update(self, event):
        if not self.running:
            return
        if not self.timeline.is_playing():
            self.was_playing = False
            return

        if not self.was_playing:
            self._refresh_scene_info()
            self.art_view = None
            self.single_art = None
            self._last_belt_speed = None
            self.placed_cubes.clear()
            self.target_cube_path = None
            self.state = "WAIT_CUBE"
            self.step_count = 0
            self.acc_dt = 0.0
            home = home_dof_physical()
            self.current_dof_pos = home.copy()
            self.current_dof_vel[:] = 0.0
            self.policy.start_episode()
            self._init_articulation()
            if self.art_view is not None and self.dof_order is not None:
                try:
                    fp = self.art_view.get_dof_positions()[0]
                    is_t = isinstance(fp, torch.Tensor)
                    for di, si in enumerate(self.dof_order):
                        fp[si] = float(home[di])
                    self.art_view.set_dof_positions(fp.unsqueeze(0) if is_t else fp[None, :])
                except Exception:
                    pass
            self._send_joint_targets(home)
            self.update_laser_and_find_cube()
            self.was_playing = True

        dt = float(event.payload.get("dt", 1.0 / 60.0))
        self.acc_dt += dt
        if self.acc_dt < CONTROL_DT:
            return
        step_dt = min(self.acc_dt, 0.10)
        self.acc_dt = 0.0
        self.step_count += 1
        try:
            self.step_control(step_dt)
        except Exception as exc:
            print(f"[FrankaController ERROR] {exc}")

    def stop(self):
        self.running = False
        self.sub = None
        print("[FrankaController] Stopped.")


_franka_controller = FrankaPolicyController()
