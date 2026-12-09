"""Mixed-color Cube Pool Spawner (recycles a fixed pool of cubes with zero memory growth)."""

import random
import time

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

CUBE_SIZE = 0.05
CUBE_MASS = 0.15
COLORS = {"white": (1.0, 1.0, 1.0), "green": (0.0, 0.8, 0.0), "red": (0.9, 0.0, 0.0)}

BATCH_SIZE = 7
POOL_BATCHES = 4  # Fixed pool of 28 cubes recycled infinitely (zero USD prim leak)
SPAWN_INTERVAL = 10.0
START_POSITION = (0.0, 0.0, 2.0)
SPACING = 0.16
ROOT_PATH = "/World/CubeSpawner"

for old in ("_cube_spawner", "_beverage_spawner"):
    if old in globals():
        globals()[old].stop()


class CubeSpawner:
    """Manages a fixed circular pool of mixed-color cubes to avoid USD stage memory growth."""

    def __init__(self):
        self.stage = omni.usd.get_context().get_stage()
        self.timeline = omni.timeline.get_timeline_interface()
        self.cursor = 0
        self.elapsed = 0.0
        self.last_time = time.monotonic()
        self.running = True
        self.pool = []

        # Clean up any leftover spawner hierarchies from previous Script Editor runs
        for path in (ROOT_PATH, "/World/BeverageSpawner"):
            if self.stage.GetPrimAtPath(path).IsValid():
                self.stage.RemovePrim(path)
        UsdGeom.Xform.Define(self.stage, ROOT_PATH)
        self.materials = {name: self._make_material(name, rgb) for name, rgb in COLORS.items()}
        self._init_pool()
        self.spawn_batch()

        self.sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self.on_update, name="CubeSpawnerUpdate")
        )
        print(f"[Spawner] Ready (fixed pool={len(self.pool)} mixed-color cubes).")

    def _make_material(self, name: str, rgb: tuple[float, float, float]):
        """Create a reusable UsdPreviewSurface material for a given cube color."""
        path = f"{ROOT_PATH}/Looks/{name}"
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, f"{path}/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        return mat

    def _init_pool(self):
        """Pre-allocate all cube prims parked underground until recycled onto the belt."""
        total = BATCH_SIZE * POOL_BATCHES
        for idx in range(total):
            cube = UsdGeom.Cube.Define(self.stage, f"{ROOT_PATH}/CubePool_{idx:02d}")
            cube.CreateSizeAttr(CUBE_SIZE)
            t_op = cube.AddTranslateOp()
            t_op.Set(Gf.Vec3d(0.0, 0.0, -5.0 - idx * 0.2))
            prim = cube.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(CUBE_MASS)
            self.pool.append((prim, t_op, rb))

    def spawn_batch(self):
        """Reset velocities, re-position, and re-color the next batch from the circular pool."""
        x0, y0, z0 = START_POSITION
        names = list(COLORS)
        spawned_colors = []
        for i in range(BATCH_SIZE):
            prim, t_op, rb = self.pool[self.cursor]
            self.cursor = (self.cursor + 1) % len(self.pool)
            color = random.choice(names)
            spawned_colors.append(color)

            rb.GetVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            rb.GetAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
            t_op.Set(Gf.Vec3d(x0 + i * SPACING, y0, z0))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[color])
        print(f"[Spawner] Recycled batch: {', '.join(spawned_colors)}")

    def on_update(self, event):
        now = time.monotonic()
        dt, self.last_time = now - self.last_time, now
        if not self.running:
            return
        if not self.timeline.is_playing():
            self.elapsed = 0.0
            return
        self.elapsed += dt
        if self.elapsed >= SPAWN_INTERVAL:
            self.elapsed = 0.0
            self.spawn_batch()

    def stop(self):
        self.running = False
        self.sub = None
        print("[Spawner] Stopped.")


_cube_spawner = CubeSpawner()
