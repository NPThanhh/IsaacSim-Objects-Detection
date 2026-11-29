"""Spawn 0.05 m cubes in 3 colors (white, green, red) onto the conveyor. Run inside Isaac Sim Script Editor."""

import time

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

CUBE_SIZE = 0.05
CUBE_MASS = 0.15
COLORS = {  # spawn order cycles: white -> green -> red
    "white": (1.0, 1.0, 1.0),
    "green": (0.0, 0.8, 0.0),
    "red": (0.9, 0.0, 0.0),
}

BATCH_SIZE = 7
SPAWN_INTERVAL = 10.0
START_POSITION = (0.0, 0.0, 2.0)
SPACING = 0.16  # spacing between cubes along the X axis
ROOT_PATH = "/World/CubeSpawner"

for old in ("_cube_spawner", "_beverage_spawner"):
    if old in globals():
        globals()[old].stop()


class CubeSpawner:
    def __init__(self):
        self.stage = omni.usd.get_context().get_stage()
        self.timeline = omni.timeline.get_timeline_interface()
        self.batch = 0
        self.count = 0
        self.elapsed = 0.0
        self.last_time = time.monotonic()
        self.running = True

        for path in (ROOT_PATH, "/World/BeverageSpawner"):
            if self.stage.GetPrimAtPath(path).IsValid():
                self.stage.RemovePrim(path)
        UsdGeom.Xform.Define(self.stage, ROOT_PATH)
        self.materials = {name: self.make_material(name, rgb) for name, rgb in COLORS.items()}

        self.spawn_batch()
        self.sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self.on_update, name="CubeSpawnerUpdate")
        )
        print("[Spawner] Started.")

    def make_material(self, name, rgb):
        path = f"{ROOT_PATH}/Looks/{name}"
        mat = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, f"{path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def spawn_batch(self):
        self.batch += 1
        batch_path = f"{ROOT_PATH}/Batch_{self.batch:04d}"
        UsdGeom.Xform.Define(self.stage, batch_path)
        x0, y0, z0 = START_POSITION
        names = list(COLORS)
        name = names[(self.batch - 1) % len(names)]  # each batch spawns 7 cubes of the same color

        for i in range(BATCH_SIZE):
            self.count += 1
            cube = UsdGeom.Cube.Define(self.stage, f"{batch_path}/{name}_{self.count:03d}")
            cube.CreateSizeAttr(CUBE_SIZE)
            cube.AddTranslateOp().Set(Gf.Vec3d(x0 + i * SPACING, y0, z0))
            prim = cube.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(CUBE_MASS)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[name])
        print(f"[Spawner] Batch {self.batch}: {BATCH_SIZE} x {name}")

    def on_update(self, event):
        now = time.monotonic()
        dt, self.last_time = now - self.last_time, now
        if not self.running:
            return
        if not self.timeline.is_playing():
            self.elapsed = 0.0
            return
        self.elapsed += dt
        while self.elapsed >= SPAWN_INTERVAL:
            self.elapsed -= SPAWN_INTERVAL
            self.spawn_batch()

    def stop(self):
        self.running = False
        self.sub = None
        print("[Spawner] Stopped.")


_cube_spawner = CubeSpawner()
