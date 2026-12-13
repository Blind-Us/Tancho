"""Robot, sensors and ground for the V4 tasks.

The robot is the V3 simulation model (``assets/robots/Tancho_v3/urdf/Tancho_v3.urdf``).
Timing: 200 Hz PhysX, 50 Hz policy (decimation 4).
"""

from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, ImuCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
from isaaclab.utils import configclass

URDF = Path(__file__).resolve().parents[1] / "assets" / "robots" / "Tancho_v3" / "urdf" / "Tancho_v3.urdf"

# -- timing -------------------------------------------------------------------------
SIM_DT_S = 0.005  # 200 Hz PhysX
DECIMATION = 4  # 50 Hz policy / action update (0.02 s)
EPISODE_LENGTH_S = 20.0

# -- joints ---------------------------------------------------------------------------
WHEEL_JOINTS = ["joint_wheel_L", "joint_wheel_R"]
LEG_JOINTS = ["joint_thigh_L", "joint_calf_L", "joint_thigh_R", "joint_calf_R"]
NOMINAL_THIGH_RAD = -0.50
NOMINAL_CALF_RAD = 0.87
NOMINAL_JOINT_POS = {
    "joint_thigh_L": NOMINAL_THIGH_RAD,
    "joint_calf_L": NOMINAL_CALF_RAD,
    "joint_wheel_L": 0.0,
    "joint_thigh_R": NOMINAL_THIGH_RAD,
    "joint_calf_R": NOMINAL_CALF_RAD,
    "joint_wheel_R": 0.0,
}

# -- DM-H3510 wheel motor (velocity mode) ----------------------------------------------
WHEEL_EFFORT_LIMIT_NM = 0.45
WHEEL_VELOCITY_LIMIT_RAD_S = 188.0
WHEEL_KD = 1.0  # velocity-loop Kd, Kp = 0 (DM-H3510 MIT-mode kd = 1.0 on the robot)
WHEEL_RATED_SPEED_RAD_S = 52.3598776  # 500 rpm; action = +/-1 -> +/-rated speed
WHEEL_RADIUS_M = 0.03614

# -- DM-J4310 leg motor (position mode) -------------------------------------------------
LEG_STIFFNESS = 20.0
LEG_DAMPING = 0.2
LEG_EFFORT_LIMIT_NM = 12.5
LEG_VELOCITY_LIMIT_RAD_S = 12.5
LEG_ACTION_SCALE_RAD = 0.6  # leg target = nominal pose + 0.6 rad * action

# -- IMU mounting on base_link_root -------------------------------------------------------
IMU_POS_ROOT = (-0.00835741999, 0.0000000160456, -0.0294337942)
IMU_ROT_ROOT = (0.707106781, 0.707106781, 0.0, 0.0)

# Ground 0.8 x robot material 0.8 (multiply) -> nominal effective friction 0.64.
NOMINAL_FRICTION = 0.8
# Spawn 1 mm above contact so a +/-0.05 rad reset pitch never starts in penetration.
RESET_CLEARANCE_M = 0.001
FAILURE_TILT_RAD = math.radians(15.0)


# -- root height at the nominal pose (URDF forward kinematics) ---------------------------
def _xyz(v: str | None) -> tuple[float, float, float]:
    return tuple(float(x) for x in v.split()) if v else (0.0, 0.0, 0.0)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _axis_rot(axis, angle):
    n = math.sqrt(sum(a * a for a in axis))
    x, y, z = (a / n for a in axis)
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return ((t * x * x + c, t * x * y - s * z, t * x * z + s * y),
            (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
            (t * x * z - s * y, t * y * z + s * x, t * z * z + c))


def _mm(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _mv(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def root_height_at(joint_pos: dict[str, float], urdf: Path = URDF) -> float:
    """Root Z that puts both cylindrical tire colliders on z = 0 (minus a 0.05 mm contact preload)."""
    root = ET.parse(urdf).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    heights = []
    for wheel in ("wheel_L", "wheel_R"):
        chain, link = [], wheel
        while link in by_child:
            chain.append(by_child[link])
            link = by_child[link].find("parent").get("link")
        pos, rot = (0.0, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        for j in reversed(chain):
            o = j.find("origin")
            r = _rpy(*_xyz(o.get("rpy") if o is not None else None))
            if j.get("type", "fixed") != "fixed":
                r = _mm(r, _axis_rot(_xyz(j.find("axis").get("xyz")), joint_pos.get(j.get("name"), 0.0)))
            pos = tuple(a + b for a, b in zip(pos, _mv(rot, _xyz(o.get("xyz") if o is not None else None))))
            rot = _mm(rot, r)
        col = next(c for c in root.find(f"link[@name='{wheel}']").findall("collision") if c.find("geometry/cylinder") is not None)
        cyl, o = col.find("geometry/cylinder"), col.find("origin")
        crot = _mm(rot, _rpy(*_xyz(o.get("rpy") if o is not None else None)))
        center_z = _mv(rot, _xyz(o.get("xyz") if o is not None else None))[2]
        axis_z = crot[2][2]
        support = -(center_z - float(cyl.get("radius")) * math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
                    - 0.5 * float(cyl.get("length")) * abs(axis_z))
        heights.append(-pos[2] + support)
    return max(heights) - 5.0e-5


ROOT_HEIGHT_M = root_height_at(NOMINAL_JOINT_POS)

ROBOT = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(URDF),
        fix_base=False,
        merge_fixed_joints=True,
        # Adjacent hip/knee parts share their mechanical envelope; self-contact
        # would only create artificial internal impulses.
        self_collision=False,
        # Force-type drives.  ``joint_drive=None`` leaves the importer's acceleration-type
        # drive, where PhysX scales Kp/Kd by the tiny link inertia: the legs then fold under
        # their own weight.  Gains and limits are written at runtime by the actuators below.
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        activate_contact_sensors=True,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, ROOT_HEIGHT_M + RESET_CLEARANCE_M),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={name: NOMINAL_JOINT_POS[name] for name in LEG_JOINTS + WHEEL_JOINTS},
        joint_vel={name: 0.0 for name in LEG_JOINTS + WHEEL_JOINTS},
    ),
    soft_joint_pos_limit_factor=0.95,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=LEG_JOINTS,
            stiffness=LEG_STIFFNESS,
            damping=LEG_DAMPING,
            effort_limit_sim=LEG_EFFORT_LIMIT_NM,
            velocity_limit_sim=LEG_VELOCITY_LIMIT_RAD_S,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=WHEEL_JOINTS,
            stiffness=0.0,
            damping=WHEEL_KD,
            effort_limit_sim=WHEEL_EFFORT_LIMIT_NM,
            velocity_limit_sim=WHEEL_VELOCITY_LIMIT_RAD_S,
        ),
    },
)


# -- ground: half flat, half 0-2 cm bumps ---------------------------------------------------
def scaled_random_uniform_terrain(difficulty: float, cfg: "ScaledRandomUniformTerrainCfg"):
    """``random_uniform_terrain`` with noise_range = difficulty-interpolated amplitude (the stock one ignores difficulty)."""
    amp = cfg.amplitude_range[0] + difficulty * (cfg.amplitude_range[1] - cfg.amplitude_range[0])
    amp = max(amp, cfg.noise_step)
    scaled = copy.copy(cfg)
    scaled.noise_range = (-0.5 * amp, 0.5 * amp)
    return random_uniform_terrain(difficulty, scaled)


@configclass
class ScaledRandomUniformTerrainCfg(terrain_gen.HfRandomUniformTerrainCfg):
    function = scaled_random_uniform_terrain
    amplitude_range: tuple[float, float] = (0.0, 0.02)
    """Peak-to-peak bump height (m) at difficulty 0 and 1."""


TERRAIN = TerrainGeneratorCfg(
    seed=0,
    size=(6.0, 6.0),
    border_width=10.0,
    num_rows=10,
    num_cols=12,
    horizontal_scale=0.05,
    vertical_scale=0.001,
    slope_threshold=None,
    use_cache=False,
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
        "rough": ScaledRandomUniformTerrainCfg(
            proportion=0.5, amplitude_range=(0.0, 0.02), noise_range=(0.0, 0.0), noise_step=0.001,
            downsampled_scale=0.1, border_width=0.25,
        ),
    },
)


def make_terrain(generator: TerrainGeneratorCfg, max_init_level: int | None = 2) -> TerrainImporterCfg:
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=generator,
        max_init_terrain_level=max_init_level,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=NOMINAL_FRICTION,
            dynamic_friction=NOMINAL_FRICTION,
            restitution=0.0,
        ),
        debug_vis=False,
    )


def play_generator(generator: TerrainGeneratorCfg, sub_terrain: str, difficulty: float, size: float = 16.0) -> TerrainGeneratorCfg:
    """One large tile of a single sub-terrain at a fixed difficulty (evaluation / video)."""
    gen = copy.deepcopy(generator)
    gen.sub_terrains = {sub_terrain: gen.sub_terrains[sub_terrain]}
    gen.sub_terrains[sub_terrain].proportion = 1.0
    gen.size = (size, size)
    gen.num_rows = 1
    gen.num_cols = 1
    gen.curriculum = False
    gen.difficulty_range = (difficulty, difficulty)
    return gen


@configclass
class SceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = ROBOT
    terrain = make_terrain(TERRAIN, max_init_level=None)
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.85, 0.85, 0.85)),
    )
    imu = ImuCfg(
        prim_path="/World/envs/env_.*/Robot/base_link_root",
        offset=ImuCfg.OffsetCfg(pos=IMU_POS_ROOT, rot=IMU_ROT_ROOT),
        debug_vis=False,
    )
    # Body contact termination.
    contact_forces = ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*", history_length=3)
    # Privileged terrain scan (critic, simulated operator, hop / lift rewards); never an actor input.
    # Yaw-aligned grid from 2.5 cm behind to 32.5 cm ahead of the root, y = -0.1..0.1 m.
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link_root",
        offset=RayCasterCfg.OffsetCfg(pos=(0.15, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[0.35, 0.2]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
