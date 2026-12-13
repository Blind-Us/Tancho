"""V4 environment: ``TanchoV4-Train-v0`` and ``TanchoV4-Play-v0``.

Actor input (34): IMU gravity (3), IMU gyro (3), velocity command (3), wheel speeds (2),
last action (6), leg angles (4), leg speeds (4), LT/RT (2), their phase (2), wheel odometry
since the hold point (2), charge state (3).  Action (6): 4 leg position offsets (0.6 rad),
2 wheel speeds (rated speed 52.36 rad/s).

Train: random velocity commands (40 % zero, 4-12 s each), random LT/RT and charge presses,
body kicks every 3-6 s, friction / mass / CoM / gain randomization, 10-20 ms latency,
half flat / half 0-2 cm bumps.  Play: one robot, 30 s, nominal physics, no presses or kicks.
"""

from __future__ import annotations

import math

import isaaclab.envs.mdp as isaac_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp
from .mdp import LEGS, WHEELS
from .scene import (
    DECIMATION,
    EPISODE_LENGTH_S,
    FAILURE_TILT_RAD,
    LEG_ACTION_SCALE_RAD,
    LEG_EFFORT_LIMIT_NM,
    LEG_JOINTS,
    NOMINAL_FRICTION,
    SIM_DT_S,
    TERRAIN,
    WHEEL_EFFORT_LIMIT_NM,
    WHEEL_JOINTS,
    WHEEL_RADIUS_M,
    WHEEL_RATED_SPEED_RAD_S,
    SceneCfg,
    make_terrain,
    play_generator,
)
from .skills import ChargeCommandCfg, ClimbLegActionDelayedCfg, ClimbTriggerCommandCfg, JointVelocityActionDelayedCfg

_IMU = SceneEntityCfg("imu")
_COMMAND = {"command_name": "base_velocity"}


# -- commands ---------------------------------------------------------------------------------
@configclass
class CommandsCfg:
    base_velocity = isaac_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 12.0),
        rel_standing_envs=0.4,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=False,
        ranges=isaac_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.2, 1.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.5, 1.5), heading=(0.0, 0.0)
        ),
    )
    # LT / RT: random presses (L, R or both, 0.2-0.5 s, follow-ups half the time).
    climb = ClimbTriggerCommandCfg(random_press_prob=0.8, burst_prob=0.5, both_skew_s=0.06)
    # Charge button: hold to crouch (dthigh -0.45, dcalf +1.10 at full depth in 0.45 s).
    charge = ChargeCommandCfg(crouch=(-0.45, 1.10), crouch_s=0.45, jump=False)


# -- actions ------------------------------------------------------------------------------------
@configclass
class ActionsCfg:
    leg_pos = ClimbLegActionDelayedCfg(
        asset_name="robot",
        joint_names=LEG_JOINTS,
        scale=LEG_ACTION_SCALE_RAD,
        use_default_offset=True,
        preserve_order=True,
        charge_command_name="charge",
        min_delay_substeps=2,
    )
    wheel_vel = JointVelocityActionDelayedCfg(
        asset_name="robot",
        joint_names=WHEEL_JOINTS,
        scale=WHEEL_RATED_SPEED_RAD_S,
        use_default_offset=True,
        preserve_order=True,
        min_delay_substeps=2,
    )


# -- observations ---------------------------------------------------------------------------------
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Hardware-available signals only (34)."""

        imu_projected_gravity = ObsTerm(func=isaac_mdp.imu_projected_gravity, params={"asset_cfg": _IMU}, noise=Unoise(n_min=-0.02, n_max=0.02))
        imu_ang_vel = ObsTerm(func=isaac_mdp.imu_ang_vel, params={"asset_cfg": _IMU}, noise=Unoise(n_min=-0.05, n_max=0.05), scale=0.25)
        velocity_commands = ObsTerm(func=isaac_mdp.generated_commands, params=_COMMAND)
        wheel_vel = ObsTerm(func=isaac_mdp.joint_vel_rel, params={"asset_cfg": WHEELS}, noise=Unoise(n_min=-0.2, n_max=0.2), scale=0.05)
        last_action = ObsTerm(func=isaac_mdp.last_action)
        leg_pos = ObsTerm(func=isaac_mdp.joint_pos_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.01, n_max=0.01))
        leg_vel = ObsTerm(func=isaac_mdp.joint_vel_rel, params={"asset_cfg": LEGS}, noise=Unoise(n_min=-0.2, n_max=0.2), scale=0.05)
        climb_trigger = ObsTerm(func=isaac_mdp.generated_commands, params={"command_name": "climb"})
        climb_phase = ObsTerm(func=mdp._climb_phase)
        wheel_odom = ObsTerm(func=mdp.wheel_odometry_hold, params={"asset_cfg": WHEELS}, scale=2.0)
        charge_state = ObsTerm(func=mdp.charge_obs)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged: true velocities, height, terrain scan, displacement from the hold point."""

        base_lin_vel = ObsTerm(func=isaac_mdp.base_lin_vel, scale=2.0)
        base_ang_vel = ObsTerm(func=isaac_mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=isaac_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=isaac_mdp.generated_commands, params=_COMMAND)
        wheel_vel = ObsTerm(func=isaac_mdp.joint_vel_rel, params={"asset_cfg": WHEELS}, scale=0.05)
        last_action = ObsTerm(func=isaac_mdp.last_action)
        base_height = ObsTerm(func=isaac_mdp.base_pos_z)
        leg_pos = ObsTerm(func=isaac_mdp.joint_pos_rel, params={"asset_cfg": LEGS})
        leg_vel = ObsTerm(func=isaac_mdp.joint_vel_rel, params={"asset_cfg": LEGS}, scale=0.05)
        climb_trigger = ObsTerm(func=isaac_mdp.generated_commands, params={"command_name": "climb"})
        climb_phase = ObsTerm(func=mdp._climb_phase)
        height_scan = ObsTerm(func=isaac_mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.26}, clip=(-0.5, 0.5))
        wheel_odom = ObsTerm(func=mdp.wheel_odometry_hold, params={"asset_cfg": WHEELS}, scale=2.0)
        root_disp = ObsTerm(func=mdp.hold_displacement_b, scale=2.0)
        charge_state = ObsTerm(func=mdp.charge_obs)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# -- rewards ---------------------------------------------------------------------------------------
@configclass
class PlayRewardsCfg:
    """Rewards as logged by Play (skills stage; spawn-point hold)."""

    is_alive = RewTerm(func=isaac_mdp.is_alive, weight=1.0)
    termination_penalty = RewTerm(func=isaac_mdp.is_terminated, weight=-200.0)
    upright = RewTerm(func=mdp.flat_orientation_l2_gated, weight=-10.0)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2_gated, weight=-0.05)
    lin_vel_xy = RewTerm(func=isaac_mdp.track_lin_vel_xy_exp, weight=1.0, params={**_COMMAND, "std": 0.25})
    ang_vel_z = RewTerm(func=isaac_mdp.track_ang_vel_z_exp, weight=0.5, params={**_COMMAND, "std": 0.25})
    wheel_vel_l1 = RewTerm(func=isaac_mdp.joint_vel_l1, weight=-0.05, params={"asset_cfg": WHEELS})
    wheel_torque = RewTerm(func=isaac_mdp.joint_torques_l2, weight=-0.1 / WHEEL_EFFORT_LIMIT_NM**2, params={"asset_cfg": WHEELS})
    action_rate = RewTerm(func=mdp.action_rate_l2_relaxed, weight=-0.01)
    wheel_vel_limit = RewTerm(func=isaac_mdp.joint_vel_limits, weight=-1.0, params={"asset_cfg": WHEELS, "soft_ratio": 0.9})
    vertical_vel = RewTerm(func=mdp.lin_vel_z_l2_gated, weight=-1.0)
    capture_point = RewTerm(
        func=mdp.wheel_capture_point_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "left_wheel_body": "wheel_L", "right_wheel_body": "wheel_R",
                "error_scale": 0.05, "wheel_radius": WHEEL_RADIUS_M},
    )
    mirror = RewTerm(func=mdp.mirror_leg_l2_gated, weight=-20.0)
    leg_deviation = RewTerm(func=mdp.joint_deviation_l1_gated, weight=-1.0, params={"asset_cfg": LEGS})
    leg_torque = RewTerm(func=mdp.joint_torques_l2_relaxed, weight=-0.01 / LEG_EFFORT_LIMIT_NM**2, params={"asset_cfg": LEGS})
    leg_acc = RewTerm(func=mdp.joint_acc_l2_relaxed, weight=-2.5e-7, params={"asset_cfg": LEGS})
    leg_pos_limits = RewTerm(func=isaac_mdp.joint_pos_limits, weight=-10.0, params={"asset_cfg": LEGS})
    leg_reference = RewTerm(func=mdp.leg_reference_tracking, weight=3.0, params={"ref_style": "v1"})
    hop_rise = RewTerm(func=mdp.hop_flight_rise, weight=200.0, params={"max_rise": 0.06})
    pos_hold = RewTerm(func=mdp.position_hold_exp, weight=2.0, params={"std": 0.05})
    pos_l1 = RewTerm(func=mdp.position_hold_l1, weight=-2.0)
    wheel_saturation = RewTerm(func=mdp.wheel_saturation, weight=-0.2, params={"asset_cfg": WHEELS})
    wheel_slip = RewTerm(func=mdp.wheel_slip, weight=-2.0, params={"asset_cfg": SceneEntityCfg("robot", body_names=["wheel_L", "wheel_R"])})
    charge_reference = RewTerm(func=mdp.charge_tracking, weight=3.0)
    charge_rise = RewTerm(func=mdp.charge_flight_rise, weight=200.0)


@configclass
class RewardsCfg(PlayRewardsCfg):
    """Train: hold point instead of spawn point, return-to-hold tracking, heading hold, overspeed."""

    lin_vel_xy = RewTerm(func=mdp.track_lin_vel_hold_exp, weight=2.5, params={**_COMMAND, "std": 0.4})
    ang_vel_z = RewTerm(func=mdp.track_ang_vel_hold_exp, weight=1.25, params={**_COMMAND, "std": 0.4})
    wheel_vel_l1 = RewTerm(func=mdp.joint_vel_l1_standing, weight=-0.05, params={"asset_cfg": WHEELS})
    capture_point = None  # Play only
    pos_hold = RewTerm(func=mdp.hold_exp_standing, weight=8.0, params={"std": 0.05})
    pos_l1 = RewTerm(func=mdp.hold_l1_standing, weight=-20.0)
    charge_rise = None  # Play only
    pos_hold_wide = RewTerm(func=mdp.hold_exp_standing, weight=4.0, params={"std": 0.2})
    heading_hold = RewTerm(func=mdp.heading_hold_exp_standing, weight=2.0, params={"std": 0.1})
    heading_l1 = RewTerm(func=mdp.heading_l1_standing, weight=-4.0)
    overspeed = RewTerm(func=mdp.overspeed_sq, weight=-4.0)


# -- terminations -------------------------------------------------------------------------------------
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=isaac_mdp.time_out, time_out=True)
    # Tilt past 15 deg, or 35 deg while a button is (recently) pressed.
    tilt = DoneTerm(func=mdp.bad_orientation_gated, params={"limit_angle": FAILURE_TILT_RAD, "limit_angle_lift": math.radians(35.0)})
    body_contact = DoneTerm(
        func=isaac_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link_root", "thigh_.*", "calf_.*"]), "threshold": 10.0},
    )


# -- events (domain randomization) ---------------------------------------------------------------------
@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=isaac_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.4, 1.2),
            "dynamic_friction_range": (0.4, 1.2),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    add_base_mass = EventTerm(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["base_link_root"]), "mass_distribution_params": (-0.15, 0.25), "operation": "add"},
    )
    reset_base = EventTerm(
        func=isaac_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"pitch": (-0.05, 0.05)}, "velocity_range": {"x": (-0.1, 0.1), "pitch": (-0.2, 0.2)}},
    )
    reset_joints = EventTerm(
        func=isaac_mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )
    push_robot = EventTerm(func=mdp.push_body_forward, mode="interval", interval_range_s=(3.0, 6.0), params={"speed_range": (-0.8, 0.8)})
    leg_gains = EventTerm(
        func=isaac_mdp.randomize_actuator_gains,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS), "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2), "operation": "scale"},
    )
    wheel_gains = EventTerm(
        func=isaac_mdp.randomize_actuator_gains,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS), "damping_distribution_params": (0.8, 1.2), "operation": "scale"},
    )
    base_com = EventTerm(
        func=isaac_mdp.randomize_rigid_body_com,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["base_link_root"]),
                "com_range": {"x": (-0.02, 0.02), "y": (-0.01, 0.01), "z": (-0.01, 0.01)}},
    )


# -- environments ------------------------------------------------------------------------------------------
@configclass
class TanchoV4EnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.sim.dt = SIM_DT_S
        self.decimation = DECIMATION
        self.sim.render_interval = DECIMATION
        self.episode_length_s = EPISODE_LENGTH_S


@configclass
class TanchoV4PlayEnvCfg(TanchoV4EnvCfg):
    """One robot on a 16 m flat tile for 30 s: nominal physics, no noise, presses, kicks or latency."""

    rewards: PlayRewardsCfg = PlayRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.terrain = make_terrain(play_generator(TERRAIN, "flat", 0.0, size=16.0), max_init_level=None)
        self.episode_length_s = 30.0
        self.observations.policy.enable_corruption = False
        self.events.physics_material.params["static_friction_range"] = (NOMINAL_FRICTION, NOMINAL_FRICTION)
        self.events.physics_material.params["dynamic_friction_range"] = (NOMINAL_FRICTION, NOMINAL_FRICTION)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.leg_gains = None
        self.events.wheel_gains = None
        self.events.push_robot = None
        self.events.reset_base.params["pose_range"] = {}
        self.events.reset_base.params["velocity_range"] = {}
        for term in (self.actions.leg_pos, self.actions.wheel_vel):
            term.min_delay_substeps = 0
            term.max_delay_substeps = 0
        self.commands.base_velocity.rel_standing_envs = 1.0
        self.commands.base_velocity.resampling_time_range = (10.0, 10.0)
        self.commands.climb.random_press_prob = 0.0
        self.commands.climb.burst_prob = 0.0
        self.commands.climb.both_skew_s = 0.0
        self.commands.charge.press_prob = 0.0
        # Camera follows the root from about 1.1 m away.
        self.viewer = ViewerCfg(eye=(0.8, 0.8, 0.1), lookat=(0.0, 0.0, -0.1), origin_type="asset_root", asset_name="robot")
