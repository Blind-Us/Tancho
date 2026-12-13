"""Observation, reward, event and termination functions of the V4 tasks.

Terms that are not in ``isaaclab.envs.mdp``.  Groups:

* hold point: while the velocity command is zero the robot should stay where it stopped
  (position and heading); the point follows the robot while it is commanded to move.
* button gates: while LT / RT / charge is (recently) pressed, the posture costs are relaxed
  or switched off so a lift, hop or crouch is not punished.
* skills: tracking of the reference lift / crouch and the hop rise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.envs.mdp as mdp
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from .scene import LEG_JOINTS, ROOT_HEIGHT_M, WHEEL_EFFORT_LIMIT_NM, WHEEL_JOINTS, WHEEL_RADIUS_M
from .skills import REF_T_END, _ground_under, _wheel_scan, charge_offsets, is_hop, reference_offsets

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_JOINTS, preserve_order=True)
LEGS = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
ODOM_CLIP_M = 0.5
MOVE_EPS = 0.05


# -- hold point ------------------------------------------------------------------------------
def _update_hold(env: ManagerBasedRLEnv) -> None:
    """The hold point follows the robot while commanded to move / right after a reset.

    Isaac reports the wheel angle wrapped to [-pi, pi]; it is unwrapped once per step
    (the robot's encoders count whole turns).  Envs reset in this step take a fresh hold
    pose on every call.
    """
    step = int(env.common_step_counter)
    robot = env.scene["robot"]
    if not hasattr(env, "_hold_q"):
        env._wheel_ids = robot.find_joints(["joint_wheel_L", "joint_wheel_R"], preserve_order=True)[0]
        q0 = robot.data.joint_pos[:, env._wheel_ids].clone()
        env._wq, env._wq_prev = q0.clone(), q0.clone()
        env._hold_q = q0.clone()
        env._hold_xy = robot.data.root_pos_w[:, :2].clone()
        env._hold_step = -1
    q = robot.data.joint_pos[:, env._wheel_ids]
    if env._hold_step != step:
        env._hold_step = step
        d = q - env._wq_prev
        env._wq += torch.atan2(torch.sin(d), torch.cos(d))
        env._wq_prev = q.clone()
        cmd = env.command_manager.get_command("base_velocity")
        follow = (cmd[:, 0].abs() > MOVE_EPS) | (cmd[:, 2].abs() > MOVE_EPS)
        env._hold_q[follow] = env._wq[follow]
        env._hold_xy[follow] = robot.data.root_pos_w[follow, :2]
        if hasattr(env, "_hold_yaw"):
            env._hold_yaw[follow] = _yaw_w(robot)[follow]
    new = env.episode_length_buf == 0
    if new.any():
        env._wq[new] = q[new]
        env._wq_prev[new] = q[new]
        env._hold_q[new] = q[new]
        env._hold_xy[new] = robot.data.root_pos_w[new, :2]
        if hasattr(env, "_hold_yaw"):
            env._hold_yaw[new] = _yaw_w(robot)[new]


def _standing(env: ManagerBasedRLEnv) -> torch.Tensor:
    cmd = env.command_manager.get_command("base_velocity")
    return ((cmd[:, 0].abs() <= MOVE_EPS) & (cmd[:, 2].abs() <= MOVE_EPS)).float()


def _update_hold_yaw(env: ManagerBasedRLEnv) -> None:
    if not hasattr(env, "_hold_yaw"):
        env._hold_yaw = _yaw_w(env.scene["robot"])
    _update_hold(env)


def _yaw_w(robot) -> torch.Tensor:
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _heading_err(env: ManagerBasedRLEnv) -> torch.Tensor:
    _update_hold_yaw(env)
    e = _yaw_w(env.scene["robot"]) - env._hold_yaw
    return torch.atan2(torch.sin(e), torch.cos(e))


def _hold_dist(env: ManagerBasedRLEnv) -> torch.Tensor:
    _update_hold(env)
    return (env.scene["robot"].data.root_pos_w[:, :2] - env._hold_xy).norm(dim=-1)


# -- observations ----------------------------------------------------------------------------
def _climb_phase(env):
    return climb_phase(env)


def climb_phase(env: ManagerBasedRLEnv, command_name: str = "climb") -> torch.Tensor:
    return env.command_manager.get_term(command_name).phase_obs


def charge_obs(env: ManagerBasedRLEnv, command_name: str = "charge") -> torch.Tensor:
    return env.command_manager.get_term(command_name).obs


def wheel_odometry_hold(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = WHEELS) -> torch.Tensor:
    """(n, 2) wheel travel since the hold point, metres, clipped (0 while moving)."""
    _update_hold(env)
    return ((env._wq - env._hold_q) * WHEEL_RADIUS_M).clamp(-ODOM_CLIP_M, ODOM_CLIP_M)


def hold_displacement_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(n, 2) planar root displacement from the hold point, yaw frame (privileged)."""
    _update_hold(env)
    robot = env.scene["robot"]
    d = robot.data.root_pos_w[:, :2] - env._hold_xy
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=-1).clamp(-1.0, 1.0)


# -- rewards: hold point (standing-gated) --------------------------------------------------------
def hold_exp_standing(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    return _standing(env) * torch.exp(-_hold_dist(env).square() / std**2)


def hold_l1_standing(env: ManagerBasedRLEnv, max_dist: float = 1.0) -> torch.Tensor:
    return _standing(env) * _hold_dist(env).clamp(max=max_dist)


def joint_vel_l1_standing(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return _standing(env) * mdp.joint_vel_l1(env, asset_cfg)


def heading_hold_exp_standing(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    return _standing(env) * torch.exp(-_heading_err(env).square() / std**2)


def heading_l1_standing(env: ManagerBasedRLEnv, max_err: float = 1.0) -> torch.Tensor:
    return _standing(env) * _heading_err(env).abs().clamp(max=max_err)


# While standing, track the speeds that lead back to the hold point instead of zero:
# vx* = -0.5 * forward offset (|vx*| <= 0.15 m/s), wz* = -1.0 * heading error (|wz*| <= 0.4 rad/s).
def track_lin_vel_hold_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity",
                           kp: float = 0.5, vmax: float = 0.15) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)[:, :2].clone()
    st = _standing(env) > 0
    tgt = (-kp * hold_displacement_b(env)[:, 0]).clamp(-vmax, vmax)
    cmd[st, 0] = tgt[st]
    cmd[st, 1] = 0.0
    v = env.scene["robot"].data.root_lin_vel_b[:, :2]
    return torch.exp(-(cmd - v).square().sum(dim=1) / std**2)


def track_ang_vel_hold_exp(env: ManagerBasedRLEnv, std: float, command_name: str = "base_velocity",
                           kp: float = 1.0, wmax: float = 0.4) -> torch.Tensor:
    wz_cmd = env.command_manager.get_command(command_name)[:, 2].clone()
    st = _standing(env) > 0
    tgt = (-kp * _heading_err(env)).clamp(-wmax, wmax)
    wz_cmd[st] = tgt[st]
    wz = env.scene["robot"].data.root_ang_vel_b[:, 2]
    return torch.exp(-(wz_cmd - wz).square() / std**2)


# V4: penalize forward speed beyond the command, relu(|vx| - |vx*| - 0.1)^2 while moving.
def overspeed_sq(env: ManagerBasedRLEnv, command_name: str = "base_velocity", margin: float = 0.1) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)[:, 0]
    vx = env.scene["robot"].data.root_lin_vel_b[:, 0]
    over = (vx.abs() - cmd.abs() - margin).clamp(min=0.0) * (torch.sign(vx) == torch.sign(cmd)).float()
    return (1.0 - _standing(env)) * over.square()


# -- rewards: spawn point (Play only) -------------------------------------------------------------
def _displacement_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]


def position_hold_exp(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    d2 = _displacement_w(env).square().sum(-1)
    return torch.exp(-d2 / std**2)


def position_hold_l1(env: ManagerBasedRLEnv, max_dist: float = 1.0) -> torch.Tensor:
    return _displacement_w(env).norm(dim=-1).clamp(max=max_dist)


# -- rewards: wheels ---------------------------------------------------------------------------------
def wheel_saturation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = WHEELS, ratio: float = 0.95) -> torch.Tensor:
    """Number of wheels (0-2) at >= ``ratio`` of the torque limit."""
    tau = env.scene["robot"].data.applied_torque[:, asset_cfg.joint_ids]
    return (tau.abs() >= ratio * WHEEL_EFFORT_LIMIT_NM).float().sum(-1)


def wheel_slip(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["wheel_L", "wheel_R"])) -> torch.Tensor:
    """Sum over wheels of the tire contact-point planar speed (m/s), for tires on the ground.

    v_contact = v_center + w x (0, 0, -r).
    """
    robot = env.scene["robot"]
    ids = asset_cfg.body_ids
    v = robot.data.body_lin_vel_w[:, ids]
    w = robot.data.body_ang_vel_w[:, ids]
    r = WHEEL_RADIUS_M
    # w x (0, 0, -r) = (-r * w_y, r * w_x, 0)
    vc_x = v[..., 0] - r * w[..., 1]
    vc_y = v[..., 1] + r * w[..., 0]
    grounded = robot.data.body_pos_w[:, ids, 2] < r + 0.005
    return (torch.sqrt(vc_x.square() + vc_y.square()) * grounded).sum(-1)


def wheel_capture_point_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    left_wheel_body: str,
    right_wheel_body: str,
    error_scale: float,
    wheel_radius: float,
    gravity_magnitude: float = 9.81,
    minimum_com_height: float = 0.05,
    max_capture_offset: float = 0.12,
    com_body_name: str | None = None,
) -> torch.Tensor:
    """Penalize wheel-axle distance from the whole-body capture point ``x_com + v_com / sqrt(g/h)``
    (motion along the axle removed).  Weight 0 in Train, kept for Play logging."""

    robot: Articulation = env.scene[asset_cfg.name]
    body_com_pos_w = robot.data.body_com_pos_w
    body_com_vel_w = robot.data.body_com_lin_vel_w

    if com_body_name is not None:
        com_body_ids, _ = robot.find_bodies(com_body_name)
        target_com_w = body_com_pos_w[:, com_body_ids[0], :]
        target_com_vel_w = body_com_vel_w[:, com_body_ids[0], :]
    else:
        mass_cache_name = "_tancho_default_body_mass"
        body_mass = getattr(env, mass_cache_name, None)
        if body_mass is None or body_mass.device != body_com_pos_w.device:
            body_mass = robot.data.default_mass.to(
                device=body_com_pos_w.device,
                dtype=body_com_pos_w.dtype,
            )
            setattr(env, mass_cache_name, body_mass)
        target_com_w = (body_com_pos_w * body_mass.unsqueeze(-1)).sum(dim=1) / body_mass.sum(
            dim=1, keepdim=True
        )
        target_com_vel_w = (body_com_vel_w * body_mass.unsqueeze(-1)).sum(dim=1) / body_mass.sum(
            dim=1, keepdim=True
        )

    left_ids, _ = robot.find_bodies(left_wheel_body)
    right_ids, _ = robot.find_bodies(right_wheel_body)
    left_pos_w = robot.data.body_pos_w[:, left_ids[0], :]
    right_pos_w = robot.data.body_pos_w[:, right_ids[0], :]

    wheel_mid_w = 0.5 * (left_pos_w + right_pos_w)
    wheel_mid_xy = wheel_mid_w[:, :2]
    axle_xy = right_pos_w[:, :2] - left_pos_w[:, :2]
    axle_xy = axle_xy / torch.clamp(
        torch.linalg.vector_norm(axle_xy, dim=1, keepdim=True), min=1.0e-6
    )

    com_height = torch.clamp(
        target_com_w[:, 2] - (wheel_mid_w[:, 2] - wheel_radius),
        min=minimum_com_height,
    )
    natural_frequency = torch.sqrt(gravity_magnitude / com_height)
    raw_capture_offset = target_com_vel_w[:, :2] / natural_frequency.unsqueeze(-1)
    capture_offset = max_capture_offset * torch.tanh(raw_capture_offset / max_capture_offset)
    capture_point_xy = target_com_w[:, :2] + capture_offset

    delta_xy = capture_point_xy - wheel_mid_xy
    along_axle = torch.sum(delta_xy * axle_xy, dim=1, keepdim=True)
    perpendicular_error = delta_xy - along_axle * axle_xy
    return torch.sum(torch.square(perpendicular_error), dim=1) / (error_scale**2)


# -- rewards: skills -------------------------------------------------------------------------------
def leg_reference_tracking(env: ManagerBasedRLEnv, command_name: str = "climb", std: float = 0.25, ref_style: str = "v1") -> torch.Tensor:
    """While a side's reference is running: exp(-|q - q_ref|^2 / std^2) over that leg's two joints."""
    term = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    if not hasattr(env, "_climb_leg_ids"):
        env._climb_leg_ids = robot.find_joints(["joint_thigh_L", "joint_calf_L", "joint_thigh_R", "joint_calf_R"], preserve_order=True)[0]
    q = robot.data.joint_pos[:, env._climb_leg_ids] - robot.data.default_joint_pos[:, env._climb_leg_ids]
    err = (q - reference_offsets(term.phase, ref_style)).square().reshape(-1, 2, 2).sum(-1)
    active = (term.phase < REF_T_END).float()
    return (active * torch.exp(-err / std**2)).sum(dim=1)


def hop_flight_rise(env: ManagerBasedRLEnv, command_name: str = "climb", sensor_name: str = "height_scanner",
                    min_clearance: float = 0.005, max_rise: float = 0.04) -> torch.Tensor:
    """During a hop: root height above the standing height, paid only while both tires
    are off the ground.  [0, 1] at ``max_rise``."""
    term = env.command_manager.get_term(command_name)
    dx, dy, hit_z, wheel_z = _wheel_scan(env, sensor_name)
    ground = _ground_under(dx, dy, hit_z)
    airborne = ((wheel_z - WHEEL_RADIUS_M - ground) > min_clearance).all(dim=1)
    rise = env.scene["robot"].data.root_pos_w[:, 2] - ground.mean(dim=1) - ROOT_HEIGHT_M
    return (is_hop(term.phase) & airborne).float() * rise.clamp(0.0, max_rise) / max_rise


def charge_tracking(env: ManagerBasedRLEnv, command_name: str = "charge", std: float = 0.25) -> torch.Tensor:
    """While crouching / standing back up: per leg exp(-|q - q_ref|^2 / std^2), summed over both legs."""
    term = env.command_manager.get_term(command_name)
    robot = env.scene["robot"]
    if not hasattr(env, "_climb_leg_ids"):
        env._climb_leg_ids = robot.find_joints(["joint_thigh_L", "joint_calf_L", "joint_thigh_R", "joint_calf_R"], preserve_order=True)[0]
    q = robot.data.joint_pos[:, env._climb_leg_ids] - robot.data.default_joint_pos[:, env._climb_leg_ids]
    err = (q - charge_offsets(term)).square().reshape(-1, 2, 2).sum(-1)
    return term.active.float() * torch.exp(-err / std**2).sum(dim=1)


def charge_flight_rise(env: ManagerBasedRLEnv, command_name: str = "charge", sensor_name: str = "height_scanner",
                       min_clearance: float = 0.005, max_rise: float = 0.08) -> torch.Tensor:
    """After a release: root height above standing while both tires are off the ground, [0, 1] at ``max_rise``."""
    term = env.command_manager.get_term(command_name)
    dx, dy, hit_z, wheel_z = _wheel_scan(env, sensor_name)
    ground = _ground_under(dx, dy, hit_z)
    airborne = ((wheel_z - WHEEL_RADIUS_M - ground) > min_clearance).all(dim=1)
    rise = env.scene["robot"].data.root_pos_w[:, 2] - ground.mean(dim=1) - ROOT_HEIGHT_M
    flying = term.phase < 0.4
    return (flying & airborne).float() * rise.clamp(0.0, max_rise) / max_rise


# -- rewards: posture costs, off / relaxed while a button is (recently) pressed ---------------------------
def _free(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return 1.0 - env.command_manager.get_term(command_name).recently_pressed


def _relaxed(env: ManagerBasedRLEnv, command_name: str, keep: float) -> torch.Tensor:
    """1 normally, ``keep`` while a trigger is (recently) pressed."""
    return 1.0 - (1.0 - keep) * env.command_manager.get_term(command_name).recently_pressed


def mirror_leg_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Left/right thigh and calf position asymmetry."""
    robot: Articulation = env.scene["robot"]
    joint_ids, _ = robot.find_joints(["joint_thigh_L", "joint_thigh_R", "joint_calf_L", "joint_calf_R"], preserve_order=True)
    joint_pos = robot.data.joint_pos[:, joint_ids]
    return 0.5 * ((joint_pos[:, 0] - joint_pos[:, 1]).square() + (joint_pos[:, 2] - joint_pos[:, 3]).square())


def mirror_leg_l2_gated(env: ManagerBasedRLEnv, command_name: str = "climb") -> torch.Tensor:
    return mirror_leg_l2(env) * _free(env, command_name)


def joint_deviation_l1_gated(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "climb") -> torch.Tensor:
    return mdp.joint_deviation_l1(env, asset_cfg) * _free(env, command_name)


def lin_vel_z_l2_gated(env: ManagerBasedRLEnv, command_name: str = "climb") -> torch.Tensor:
    return mdp.lin_vel_z_l2(env) * _free(env, command_name)


def flat_orientation_l2_gated(env: ManagerBasedRLEnv, command_name: str = "climb") -> torch.Tensor:
    return mdp.flat_orientation_l2(env) * _free(env, command_name)


def ang_vel_xy_l2_gated(env: ManagerBasedRLEnv, command_name: str = "climb") -> torch.Tensor:
    return mdp.ang_vel_xy_l2(env) * _free(env, command_name)


def joint_acc_l2_relaxed(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "climb", keep: float = 0.1) -> torch.Tensor:
    return mdp.joint_acc_l2(env, asset_cfg) * _relaxed(env, command_name, keep)


def joint_torques_l2_relaxed(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str = "climb", keep: float = 0.1) -> torch.Tensor:
    return mdp.joint_torques_l2(env, asset_cfg) * _relaxed(env, command_name, keep)


def action_rate_l2_relaxed(env: ManagerBasedRLEnv, command_name: str = "climb", keep: float = 0.1) -> torch.Tensor:
    return mdp.action_rate_l2(env) * _relaxed(env, command_name, keep)


# -- termination -------------------------------------------------------------------------------------
def bad_orientation_gated(env: ManagerBasedRLEnv, limit_angle: float, limit_angle_lift: float, command_name: str = "climb") -> torch.Tensor:
    """Tilt failure at ``limit_angle``, or ``limit_angle_lift`` while a button is (recently) pressed."""
    pressed = env.command_manager.get_term(command_name).recently_pressed > 0.0
    limit = torch.where(pressed, torch.full_like(pressed, limit_angle_lift, dtype=torch.float), torch.full_like(pressed, limit_angle, dtype=torch.float))
    g = env.scene["robot"].data.projected_gravity_b
    return torch.acos((-g[:, 2]).clamp(-1.0, 1.0)) > limit


# -- event ---------------------------------------------------------------------------------------------
def push_body_forward(env: ManagerBasedEnv, env_ids: torch.Tensor, speed_range: tuple[float, float] = (-0.8, 0.8)):
    """Velocity kick along the robot's own forward axis."""
    robot = env.scene["robot"]
    vel = robot.data.root_vel_w[env_ids].clone()
    yaw = _yaw_w(robot)[env_ids]
    v = torch.empty(len(env_ids), device=vel.device).uniform_(*speed_range)
    vel[:, 0] += v * torch.cos(yaw)
    vel[:, 1] += v * torch.sin(yaw)
    robot.write_root_velocity_to_sim(vel, env_ids=env_ids)
