#!/usr/bin/env python3
"""Shared MuJoCo environment for the LQR vs RL comparison.

The robot model, floor, contact and motor laws are those of ``../tancho_v4/evaluate_stand_mujoco.py``
(the harness every MuJoCo number of the final RL policy came from):
  URDF with fixed links fused, free root, 1 ms implicitfast, tire/floor friction 0.64,
  noslip 10, contact solref 5 ms, no self collision.
  legs   tau = 20 (q* - q) - 0.2 qdot, |tau| <= 12.5 N m, 12.5 rad/s speed cap (explicit, 1 ms)
  wheels |tau| <= 0.45 N m
Only the wheel motor law differs, because the two controllers command different things:
  RL   velocity target, tau = Kd (qdot* - qdot), Kd 1 (DEPLOY.md, trained with it), MuJoCo velocity servo (implicit, as Isaac)
  LQR  torque, applied directly (MuJoCo motor), clipped to +/-0.45 N m
For the LQR the legs are held at the RL default pose (thigh -0.5, calf 0.87) by the same leg PD.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                 # Tancho_v4_simready
RELEASE = HERE.parent / "tancho_v4"     # V4 policy (policy.pt) compared against LQR
URDF = ROOT / "source/tancho_v4_lab/tancho_v4_lab/assets/robots/Tancho_v3/urdf/Tancho_v3.urdf"
ACT_JOINTS = ["joint_thigh_L", "joint_calf_L", "joint_thigh_R", "joint_calf_R", "joint_wheel_L", "joint_wheel_R"]
LEGS, WHEELS = ACT_JOINTS[:4], ACT_JOINTS[4:]
DEFAULT = {"joint_thigh_L": -0.5, "joint_calf_L": 0.87, "joint_thigh_R": -0.5, "joint_calf_R": 0.87}
KP, KD_LEG, LEG_TAU, LEG_VEL_LIMIT = 20.0, 0.2, 12.5, 12.5
WHEEL_TAU, WHEEL_R = 0.45, 0.03614
ROOT_Z = 0.2614 + 0.001
FRICTION = 0.64
DT = 0.001


def build_model(wheel_mode: str, wheel_kd: float = 1.0, leg_servo: bool = False) -> mujoco.MjModel:
    """wheel_mode 'velocity' (RL: implicit velocity servo) or 'torque' (LQR: motor)."""
    text = URDF.read_text()
    meshdir = next(m for m in (URDF.parent / "meshes", URDF.parent.parent / "meshes") if m.is_dir()).as_posix()
    text = re.sub(r"(<robot[^>]*>)", rf'\1<mujoco><compiler meshdir="{meshdir}" discardvisual="true" fusestatic="true" balanceinertia="true"/></mujoco>', text, count=1)
    text = text.replace('filename="meshes/', 'filename="')
    spec = mujoco.MjSpec.from_string(text)
    spec.option.timestep = DT
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.noslip_iterations = 10
    root = spec.worldbody.first_body()
    root.add_freejoint()
    root.pos = [0, 0, ROOT_Z]
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [50, 50, 0.1]
    for g in spec.geoms:
        g.friction = [FRICTION, 0.005, 0.0001]
        g.contype, g.conaffinity = 2, 1
        g.solref = [0.005, 1.0]
    floor.contype, floor.conaffinity = 1, 2
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    floor.rgba = [0.75, 0.78, 0.8, 1.0]
    for j in ACT_JOINTS:
        a = spec.add_actuator()
        a.target = j
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.ctrllimited = False
        a.forcelimited = True
        if j in LEGS and leg_servo:
            # linearisation only: the leg PD inside the model (position servo, same Kp / Kd)
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            a.gainprm[0] = KP
            a.biasprm[0:3] = [0.0, -KP, -KD_LEG]
            a.forcerange = [-LEG_TAU, LEG_TAU]
        elif j in LEGS:
            a.biastype = mujoco.mjtBias.mjBIAS_NONE
            a.gainprm[0] = 1.0
            a.forcerange = [-LEG_TAU, LEG_TAU]
        elif wheel_mode == "velocity":
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            a.gainprm[0] = wheel_kd
            a.biasprm[0:3] = [0.0, 0.0, -wheel_kd]
            a.forcerange = [-WHEEL_TAU, WHEEL_TAU]
        else:
            a.biastype = mujoco.mjtBias.mjBIAS_NONE
            a.gainprm[0] = 1.0
            a.forcerange = [-WHEEL_TAU, WHEEL_TAU]
    return spec.compile()


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def pitch_of(q):
    """Rotation about world y, + nose down (= leaning forward), rad."""
    w, x, y, z = q
    return math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Robot:
    """One simulated robot plus the bookkeeping both controllers need."""

    def __init__(self, wheel_mode: str, leg_servo: bool = False):
        self.model = build_model(wheel_mode, leg_servo=leg_servo)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ACT_JOINTS}
        self.qadr = {n: m.jnt_qposadr[i] for n, i in self.jid.items()}
        self.vadr = {n: m.jnt_dofadr[i] for n, i in self.jid.items()}
        self.wheel_b = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("wheel_L", "wheel_R")]
        self.root_b = 1
        self.floor_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.tire_g = {i for i in range(m.ngeom) if m.geom_bodyid[i] in self.wheel_b}
        self.reset(0.0)
        # balance pitch: whole-robot COM straight above the axle midpoint (default leg pose)
        d = self.data
        com = d.subtree_com[0]
        axle = self.axle()
        rel = com - axle
        fwd = quat_to_mat(d.qpos[3:7])[:, 0]
        self.balance = pitch_of(d.qpos[3:7]) - math.atan2(float(rel @ np.array([fwd[0], fwd[1], 0]) / max(1e-9, np.hypot(fwd[0], fwd[1]))), float(rel[2]))

    def axle(self):
        return 0.5 * (self.data.xanchor[self.jid["joint_wheel_L"]] + self.data.xanchor[self.jid["joint_wheel_R"]])

    def reset(self, pitch_rad: float):
        d, m = self.data, self.model
        mujoco.mj_resetData(m, d)
        for n, q in DEFAULT.items():
            d.qpos[self.qadr[n]] = q
        d.qpos[2] = ROOT_Z
        mujoco.mj_forward(m, d)
        if pitch_rad:
            # rotate the whole robot about the axle (tires stay on the floor)
            ax = self.axle().copy()
            h = pitch_rad / 2
            qy = np.array([math.cos(h), 0.0, math.sin(h), 0.0])
            qn = np.zeros(4)
            mujoco.mju_mulQuat(qn, qy, d.qpos[3:7].copy())
            Ry = quat_to_mat(qy)
            d.qpos[0:3] = ax + Ry @ (d.qpos[0:3] - ax)
            d.qpos[3:7] = qn
            mujoco.mj_forward(m, d)
        lowest = min(d.xpos[b][2] for b in self.wheel_b)
        d.qpos[2] += WHEEL_R - lowest + 0.0005
        mujoco.mj_forward(m, d)

    # -- measurements -------------------------------------------------------------------
    def pitch(self):
        return pitch_of(self.data.qpos[3:7])

    def bad_contact(self):
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g = c.geom2 if c.geom1 == self.floor_g else c.geom1 if c.geom2 == self.floor_g else None
            if g is not None and g not in self.tire_g and c.dist < 0:
                return True
        return False

    def leg_torques(self):
        d = self.data
        out = []
        for j in LEGS:
            q, qd = d.qpos[self.qadr[j]], d.qvel[self.vadr[j]]
            tau = float(np.clip(KP * (DEFAULT[j] + self.leg_off.get(j, 0.0) - q) - KD_LEG * qd, -LEG_TAU, LEG_TAU))
            if abs(qd) >= LEG_VEL_LIMIT and tau * qd > 0:
                tau = 0.0
            out.append(tau)
        return out

    leg_off: dict = {}
