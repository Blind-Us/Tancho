#!/usr/bin/env python3
"""LQR design for Tancho at the RL default leg pose (simplified rigid-body model).

1. Build the same MuJoCo model the RL policy is evaluated in; put the legs at the default
   pose (thigh -0.5, calf 0.87) and read the equivalent rigid-body parameters from it
   (body = everything except the two wheels).
2. Balance pitch: whole-robot COM straight above the axle midpoint.
3. Wheeled inverted pendulum + differential yaw, linearised at the balance:
     state s = [x, xdot, theta, thetadot, psi, psidot]   (theta relative to balance, + leaning forward)
     input u = [tau_L, tau_R]   (wheel joint torque; both wheel axes are +y, so + drives forward)
4. K from the continuous Riccati equation (or the discrete one for a given control period,
   with the torque held between updates = ZOH, which is what the simulator does).

    python lqr_design.py --scales 0.5,0.5,0.05,0.5,0.2,0.5 --out gains.json  # Bryson scales
"""
from __future__ import annotations

import argparse
import json
import math

import mujoco
import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are

from tancho_mj import DEFAULT, WHEEL_R, WHEEL_TAU, Robot, quat_to_mat

G = 9.81
DEFAULT_SCALES = (3.0, 0.6, 0.05, 0.5, 0.2, 0.5)  # acceptable deviation per state (Bryson)


def extract_params() -> dict:
    r = Robot("torque")
    m, d = r.model, r.data
    # rotate to the balance pitch first so "up" is the COM-over-axle direction
    r.reset(r.balance)
    axle = r.axle()
    wl, wr = r.wheel_b
    body_ids = [b for b in range(1, m.nbody) if b not in (wl, wr)]
    Mb = float(sum(m.body_mass[b] for b in body_ids))
    cb = sum(m.body_mass[b] * d.xipos[b] for b in body_ids) / Mb
    rel = cb - axle
    l = float(math.hypot(rel[0], rel[2]))
    Ib = 0.0
    Iz = 0.0
    for b in body_ids:
        Rm = d.ximat[b].reshape(3, 3)
        Iw = Rm @ np.diag(m.body_inertia[b]) @ Rm.T
        p = d.xipos[b]
        Ib += Iw[1, 1] + m.body_mass[b] * ((p[0] - cb[0]) ** 2 + (p[2] - cb[2]) ** 2)
        Iz += Iw[2, 2] + m.body_mass[b] * ((p[0] - axle[0]) ** 2 + (p[1] - axle[1]) ** 2)
    Rw = d.ximat[wl].reshape(3, 3)
    Iwm = Rw @ np.diag(m.body_inertia[wl]) @ Rw.T
    mw = float(m.body_mass[wl])
    W = float(abs(d.xanchor[r.jid["joint_wheel_L"]][1] - d.xanchor[r.jid["joint_wheel_R"]][1]) / 2)
    return dict(M_body=Mb, m_wheel=mw, l=l, I_pitch=float(Ib), I_wheel=float(Iwm[1, 1]), I_wheel_diam=float(Iwm[2, 2]),
                I_yaw_body=float(Iz), R=WHEEL_R, W=W, balance_rad=r.balance, total_mass=float(m.body_mass.sum()),
                com_ahead_of_axle_at_level_mm=float(-math.tan(r.balance) * l * 1000))


def linear_model(p: dict):
    Mb, mw, l, Ib, Iw, Iwd, Iz, R, W = (p[k] for k in ("M_body", "m_wheel", "l", "I_pitch", "I_wheel", "I_wheel_diam", "I_yaw_body", "R", "W"))
    M = np.array([[Mb + 2 * mw + 2 * Iw / R ** 2, Mb * l], [Mb * l, Ib + Mb * l ** 2]])
    Mi = np.linalg.inv(M)
    grav = Mi @ np.array([0.0, Mb * G * l])          # d[xdd, thdd]/d theta
    bin_ = Mi @ np.array([1.0 / R, -1.0])            # d[xdd, thdd]/d tau (per wheel)
    J = Iz + 2 * mw * W ** 2 + 2 * Iwd + 2 * Iw * W ** 2 / R ** 2
    A = np.zeros((6, 6)); B = np.zeros((6, 2))
    A[0, 1] = A[2, 3] = A[4, 5] = 1.0
    A[1, 2], A[3, 2] = grav
    B[1, :] = bin_[0]; B[3, :] = bin_[1]
    B[5, 0], B[5, 1] = -W / (R * J), W / (R * J)
    return A, B


def bryson(scales, tau=WHEEL_TAU):
    Q = np.diag([1.0 / s ** 2 for s in scales])
    Rm = np.diag([1.0 / tau ** 2] * 2)
    return Q, Rm


def zoh(A, B, T):
    n, mm = B.shape
    E = expm(np.block([[A, B], [np.zeros((mm, n + mm))]]) * T)
    return E[:n, :n], E[:n, n:]


def design(scales=DEFAULT_SCALES, r_scale=1.0, dt=None, params=None):
    p = params or extract_params()
    A, B = linear_model(p)
    Q, Rm = bryson(scales)
    Rm = Rm * r_scale
    if dt:
        Ad, Bd = zoh(A, B, dt)
        P = solve_discrete_are(Ad, Bd, Q * dt, Rm * dt)
        K = np.linalg.solve(Rm * dt + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        cl = np.abs(np.linalg.eigvals(Ad - Bd @ K))
    else:
        P = solve_continuous_are(A, B, Q, Rm)
        K = np.linalg.solve(Rm, B.T @ P)
        cl = np.linalg.eigvals(A - B @ K)
    return dict(params=p, A=A.tolist(), B=B.tolist(), K=K.tolist(), scales=list(scales), r_scale=r_scale, dt=dt,
                open_loop_poles=sorted(np.linalg.eigvals(A).real.tolist()),
                closed_loop=sorted([complex(c).real for c in cl]) if not dt else sorted(cl.tolist()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default=",".join(map(str, DEFAULT_SCALES)))
    ap.add_argument("--r-scale", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.0, help="discrete design for this control period (s); 0 = continuous")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = design(tuple(float(x) for x in a.scales.split(",")), a.r_scale, a.dt or None)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    p = res["params"]
    print(json.dumps({k: round(v, 6) for k, v in p.items()}, indent=1))
    print("balance %.3f deg" % math.degrees(p["balance_rad"]))
    print("A\n", np.round(np.array(res["A"]), 3)); print("B\n", np.round(np.array(res["B"]), 3))
    print("K\n", np.round(np.array(res["K"]), 4))
    print("open loop", np.round(res["open_loop_poles"], 3)); print("closed loop", np.round(res["closed_loop"], 3))
