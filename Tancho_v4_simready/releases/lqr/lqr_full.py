#!/usr/bin/env python3
"""LQR v2: designed on the linearised MuJoCo model, leg-servo compliance included.

Why: in the RL environment the legs are held by a soft PD (Kp 20 N m/rad, Kd 0.2), not
locked as in the simplified LQR model.  A rigid-leg LQR with the simplified-model weights excites the
body-on-legs mode (~10 Hz) and falls in 0.15 s.  So:

1. equilibrium: the robot balanced at the default leg pose (settled with a low-gain 6-state LQR);
2. A, B: mjd_transitionFD of the full model (1 ms, legs as position servos = the same PD),
   24 tangent states; the five that do not change the dynamics (base x, y, yaw, two wheel
   angles) are removed and replaced by two integrators, wheel odometry x and yaw psi;
3. Q = C' W C on six outputs [x, xdot, theta, thetadot, psi, psidot] (Bryson
   scales) + a small regularisation on every other state; R = Bryson on 0.45 N m;
   discrete Riccati at the control period (ZOH).
The controller is u = u_eq - K (s - s_ref) with s from the simulator state (as the simplified model's
LQR) - plus, in the noise condition, the RL training sensor noise on the IMU / encoder parts.

    python lqr_full.py --scales 0.5,0.5,0.05,0.5,0.2,0.5 --r-scale 1 --out gains_full.json
"""
from __future__ import annotations

import argparse
import json
import math

import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are

from tancho_mj import DEFAULT, DT, LEGS, WHEEL_R, WHEEL_TAU, WHEELS, Robot, quat_to_mat, yaw_of

POS_KEEP = [2, 3, 4, 6, 7, 9, 10]          # z, roll, pitch, thigh_L, calf_L, thigh_R, calf_R
VEL = list(range(12))
NPOS = len(POS_KEEP)
NS = NPOS + 12 + 2                          # + x_odo, psi
I_X, I_PSI = NS - 2, NS - 1
W_HALF = 0.1155


def equilibrium(settle_s=4.0):
    from lqr_design import design
    from suite import LQRController
    g = design(r_scale=100.0)
    r = Robot("torque", leg_servo=True)
    m, d = r.model, r.data
    r.reset(r.balance)
    c = LQRController(r, g, False, None, 0.0)
    us = []
    for k in range(int(settle_s / DT)):
        u = c(DT, (0.0, 0.0))
        d.ctrl[0:4] = [DEFAULT[j] for j in LEGS]
        d.ctrl[4:6] = u
        mujoco.mj_step(m, d)
        if k > int((settle_s - 0.5) / DT):
            us.append(u.copy())
    return r, d.qpos.copy(), np.mean(us, 0)


def linearize():
    r, qeq, ueq = equilibrium()
    m, d = r.model, r.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = qeq
    d.qvel[:] = 0
    d.ctrl[0:4] = [DEFAULT[j] for j in LEGS]
    d.ctrl[4:6] = ueq
    mujoco.mj_forward(m, d)
    nx = 2 * m.nv
    A = np.zeros((nx, nx)); B = np.zeros((nx, m.nu))
    mujoco.mjd_transitionFD(m, d, 1e-6, True, A, B, None, None)
    keep = POS_KEEP + [12 + i for i in VEL]
    Ar = np.zeros((NS, NS)); Br = np.zeros((NS, 2))
    Ar[:NS - 2, :NS - 2] = A[np.ix_(keep, keep)]
    Br[:NS - 2] = B[keep][:, 4:6]
    c_xd = xdot_row()
    Ar[I_X, :] = 0; Ar[I_X, I_X] = 1.0; Ar[I_X, :NS - 2] += DT * c_xd[:NS - 2]
    Ar[I_PSI, I_PSI] = 1.0; Ar[I_PSI, NPOS + 5] += DT
    removed = [0, 1, 5, 8, 11]
    leak = float(np.abs(A[np.ix_(keep, removed)]).max())
    return dict(A=Ar, B=Br, qeq=qeq, ueq=ueq, leak=leak, balance=r.balance)


def xdot_row():
    c = np.zeros(NS)
    c[NPOS + 8] = c[NPOS + 11] = 0.5 * WHEEL_R   # wheel joint speeds
    c[NPOS + 4] = WHEEL_R                          # + body pitch rate (absolute wheel angle)
    return c


def output_matrix():
    C = np.zeros((6, NS))
    C[0, I_X] = 1.0
    C[1] = xdot_row()
    C[2, 2] = 1.0              # pitch (tangent rotation about local y)
    C[3, NPOS + 4] = 1.0
    C[4, I_PSI] = 1.0
    C[5, NPOS + 5] = 1.0
    return C


def design(scales=(0.5, 0.5, 0.05, 0.5, 0.2, 0.5), r_scale=1.0, reg=1e-2, period_ms=1, lin=None):
    lin = lin or linearize()
    A, B = lin["A"], lin["B"]
    if period_ms > 1:
        A = np.linalg.matrix_power(lin["A"], period_ms)
        B = sum(np.linalg.matrix_power(lin["A"], i) for i in range(period_ms)) @ lin["B"]
    C = output_matrix()
    Wy = np.diag([1.0 / s ** 2 for s in scales])
    T = DT * period_ms
    Q = C.T @ Wy @ C + reg * np.eye(NS)
    Rm = np.diag([1.0 / WHEEL_TAU ** 2] * 2) * r_scale
    P = solve_discrete_are(A, B, Q * T, Rm * T)
    K = np.linalg.solve(Rm * T + B.T @ P @ B, B.T @ P @ A)
    rho = float(np.abs(np.linalg.eigvals(A - B @ K)).max())
    return dict(type="full", K=K.tolist(), A1=lin["A"].tolist(), B1=lin["B"].tolist(), qeq=lin["qeq"].tolist(), ueq=lin["ueq"].tolist(), scales=list(scales), r_scale=r_scale,
                reg=reg, period_ms=period_ms, closed_loop_max_abs_eig=rho, open_loop_max_abs_eig=float(np.abs(np.linalg.eigvals(A)).max()),
                leak=lin["leak"])


def yaw_quat(a):
    return np.array([math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)])


class FullLQRController:
    def __init__(self, rob: Robot, gains: dict, noise: bool, rng, cf_tau: float = 0.0, delay_ms: int = 0):
        self.r, self.K = rob, np.array(gains["K"])
        # known actuation delay: predict the state delay_ms ahead with the 1 ms linear model
        # and the commands already sent but not yet applied (predictor / Smith-style)
        self.delay = delay_ms
        self.A1, self.B1 = (np.array(gains["A1"]), np.array(gains["B1"])) if delay_ms else (None, None)
        self.sent = []
        self.qeq, self.ueq = np.array(gains["qeq"]), np.array(gains["ueq"])
        self.psi_eq = yaw_of(self.qeq[3:7])
        self.noise, self.rng = noise, rng
        self.x_ref = self.psi_ref = 0.0
        self.x0 = None
        self.psi_est = None
        self.cf_tau = cf_tau
        self.rp_est = None
        self.dq = np.zeros(rob.model.nv)
        ex = gains.get("extra", {})
        self.acc = ex.get("cmd_accel", 0.0)        # m/s^2 limit on the forward speed reference (0 = step)
        self.yacc = ex.get("cmd_yaw_accel", 0.0)   # rad/s^2 limit on the yaw-rate reference
        self.xclamp = ex.get("x_err_clamp", 0.0)   # |x - x_ref| clamp (m), 0 = none
        self.cmd_f = np.zeros(2)

    def shape(self, period, cmd):
        c = np.array(cmd, float)
        for i, lim in ((0, self.acc), (1, self.yacc)):
            if lim > 0:
                c[i] = self.cmd_f[i] + np.clip(c[i] - self.cmd_f[i], -lim * period, lim * period)
        self.cmd_f = c
        return (float(c[0]), float(c[1]))

    def state(self, period, cmd):
        r = self.r
        m, d = r.model, r.data
        psi = yaw_of(d.qpos[3:7])
        qref = self.qeq.copy()
        qref[0:2] = d.qpos[0:2]
        qn = np.zeros(4)
        mujoco.mju_mulQuat(qn, yaw_quat(psi - self.psi_eq), self.qeq[3:7])
        qref[3:7] = qn
        mujoco.mj_differentiatePos(m, self.dq, 1.0, qref, d.qpos)
        dq = self.dq.copy()
        v = d.qvel.copy()
        c, s = math.cos(-(psi - self.psi_eq)), math.sin(-(psi - self.psi_eq))
        v[0:2] = [c * v[0] - s * v[1], s * v[0] + c * v[1]]
        if self.noise:
            u = self.rng.uniform
            dq[3:5] += u(-0.02, 0.02, 2)
            v[3:6] += u(-0.05, 0.05, 3)
            for i in (8, 11):
                v[i] += u(-0.2, 0.2)
            for i in (6, 7, 9, 10):
                dq[i] += u(-0.01, 0.01); v[i] += u(-0.2, 0.2)
            if self.cf_tau > 0:
                if self.rp_est is None:
                    self.rp_est = dq[3:5].copy()
                a = self.cf_tau / (self.cf_tau + period)
                self.rp_est = a * (self.rp_est + v[3:5] * period) + (1 - a) * dq[3:5]
                dq[3:5] = self.rp_est
            self.psi_est = psi if self.psi_est is None else self.psi_est + float((quat_to_mat(d.qpos[3:7]) @ v[3:6])[2]) * period
            psi_m = self.psi_est
        else:
            psi_m = psi
        qw = np.array([d.qpos[r.qadr[j]] for j in WHEELS])
        x = WHEEL_R * (qw.mean() + dq[4])
        if self.x0 is None:
            self.x0 = x
        self.x_ref += cmd[0] * period
        self.psi_ref += cmd[1] * period
        vref = np.zeros(12)
        vref[0], vref[5] = cmd[0], cmd[1]
        vref[8] = (cmd[0] - W_HALF * cmd[1]) / WHEEL_R
        vref[11] = (cmd[0] + W_HALF * cmd[1]) / WHEEL_R
        s_ = np.zeros(NS)
        s_[:NPOS] = dq[POS_KEEP]
        s_[NPOS:NPOS + 12] = v - vref
        ex = x - self.x0 - self.x_ref
        if self.xclamp > 0 and abs(ex) > self.xclamp:
            # keep the reference within reach (no catch-up sprint after a lag or a big push)
            self.x_ref += ex - math.copysign(self.xclamp, ex)
            ex = math.copysign(self.xclamp, ex)
        s_[I_X] = ex
        e = psi_m - self.psi_ref
        s_[I_PSI] = (e + math.pi) % (2 * math.pi) - math.pi
        return s_

    def __call__(self, period, cmd):
        cmd = self.shape(period, cmd)
        s_ = self.state(period, cmd)
        if self.delay:
            for u in self.sent[-self.delay:]:
                s_ = self.A1 @ s_ + self.B1 @ (u - self.ueq)
                # the reference keeps moving during the delay
                s_[I_X] -= cmd[0] * DT
                s_[I_PSI] -= cmd[1] * DT
        u = np.clip(self.ueq - self.K @ s_, -WHEEL_TAU, WHEEL_TAU)
        if self.delay:
            self.sent.extend([u] * max(1, int(round(period / DT))))
            self.sent = self.sent[-self.delay:]
        return u


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="0.5,0.5,0.05,0.5,0.2,0.5")
    ap.add_argument("--r-scale", type=float, default=1.0)
    ap.add_argument("--reg", type=float, default=1e-2)
    ap.add_argument("--period-ms", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = design(tuple(float(x) for x in a.scales.split(",")), a.r_scale, a.reg, a.period_ms)
    json.dump(g, open(a.out, "w"), indent=1)
    print("closed-loop max |eig|", g["closed_loop_max_abs_eig"], "open", g["open_loop_max_abs_eig"], "leak", g["leak"], "ueq", g["ueq"])
    K = np.array(g["K"])
    names = ["z", "roll", "pitch", "thL", "caL", "thR", "caR"] + [f"v{i}" for i in range(12)] + ["x", "psi"]
    for i in range(2):
        print(" ".join(f"{n}:{k:+.3f}" for n, k in zip(names, K[i])))
