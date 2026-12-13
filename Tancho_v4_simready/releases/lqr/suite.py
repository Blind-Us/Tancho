#!/usr/bin/env python3
"""Test suite in MuJoCo, same harness for the LQR and the V4 RL policy.

Cases:
  pitch   initial pitch = balance + {-10,-7,-5,-3,-1,0,1,3,5,7,10} deg, zero command
  cmd     vx 0.3 m/s on [1,5) s; yaw 1.0 rad/s on [1,4) s; 0.2 m/s + 0.5 rad/s on [1,5) s
  push    50 ms horizontal force on the base COM along the heading at t = 2 s, 0-100 N
  rate    +5 / +10 deg initial pitch, controller output held (zero-order hold) for N updates
  stand60 60 s zero command
  vpush   20 s zero command, +0.5 m/s base velocity added at t = 10 s
Failure: |pitch - balance| >= 15 deg, or a non-tire geom touching the floor.
Recovery: the pitch stays within +/-1 deg of the controller's own steady pitch (push0N, 8-10 s).

    python suite.py --controller lqr --gains gains.json --out runs/lqr_nominal
    python suite.py --controller rl --out runs/rl_nominal
    python suite.py --controller lqr --gains gains.json --noise --latency-ms 20 --out runs/lqr_nl
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import statistics as st
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from tancho_mj import DEFAULT, DT, LEGS, RELEASE, WHEEL_R, WHEEL_TAU, WHEELS, Robot, pitch_of, quat_to_mat, yaw_of

FORCES = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 34, 36, 38, 39, 40, 42, 45, 50, 55, 60, 65, 70, 80, 90, 100]
PUSH_T, PULSE = 2.0, 0.05
LOG_DT = 0.01


def make_cases(controller: str, rate_holds=None, lqr_period_ms: int = 1):
    C = [dict(kind="pitch", name=f"pitch{o:+d}", pitch=o, T=10.0) for o in (-10, -7, -5, -3, -1, 0, 1, 3, 5, 7, 10)]
    C += [dict(kind="cmd", name="vx0.3", vx=0.3, wz=0.0, t0=1.0, t1=5.0, T=8.0),
          dict(kind="cmd", name="yaw1.0", vx=0.0, wz=1.0, t0=1.0, t1=4.0, T=8.0),
          dict(kind="cmd", name="vx0.2_yaw0.5", vx=0.2, wz=0.5, t0=1.0, t1=5.0, T=8.0)]
    C += [dict(kind="push", name=f"push{f}N", force=float(f), T=10.0) for f in FORCES]
    if rate_holds is None:
        # LQR: hold the torque N ms (1000 ... 50 Hz); RL: hold the action N policy steps (50 ... 10 Hz)
        rate_holds = [1, 2, 3, 4, 5, 6, 7, 8, 10, 20] if controller == "lqr" else [1, 2, 3, 4, 5]
    base = 1000.0 / lqr_period_ms if controller == "lqr" else 50.0
    for p in (5, 10):
        for h in rate_holds:
            C.append(dict(kind="rate", name=f"rate{base / h:.1f}Hz_p{p}", pitch=p, hold=h, T=10.0))
    C += [dict(kind="stand", name="stand60", T=60.0), dict(kind="vpush", name="vpush0.5", T=20.0)]
    return C


# ---------------------------------------------------------------------------------------
class LQRController:
    """u = -K (s - s_ref), s = [x, xdot, theta, thetadot, psi, psidot] from wheel odometry + IMU."""

    def __init__(self, rob: Robot, gains: dict, noise: bool, rng, cf_tau: float):
        self.r, self.K = rob, np.array(gains["K"])
        self.noise, self.rng, self.cf_tau = noise, rng, cf_tau
        self.x_ref = self.psi_ref = 0.0
        self.th_est = None
        self.psi_est = None
        self.x0 = None
        self.extra = gains.get("extra", {})
        self.ki = float(self.extra.get("ki_x", 0.0))
        self.xi = 0.0

    def measure(self, period):
        d, r = self.r.data, self.r
        Rm = quat_to_mat(d.qpos[3:7])
        g_b = Rm.T @ np.array([0.0, 0.0, -1.0])
        w_b = d.qvel[3:6].copy()
        qd = np.array([d.qvel[r.vadr[j]] for j in WHEELS])
        if self.noise:
            # the RL training sensor noise, uniform: gravity 0.02, gyro 0.05 rad/s, wheel speed 0.2 rad/s
            g_b = g_b + self.rng.uniform(-0.02, 0.02, 3)
            w_b = w_b + self.rng.uniform(-0.05, 0.05, 3)
            qd = qd + self.rng.uniform(-0.2, 0.2, 2)
        w_w = Rm @ w_b
        # pitch from the gravity direction in the body frame: + nose down
        th_acc = math.asin(max(-1.0, min(1.0, g_b[0] / max(1e-9, np.linalg.norm(g_b)))))
        thd = float(w_w[1])
        if self.cf_tau > 0:
            if self.th_est is None:
                self.th_est = th_acc
            a = self.cf_tau / (self.cf_tau + period)
            self.th_est = a * (self.th_est + thd * period) + (1 - a) * th_acc
            th = self.th_est
        else:
            th = th_acc
        if self.noise:
            self.psi_est = (yaw_of(d.qpos[3:7]) if self.psi_est is None else self.psi_est + float(w_w[2]) * period)
            psi = self.psi_est
        else:
            psi = yaw_of(d.qpos[3:7])
        q = np.array([d.qpos[r.qadr[j]] for j in WHEELS])
        x = WHEEL_R * (q.mean() + th)
        if self.x0 is None:
            self.x0 = x
        xd = WHEEL_R * (qd.mean() + thd)
        return np.array([x - self.x0, xd, th - r.balance, thd, psi, float(w_w[2])])

    def __call__(self, period, cmd):
        s = self.measure(period)
        self.x_ref += cmd[0] * period
        self.psi_ref += cmd[1] * period
        ref = np.array([self.x_ref, cmd[0], 0.0, 0.0, self.psi_ref, cmd[1]])
        e = s - ref
        e[4] = (e[4] + math.pi) % (2 * math.pi) - math.pi
        u = -self.K @ e
        if self.ki:
            self.xi = float(np.clip(self.xi + e[0] * period, -0.2, 0.2))
            u = u - self.ki * self.xi
        return np.clip(u, -WHEEL_TAU, WHEEL_TAU)


class RLController:
    """The V4 policy with the exact observation of ../tancho_v4/evaluate_stand_mujoco.py (no buttons pressed)."""
    LEG_SCALE, WHEEL_SCALE = 0.6, 52.3598776
    RX_T = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)

    def __init__(self, rob: Robot, policy, noise: bool, rng):
        self.r, self.policy, self.noise, self.rng = rob, policy, noise, rng
        self.last = np.zeros(6, np.float32)
        self.hold_q = np.zeros(2)
        N = np.zeros(34, np.float32)
        N[0:3], N[3:6], N[9:11], N[17:21], N[21:25] = 0.02, 0.05 * 0.25, 0.2 * 0.05, 0.01, 0.2 * 0.05
        self.NOISE = N

    def obs(self, cmd):
        d, r = self.r.data, self.r
        R = quat_to_mat(d.qpos[3:7])
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        w_b = d.qvel[3:6].copy()
        o = [self.RX_T @ g_b, 0.25 * (self.RX_T @ w_b), np.array([cmd[0], 0.0, cmd[1]])]
        o.append(0.05 * np.array([d.qvel[r.vadr[j]] for j in WHEELS]))
        o.append(self.last)
        o.append(np.array([d.qpos[r.qadr[j]] - DEFAULT[j] for j in LEGS]))
        o.append(0.05 * np.array([d.qvel[r.vadr[j]] for j in LEGS]))
        o.append(np.zeros(2))  # LT / RT not held
        o.append(np.ones(2))   # lift phase saturated (no press)
        qw = np.array([d.qpos[r.qadr[j]] for j in WHEELS])
        if abs(cmd[0]) > 0.05 or abs(cmd[1]) > 0.05:
            self.hold_q[:] = qw
        o.append(2.0 * np.clip(WHEEL_R * (qw - self.hold_q), -0.5, 0.5))
        o.append(np.array([0.0, 0.0, 1.0]))  # crouch: not held, level 0, phase saturated
        o = np.concatenate(o).astype(np.float32)
        if self.noise:
            o = o + self.rng.uniform(-self.NOISE, self.NOISE).astype(np.float32)
        return o

    def __call__(self, cmd):
        import torch
        with torch.no_grad():
            a = self.policy(torch.from_numpy(self.obs(cmd)).unsqueeze(0))[0].numpy()
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        self.last = a
        legs = {j: DEFAULT[j] + self.LEG_SCALE * a[i] for i, j in enumerate(LEGS)}
        wheels = self.WHEEL_SCALE * a[4:6]
        return legs, wheels


# ---------------------------------------------------------------------------------------
def run_case(job):
    case, cfg = job
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(cfg["seed"])
    ctrl_kind = cfg["controller"]
    rob = Robot("torque" if ctrl_kind == "lqr" else "velocity")
    d, m = rob.data, rob.model
    rob.reset(rob.balance + math.radians(case.get("pitch", 0.0)))
    T = case["T"]
    hold = case.get("hold", 1)
    lat = int(round(cfg["latency_ms"] / (DT * 1000)))
    if ctrl_kind == "lqr":
        if cfg["gains"].get("type") == "full":
            from lqr_full import FullLQRController
            ctrl = FullLQRController(rob, cfg["gains"], cfg["noise"], rng, cfg["cf_tau"],
                                     cfg["latency_ms"] if cfg.get("predict", True) else 0)
        else:
            ctrl = LQRController(rob, cfg["gains"], cfg["noise"], rng, cfg["cf_tau"])
        period = DT * cfg["lqr_period_ms"] * hold
        sub = cfg["lqr_period_ms"] * hold
    else:
        policy = torch.jit.load(str(cfg["checkpoint"]), map_location="cpu").eval()
        ctrl = RLController(rob, policy, cfg["noise"], rng)
        sub = 20  # 50 Hz policy
    xy0 = d.qpos[0:2].copy()
    fwd0 = quat_to_mat(d.qpos[3:7])[:, 0].copy(); fwd0[2] = 0; fwd0 /= np.linalg.norm(fwd0)
    rows = []
    failed_at = contact_at = None
    nsteps = int(round(T / DT))
    log_every = int(round(LOG_DT / DT))
    buf = collections.deque()  # LQR latency buffer of torque commands
    u_cmd = np.zeros(2)
    leg_t, wheel_t = dict(DEFAULT), np.zeros(2)
    prev_leg_t, prev_wheel_t = dict(DEFAULT), np.zeros(2)
    k_policy = 0
    fwd_push = None
    for k in range(nsteps):
        t = k * DT
        cmd = (0.0, 0.0)
        if case["kind"] == "cmd" and case["t0"] <= t < case["t1"]:
            cmd = (case["vx"], case["wz"])
        # disturbances
        d.xfrc_applied[rob.root_b, :] = 0.0
        if case["kind"] == "push" and PUSH_T <= t < PUSH_T + PULSE - 1e-9 and case["force"] > 0:
            if fwd_push is None:
                fwd_push = quat_to_mat(d.qpos[3:7])[:, 0].copy(); fwd_push[2] = 0; fwd_push /= np.linalg.norm(fwd_push)
            d.xfrc_applied[rob.root_b, 0:3] = case["force"] * fwd_push
        if case["kind"] == "vpush" and k == int(round(10.0 / DT)):
            f = quat_to_mat(d.qpos[3:7])[:, 0].copy(); f[2] = 0; f /= np.linalg.norm(f)
            d.qvel[0:2] += 0.5 * f[:2]
        # controller
        if ctrl_kind == "lqr":
            if k % sub == 0:
                u_cmd = ctrl(period, cmd)
            buf.append(u_cmd.copy())
            u = buf.popleft() if len(buf) > lat else np.zeros(2)
            legs = rob.leg_torques()
            d.ctrl[0:4] = legs
            d.ctrl[4:6] = u
        else:
            if k % sub == 0:
                prev_leg_t, prev_wheel_t = leg_t, wheel_t
                if k_policy % hold == 0:
                    leg_t, wheel_t = ctrl(cmd)
                k_policy += 1
            # harness latency: the new targets take effect lat ms after each policy step
            lt, wt = (prev_leg_t, prev_wheel_t) if (lat > 0 and k >= sub and (k % sub) < lat) else (leg_t, wheel_t)
            for i, j in enumerate(LEGS):
                q, qd = d.qpos[rob.qadr[j]], d.qvel[rob.vadr[j]]
                tau = float(np.clip(20.0 * (lt[j] - q) - 0.2 * qd, -12.5, 12.5))
                if abs(qd) >= 12.5 and tau * qd > 0:
                    tau = 0.0
                d.ctrl[i] = tau
            d.ctrl[4:6] = wt
        mujoco.mj_step(m, d)
        tn = (k + 1) * DT
        pdev = math.degrees(rob.pitch() - rob.balance)
        if failed_at is None and abs(pdev) >= 15.0:
            failed_at = round(tn, 3)
        if contact_at is None and rob.bad_contact():
            contact_at = round(tn, 3)
            failed_at = failed_at if failed_at is not None else contact_at
        if (k + 1) % log_every == 0:
            Rm = quat_to_mat(d.qpos[3:7])
            dp = d.qpos[0:2] - xy0
            rows.append((case["name"], round(tn, 4), pdev, float(dp @ fwd0[:2]), float(np.linalg.norm(dp)),
                         float(d.actuator_force[4]), float(d.actuator_force[5]),
                         float((Rm.T @ d.qvel[0:3])[0]), float((Rm @ d.qvel[3:6])[2]), cmd[0], cmd[1]))
        if abs(pdev) > 60 or (contact_at is not None and tn > contact_at + 0.5):
            break
    return case["name"], rows, failed_at, contact_at


COLS = ["case", "time_s", "pitch_dev_deg", "x_m", "disp_m", "tau_L_Nm", "tau_R_Nm", "vx_body_m_s", "yaw_rate_rad_s", "cmd_vx", "cmd_wz"]


def summarize(out: Path):
    R = collections.defaultdict(list)
    for r in csv.DictReader(open(out / "timeseries.csv")):
        R[r["case"]].append({k: (float(v) if k != "case" else v) for k, v in r.items()})
    meta = json.load(open(out / "metadata.json"))
    arr = lambda c, k, T=None: np.array([r[k] for r in R[c] if T is None or r["time_s"] <= T + 1e-9])
    ref_rows = [r["pitch_dev_deg"] for r in R.get("push0N", []) if 8 <= r["time_s"] <= 10]
    REF = st.mean(ref_rows) if ref_rows else 0.0

    def rec(c, t0, T):
        if meta["failed_at"][c] is not None:
            return None
        t = arr(c, "time_s", T); p = arr(c, "pitch_dev_deg", T); msk = t >= t0; t, p = t[msk], p[msk]
        bad = np.where(np.abs(p - REF) > 1)[0]
        if not len(bad):
            return 0.0
        return None if bad[-1] == len(t) - 1 else round(float(t[bad[-1] + 1] - t0), 3)

    def summ(c, t0, T):
        t = arr(c, "time_s", T); msk = t >= t0; p = arr(c, "pitch_dev_deg", T)[msk]
        if not msk.any():  # fell before the disturbance
            return dict(case=c, fail=meta["failed_at"][c], contact=meta["contact_at"][c], max_dev=None, max_dev_from_ref=None, rec=None,
                        max_x=None, max_disp=None, peak_tau=None, sat1s=None)
        tau = np.maximum(np.abs(arr(c, "tau_L_Nm", T)), np.abs(arr(c, "tau_R_Nm", T)))[msk]
        w = t[msk] <= t0 + 1.0
        return dict(case=c, fail=meta["failed_at"][c], contact=meta["contact_at"][c], max_dev=float(np.abs(p).max()),
                    max_dev_from_ref=float(np.abs(p - REF).max()), rec=rec(c, t0, T), max_x=float(np.abs(arr(c, "x_m", T)).max()),
                    max_disp=float(arr(c, "disp_m", T).max()), peak_tau=float(tau.max()),
                    sat1s=float((tau[w] > 0.95 * WHEEL_TAU).mean() * 100) if w.any() else 0.0)

    S = {}
    for f in meta["cases"]:
        n = f["name"]
        if n not in R:
            continue
        if f["kind"] == "pitch":
            S[n] = summ(n, 0, 5.0)
        elif f["kind"] == "push":
            S[n] = summ(n, PUSH_T, 10.0)
        elif f["kind"] == "rate":
            S[n] = summ(n, 0, 10.0)
            if S[n]["fail"] is None:
                p = arr(n, "pitch_dev_deg", 10.0)[arr(n, "time_s", 10.0) >= 5]; S[n]["osc_pp_last5s"] = float(p.max() - p.min())
        elif f["kind"] == "cmd":
            S[n] = summ(n, 0, 8.0)
            t = arr(n, "time_s"); win = (t >= f["t0"] + 1.0) & (t < f["t1"])
            if not win.any():  # fell before the tracking window
                S[n].update(mean_vx=None, mean_wz=None, max_wz=None, total_yaw_rad=None, cmd=[f["vx"], f["wz"]], rms_vx_err=None, rms_wz_err=None)
                continue
            S[n]["mean_vx"] = float(arr(n, "vx_body_m_s")[win].mean()); S[n]["mean_wz"] = float(arr(n, "yaw_rate_rad_s")[win].mean())
            S[n]["max_wz"] = float(arr(n, "yaw_rate_rad_s").max())
            dt_ = np.diff(np.concatenate([[0.0], t]))
            S[n]["total_yaw_rad"] = float((arr(n, "yaw_rate_rad_s") * dt_).sum())
            S[n]["cmd"] = [f["vx"], f["wz"]]
            S[n]["rms_vx_err"] = float(np.sqrt(np.mean((arr(n, "vx_body_m_s")[win] - f["vx"]) ** 2)))
            S[n]["rms_wz_err"] = float(np.sqrt(np.mean((arr(n, "yaw_rate_rad_s")[win] - f["wz"]) ** 2)))
        elif f["kind"] in ("stand", "vpush"):
            t = arr(n, "time_s"); p = arr(n, "pitch_dev_deg"); dsp = arr(n, "disp_m")
            pre = t < (10.0 if f["kind"] == "vpush" else 1e9)
            p0 = p[0]
            spd = np.abs(np.gradient(arr(n, "x_m"), t))
            S[n] = dict(case=n, fail=meta["failed_at"][n], max_drift_pre=float(dsp[pre].max()), max_pitch_change_pre=float(np.abs(p[pre] - p0).max()),
                        end_pitch_change=float(abs(p[-1] - p0)), end_speed=float(np.mean(spd[-10:])), max_disp=float(dsp.max()),
                        end_disp=float(dsp[-1]))
            if f["kind"] == "vpush":
                post = t >= 10.0
                if not post.any():
                    S[n].update(post_max_pitch_change=None, post_recover_s=None)
                    continue
                S[n]["post_max_pitch_change"] = float(np.abs(p[post] - p0).max())
                bad = np.where((np.abs(p[post] - p0) > 2) | (spd[post] > 0.05))[0]
                S[n]["post_recover_s"] = None if (len(bad) and bad[-1] == post.sum() - 1) else (0.0 if not len(bad) else float(t[post][bad[-1] + 1] - 10.0))
    pushes = sorted((int(n[4:-1]), S[n]["fail"]) for n in S if n.startswith("push"))
    ok_up_to = 0
    for F, fail in pushes:
        if fail is not None:
            break
        ok_up_to = F
    out_d = dict(ref_pitch_dev_deg=REF, balance_pitch_deg=meta["balance_pitch_deg"], push_ok_up_to_N=ok_up_to,
                 first_push_fail_N=next((F for F, fail in pushes if fail is not None), None),
                 push_pass_all_N=[F for F, fail in pushes if fail is None], summary=S)
    rates = [(float(n[4:n.index("Hz")]), int(n.split("_p")[1]), S[n]["fail"]) for n in S if n.startswith("rate")]
    for p in (5, 10):
        okr = sorted([hz for hz, pp, f in rates if pp == p and f is None])
        out_d[f"rate_lowest_ok_hz_p{p}"] = okr[0] if okr else None
    json.dump(out_d, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    return out_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["lqr", "rl"], required=True)
    ap.add_argument("--gains", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=RELEASE / "policy.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--noise", action="store_true")
    ap.add_argument("--latency-ms", type=int, default=0)
    ap.add_argument("--cf-tau", type=float, default=0.0, help="LQR pitch complementary filter time constant (s); 0 = raw")
    ap.add_argument("--no-predict", action="store_true", help="LQR: ignore the known latency (no state predictor)")
    ap.add_argument("--lqr-period-ms", type=int, default=1)
    ap.add_argument("--only", default="", help="comma list of case-name prefixes")
    ap.add_argument("--workers", type=int, default=min(22, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    gains = json.load(open(a.gains)) if a.gains else None
    cases = make_cases(a.controller, lqr_period_ms=a.lqr_period_ms)
    if a.only:
        cases = [c for c in cases if any(c["name"].startswith(p) for p in a.only.split(","))]
    cfg = dict(controller=a.controller, gains=gains, checkpoint=str(a.checkpoint), noise=a.noise, latency_ms=a.latency_ms,
               cf_tau=a.cf_tau, lqr_period_ms=a.lqr_period_ms, seed=a.seed, predict=not a.no_predict)
    t0 = time.time()
    order = sorted(cases, key=lambda c: -c["T"])
    with Pool(a.workers) as pool:
        res = pool.map(run_case, [(c, cfg) for c in order], chunksize=1)
    a.out.mkdir(parents=True, exist_ok=True)
    by = {n: (rows, f, c) for n, rows, f, c in res}
    with open(a.out / "timeseries.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(COLS)
        for c in cases:
            for r in by[c["name"]][0]:
                w.writerow([r[0]] + [f"{v:.5f}" for v in r[1:]])
    rob = Robot("torque")
    meta = dict(controller=a.controller, gains=str(a.gains) if a.gains else None, checkpoint=cfg["checkpoint"] if a.controller == "rl" else None,
                noise=a.noise, latency_ms=a.latency_ms, cf_tau=a.cf_tau, lqr_period_ms=a.lqr_period_ms, predictor=not a.no_predict, engine=f"mujoco {mujoco.__version__}",
                balance_pitch_deg=math.degrees(rob.balance), cases=cases,
                failed_at={n: v[1] for n, v in by.items()}, contact_at={n: v[2] for n, v in by.items()}, wall_s=round(time.time() - t0, 1))
    if gains:
        meta["K"] = gains["K"]
    json.dump(meta, open(a.out / "metadata.json", "w"), indent=1)
    if any(c["name"] == "push0N" for c in cases):
        s = summarize(a.out)
        print(f"[{a.out.name}] push ok up to {s['push_ok_up_to_N']} N, first fail {s['first_push_fail_N']}; rate low p5 {s['rate_lowest_ok_hz_p5']} p10 {s['rate_lowest_ok_hz_p10']}; {meta['wall_s']} s")
        S = s["summary"]
        for n in ("pitch+10", "pitch-10", "vx0.3", "yaw1.0", "vx0.2_yaw0.5", "stand60", "vpush0.5"):
            if n in S:
                print(" ", n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S[n].items() if k not in ("case", "cmd")})
    else:
        print("failed:", {n: v[1] for n, v in by.items()})


if __name__ == "__main__":
    main()
