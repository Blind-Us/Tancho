#!/usr/bin/env python3
"""Random search over the full-model LQR weights (Bryson scales, R scale, regularisation, extras).

Each candidate runs a subset of suite.py (pitch +/-10, push sweep, three commands, 60 s stand)
in the nominal and the noise + 20 ms condition, and is scored with the suite's metrics:

  score = push boundary (nominal) + push boundary (noise+latency)                 [N]
          - 5 * mean recovery time of +/-10 deg (s) - 1 * max displacement (cm)
          - 40 * RMS speed error (vx 0.3) - 20 * RMS yaw-rate error (yaw 1.0, mix)
          - 0.5 * 60 s drift with noise (cm)
          - 100 per failed pitch / command / stand case

    python tune.py --n 80 --out tune_runs
"""
import argparse
import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
ONLY = "pitch+10,pitch-10,push,vx,yaw,stand"


def lin_cached():
    f = HERE / "runs/_lin.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    from lqr_full import linearize
    lin = linearize()
    f.parent.mkdir(exist_ok=True)
    pickle.dump(lin, open(f, "wb"))
    return lin


NL_W = 1.0


def score_of(s_nom, s_nl):
    pen = 0.0
    for s in (s_nom, s_nl):
        for n, v in s["summary"].items():
            if not n.startswith("push") and v.get("fail") is not None:
                pen += 100
    S, Sn = s_nom["summary"], s_nl["summary"]
    rec = [S[c]["rec"] if S[c]["rec"] is not None else 5.0 for c in ("pitch+10", "pitch-10")]
    disp = max((S[c]["max_disp"] or 1.0) for c in ("pitch+10", "pitch-10")) * 100
    vx = S["vx0.3"].get("rms_vx_err") or 1.0
    wz = (S["yaw1.0"].get("rms_wz_err") or 1.0) + (S["vx0.2_yaw0.5"].get("rms_wz_err") or 1.0)
    drift = min(Sn["stand60"]["max_drift_pre"], 1.0) * 100
    sc = s_nom["push_ok_up_to_N"] + NL_W * s_nl["push_ok_up_to_N"] - 5 * np.mean(rec) - disp - 40 * vx - 20 * wz - 0.5 * drift - pen
    return float(sc), dict(push=s_nom["push_ok_up_to_N"], push_nl=s_nl["push_ok_up_to_N"], rec=rec, disp=disp, vx=vx, wz=wz, drift=drift, pen=pen)


def evaluate(gains, tag, out):
    gp = out / f"{tag}.json"
    json.dump(gains, open(gp, "w"))
    res = {}
    for cond, extra in (("nom", []), ("nl", ["--noise", "--cf-tau", "0.1", "--latency-ms", "20"])):
        d = out / f"{tag}_{cond}"
        subprocess.run([PY, str(HERE / "suite.py"), "--controller", "lqr", "--gains", str(gp), "--out", str(d), "--only", ONLY] + extra,
                       check=True, capture_output=True)
        res[cond] = json.load(open(d / "summary.json"))
        (d / "timeseries.csv").unlink()
    return score_of(res["nom"], res["nl"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", type=Path, default=HERE / "runs/tune")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", default="0.5,0.5,0.05,0.5,0.2,0.5,1.0,0.01,0,0,0")
    ap.add_argument("--nl-weight", type=float, default=1.0, help="weight of the noise + latency push boundary in the score")
    a = ap.parse_args()
    global NL_W
    NL_W = a.nl_weight
    a.out.mkdir(parents=True, exist_ok=True)
    from lqr_full import design
    lin = lin_cached()
    rng = np.random.default_rng(a.seed)
    best = np.array([float(x) for x in a.start.split(",")])  # 6 scales, r_scale, reg, cmd_accel, x_err_clamp, yaw_accel
    log = open(a.out / "log.jsonl", "a")

    def mk(v):
        g = design(tuple(v[:6]), float(v[6]), float(v[7]), 1, lin)
        g["extra"] = dict(cmd_accel=float(v[8]), x_err_clamp=float(v[9]), cmd_yaw_accel=float(v[10]))
        return g

    best_sc, info = evaluate(mk(best), "c000", a.out)
    print("start", round(best_sc, 2), info, flush=True)
    log.write(json.dumps(dict(tag="c000", v=best.tolist(), score=best_sc, info=info)) + "\n"); log.flush()
    for i in range(1, a.n + 1):
        v = best.copy()
        k = rng.integers(1, 4)
        for j in rng.choice(11, k, replace=False):
            if j < 8:
                v[j] = v[j] * math.exp(rng.normal(0, 0.5))
            elif j in (8, 10):
                v[j] = 0.0 if rng.random() < 0.3 else float(rng.choice([0.5, 1.0, 2.0, 3.0, 5.0]) * (1 if j == 8 else 3))
            else:
                v[j] = 0.0 if rng.random() < 0.3 else float(rng.choice([0.03, 0.05, 0.1, 0.2, 0.3]))
        tag = f"c{i:03d}"
        try:
            sc, info = evaluate(mk(v), tag, a.out)
        except Exception as e:  # Riccati failure etc.
            print(tag, "error", e, flush=True)
            continue
        log.write(json.dumps(dict(tag=tag, v=v.tolist(), score=sc, info=info)) + "\n"); log.flush()
        mark = ""
        if sc > best_sc:
            best, best_sc, mark = v, sc, "  *** best"
            json.dump(dict(v=best.tolist(), score=best_sc, info=info, tag=tag), open(a.out / "best.json", "w"), indent=1)
        print(tag, round(sc, 2), {k_: (round(x, 3) if isinstance(x, float) else x) for k_, x in info.items()}, np.round(v, 4).tolist(), mark, flush=True)


if __name__ == "__main__":
    main()
