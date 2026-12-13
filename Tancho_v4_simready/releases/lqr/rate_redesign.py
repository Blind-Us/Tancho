#!/usr/bin/env python3
"""Control-rate sweep with the LQR re-designed for each rate (discrete Riccati at that period, ZOH).

Running the 1 kHz gains at a slower update; that shows how much timing margin a
fixed gain has.  Here the gain is designed for the rate it runs at, which is what one would deploy
(the RL policy is likewise trained for its 50 Hz).  Initial pitch +5 / +10 deg, 10 s, nominal and
noise + 20 ms latency.

    python rate_redesign.py --gains gains_best.json --out runs/rate_redesign
"""
import argparse
import csv
import collections
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PERIODS = [1, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", type=Path, required=True, help="tuned gains json (its scales / r_scale / reg / extra are reused)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from lqr_full import design
    base = json.load(open(a.gains))
    from tune import lin_cached  # linearizes once, caches runs/_lin.pkl
    lin = lin_cached()
    a.out.mkdir(parents=True, exist_ok=True)
    res = []
    for P in PERIODS:
        g = design(tuple(base["scales"]), base["r_scale"], base["reg"], P, lin)
        g["extra"] = base.get("extra", {})
        gp = a.out / f"gains_{P}ms.json"
        json.dump(g, open(gp, "w"))
        for cond, extra in (("nom", []), ("nl", ["--noise", "--cf-tau", "0.1", "--latency-ms", "20"])):
            d = a.out / f"{P}ms_{cond}"
            subprocess.run([sys.executable, str(HERE / "suite.py"), "--controller", "lqr", "--gains", str(gp), "--lqr-period-ms", str(P),
                            "--out", str(d), "--only", "pitch+5,pitch+10"] + extra, check=True, capture_output=True)
            meta = json.load(open(d / "metadata.json"))
            R = collections.defaultdict(list)
            for r in csv.DictReader(open(d / "timeseries.csv")):
                R[r["case"]].append((float(r["time_s"]), float(r["pitch_dev_deg"])))
            row = dict(period_ms=P, hz=round(1000 / P, 1), cond=cond, rho=g["closed_loop_max_abs_eig"])
            for c in ("pitch+5", "pitch+10"):
                arr = np.array(R[c])
                last = arr[arr[:, 0] >= 5, 1] if len(arr) and arr[-1, 0] > 5 else np.array([])
                row[c] = dict(fail=meta["failed_at"][c], max_dev=float(np.abs(arr[:, 1]).max()),
                              osc_pp_last5s=float(last.max() - last.min()) if len(last) and meta["failed_at"][c] is None else None)
            res.append(row)
            print(json.dumps(row), flush=True)
    json.dump(res, open(a.out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
