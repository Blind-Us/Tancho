#!/usr/bin/env python3
"""Figures and table for LQR vs RL, both run by suite.py.

    python compare.py runs/lqr_nominal runs/lqr_nl runs/rl_nominal runs/rl_nl --out results
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "lines.linewidth": 1.5, "savefig.dpi": 200})
# LQR blue family, RL orange family; nominal solid, noise + latency dashed
STY = {"lqr_nom": dict(color="#2a78d6", ls="-", label="LQR 標稱"), "lqr_nl": dict(color="#2a78d6", ls="--", label="LQR 雜訊+20 ms"),
       "rl_nom": dict(color="#eb6834", ls="-", label="RL 標稱"), "rl_nl": dict(color="#eb6834", ls="--", label="RL 雜訊+20 ms")}
GRAY = "#8a8984"


def load(d):
    d = Path(d)
    R = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(d / "timeseries.csv")):
        for k, v in r.items():
            if k != "case":
                R[r["case"]][k].append(float(v))
    R = {c: {k: np.array(v) for k, v in cols.items()} for c, cols in R.items()}
    return R, json.load(open(d / "summary.json")), json.load(open(d / "metadata.json"))


def fmt(v, nd=2, unit=""):
    return "—" if v is None else f"{v:.{nd}f}{unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lqr_nom"); ap.add_argument("lqr_nl"); ap.add_argument("rl_nom"); ap.add_argument("rl_nl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    D = {k: load(getattr(a, k)) for k in STY}

    offs = [-10, -7, -5, -3, -1, 1, 3, 5, 7, 10]
    # both controllers overlaid (suffix ""), LQR only ("_lqr"), RL only ("_rl")
    for KEYS, PAIR, SUF in ((list(STY), ("lqr_nom", "rl_nom"), ""), (["lqr_nom", "lqr_nl"], ("lqr_nom", "lqr_nl"), "_lqr"),
                            (["rl_nom", "rl_nl"], ("rl_nom", "rl_nl"), "_rl")):
        # Fig A: +/-10 deg initial pitch, pitch and displacement, nominal
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
        for k in PAIR:
            R = D[k][0]
            for c, lw in (("pitch+10", 1.6), ("pitch-10", 0.9)):
                st = dict(STY[k]); st["label"] = f"{st['label']} 初始{c[5:]}°"; st["lw"] = lw
                ax[0].plot(R[c]["time_s"], R[c]["pitch_dev_deg"], **st)
                ax[1].plot(R[c]["time_s"], R[c]["disp_m"] * 100, **{**st, "label": None})
        ax[0].set(xlabel="時間 (s)", ylabel="俯仰偏差 (°)", xlim=(0, 5)); ax[0].legend(frameon=False, fontsize=8)
        ax[1].set(xlabel="時間 (s)", ylabel="水平位移 (cm)", xlim=(0, 5))
        fig.tight_layout(); fig.savefig(out / f"fig_pitch10{SUF}.png"); plt.close(fig)

        # Fig B: initial pitch sweep: max deviation, recovery time, max displacement
        offs = [-10, -7, -5, -3, -1, 1, 3, 5, 7, 10]
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
        for k in KEYS:
            S = D[k][1]["summary"]
            md = [S[f"pitch{o:+d}"]["max_dev_from_ref"] for o in offs]
            rc = [S[f"pitch{o:+d}"]["rec"] for o in offs]
            mx = [S[f"pitch{o:+d}"]["max_disp"] * 100 for o in offs]
            ax[0].plot(offs, md, marker="o", ms=3, **STY[k])
            ax[1].plot(offs, [np.nan if r is None else r for r in rc], marker="o", ms=3, **STY[k])
            ax[1].scatter([o for o, r in zip(offs, rc) if r is None], [5.2] * sum(r is None for r in rc), marker="x", color=STY[k]["color"])
            ax[2].plot(offs, mx, marker="o", ms=3, **STY[k])
        ax[0].set(xlabel="初始俯仰偏差 (°)", ylabel="最大俯仰偏差 (°)")
        ax[1].set(xlabel="初始俯仰偏差 (°)", ylabel="恢復時間 (s)（× = 5 s 內未回到 ±1°）", ylim=(0, 5.5))
        ax[2].set(xlabel="初始俯仰偏差 (°)", ylabel="最大位移 (cm)", yscale="log")
        ax[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"fig_pitch_sweep{SUF}.png"); plt.close(fig)

        # Fig C: command tracking (nominal and noise + latency)
        fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.2))
        for i, (c, key, ck, lab) in enumerate((("vx0.3", "vx_body_m_s", "cmd_vx", "前進速度 (m/s)"), ("yaw1.0", "yaw_rate_rad_s", "cmd_wz", "偏航角速度 (rad/s)"),
                                                ("vx0.2_yaw0.5", "yaw_rate_rad_s", "cmd_wz", "偏航角速度 (rad/s)"))):
            R0 = D[KEYS[0]][0][c]
            ax[i].plot(R0["time_s"], R0[ck], color=GRAY, ls=":", lw=1.2, label="命令")
            for k in KEYS:
                R = D[k][0][c]
                ax[i].plot(R["time_s"], R[key], lw=1.1, **STY[k])
            ax[i].set(xlabel="時間 (s)", ylabel=lab, title=c, xlim=(0, 8))
        ax[0].legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"fig_cmd{SUF}.png"); plt.close(fig)

        # Fig D: push sweep: max deviation, recovery time, torque saturation
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
        for k in KEYS:
            S = D[k][1]["summary"]
            pts = sorted((int(n[4:-1]), v) for n, v in S.items() if n.startswith("push"))
            F = np.array([p[0] for p in pts])
            dev = np.array([20 if p[1]["max_dev_from_ref"] is None else min(p[1]["max_dev_from_ref"], 20) for p in pts])
            fail = np.array([p[1]["fail"] is not None for p in pts])
            rc = np.array([np.nan if p[1]["rec"] is None else p[1]["rec"] for p in pts])
            sat = np.array([np.nan if p[1]["sat1s"] is None else p[1]["sat1s"] for p in pts])
            ax[0].plot(F, dev, **STY[k]); ax[0].scatter(F[fail], dev[fail], marker="x", color=STY[k]["color"], zorder=3)
            ax[1].plot(F[~fail], rc[~fail], marker="o", ms=2.5, **STY[k])
            ax[2].plot(F, sat, **STY[k])
        ax[0].axhline(15, color=GRAY, ls="--", lw=0.8)
        ax[0].set(xlabel="50 ms 推力 (N)", ylabel="最大俯仰偏差 (°，上限 20)", xlim=(0, 100))
        ax[1].set(xlabel="50 ms 推力 (N)", ylabel="恢復時間 (s)（僅通過案例）", xlim=(0, 100))
        ax[2].set(xlabel="50 ms 推力 (N)", ylabel="推力後 1 s 力矩飽和比例 (%)", xlim=(0, 100))
        ax[0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"fig_push{SUF}.png"); plt.close(fig)

        # Fig E: near the pass / fail boundary, nominal: last pass and first fail of each
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
        for i, k in enumerate(PAIR):
            R, S, _ = D[k]
            ok, bad = S["push_ok_up_to_N"], S["first_push_fail_N"]
            for F, lw in ((ok, 1.6), (bad, 1.0)):
                if F is None:
                    continue
                c = f"push{F}N"
                ax[i].plot(R[c]["time_s"], R[c]["pitch_dev_deg"], lw=lw, label=f"{F} N" + ("（失敗）" if S["summary"][c]["fail"] else ""))
            ax[i].axhline(15, color=GRAY, ls="--", lw=0.8); ax[i].axhline(-15, color=GRAY, ls="--", lw=0.8); ax[i].axvspan(2.0, 2.05, color=GRAY, alpha=0.3)
            ax[i].set(xlabel="時間 (s)", ylabel="俯仰偏差 (°)", title=STY[k]["label"], xlim=(1.5, 7), ylim=(-30, 30)); ax[i].legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"fig_push_boundary{SUF}.png"); plt.close(fig)

        # Fig F: control update rate, +10 deg, pitch responses
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
        for i, k in enumerate(PAIR):
            R = D[k][0]
            names = sorted([n for n in R if n.startswith("rate") and n.endswith("_p10")], key=lambda n: -float(n[4:n.index("Hz")]))
            cmap = plt.get_cmap("viridis")
            for j, n in enumerate(names):
                ax[i].plot(R[n]["time_s"], R[n]["pitch_dev_deg"], lw=1.0, color=cmap(j / max(1, len(names) - 1)), label=n[4:n.index("Hz")] + " Hz")
            ax[i].set(xlabel="時間 (s)", ylabel="俯仰偏差 (°)", title=STY[k]["label"] + "（初始 +10°）", xlim=(0, 10), ylim=(-30, 30))
            ax[i].legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout(); fig.savefig(out / f"fig_rate{SUF}.png"); plt.close(fig)

        # Fig G: 60 s zero command: drift and pitch
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        for k in KEYS:
            R = D[k][0]["stand60"]
            ax[0].plot(R["time_s"], R["disp_m"] * 100, **STY[k]); ax[1].plot(R["time_s"], R["pitch_dev_deg"], lw=0.9, **STY[k])
        ax[0].set(xlabel="時間 (s)", ylabel="水平漂移 (cm)", yscale="symlog"); ax[0].legend(frameon=False, fontsize=8)
        ax[1].set(xlabel="時間 (s)", ylabel="俯仰偏差 (°)")
        fig.tight_layout(); fig.savefig(out / f"fig_stand60{SUF}.png"); plt.close(fig)

    # ------------------------------------------------------------------ table
    def col(k):
        S, s = D[k][1], D[k][1]["summary"]
        meta = D[k][2]
        def pitch_line():
            nf = sum(s[f"pitch{o:+d}"]["fail"] is None for o in offs)
            p, m = s["pitch+10"], s["pitch-10"]
            rec = lambda x: "未收斂至 ±1°" if x["rec"] is None else f"恢復 {x['rec']:.2f} s"
            return (f"{nf}/10 未失敗；+10°：{rec(p)}、最大位移 {p['max_disp'] * 100:.1f} cm；"
                    f"−10°：{rec(m)}、最大位移 {m['max_disp'] * 100:.1f} cm")
        def cmd(c):
            x = s[c]
            if x["fail"] is not None:
                return f"失敗（{x['fail']:.2f} s）"
            z = lambda v: round(v, 2) + 0.0
            return f"實際 vx {z(x['mean_vx']):.2f} m/s、偏航 {z(x['mean_wz']):.2f} rad/s；最大俯仰偏差 {x['max_dev_from_ref']:.2f}°"
        okF, badF = S["push_ok_up_to_N"], S["first_push_fail_N"]
        late = [F for F in S["push_pass_all_N"] if badF is not None and F > badF]
        R = D[k][0]
        brief = [F for F in sorted(int(n[4:-1]) for n in s if n.startswith("push"))
                 if s[f"push{F}N"]["fail"] is not None and abs(R[f"push{F}N"]["pitch_dev_deg"][-1]) < 5 and R[f"push{F}N"]["time_s"][-1] > 9.9]
        fell = next((F for F in sorted(int(n[4:-1]) for n in s if n.startswith("push")) if s[f"push{F}N"]["fail"] is not None and F not in brief), None)
        push = f"{okF} N 通過／{badF} N 失敗" + (f"（其後 {', '.join(map(str, late))} N 又通過）" if late else "")
        if brief:
            push += f"；{', '.join(map(str, brief))} N 俯仰短暫越過 15° 判失敗但未倒、回穩"
        if fell is not None and fell != badF:
            push += f"；{fell} N 起傾倒"
        p38 = s.get("push38N", {})
        p38s = "失敗" if p38.get("fail") is not None else f"最大偏差 {p38['max_dev_from_ref']:.2f}°，恢復 {fmt(p38['rec'])} s，飽和 {p38['sat1s']:.0f}%"
        base = 1000.0 / meta.get("lqr_period_ms", 1) if meta["controller"] == "lqr" else 50.0
        r5, r10 = S.get("rate_lowest_ok_hz_p5"), S.get("rate_lowest_ok_hz_p10")
        osc = s.get(f"rate{base:.1f}Hz_p10", {}).get("osc_pp_last5s")
        st60, vp = s["stand60"], s["vpush0.5"]
        return {
            "初始俯仰 ±1° 至 ±10°": pitch_line(),
            "前進 0.3 m/s": cmd("vx0.3"),
            "偏航 1.0 rad/s": cmd("yaw1.0") + ("" if s["yaw1.0"]["fail"] else f"；總轉角 {s['yaw1.0']['total_yaw_rad']:.2f} rad"),
            "0.2 m/s + 0.5 rad/s": cmd("vx0.2_yaw0.5"),
            "50 ms 推力分界（實際力，作用於機身質心）": push,
            "38 N 推力": p38s,
            "降低控制頻率：最低未失敗（+5° / +10°）": f"{fmt(r5, 1)} Hz / {fmt(r10, 1)} Hz",
            "零命令站立 60 s": ("倒" if st60["fail"] else "不倒") + f"；最大漂移 {st60['max_drift_pre'] * 100:.1f} cm",
            "站立中 +0.5 m/s 速度擾動": ("倒" if vp["fail"] else "不倒") + f"；最大俯仰變化 {fmt(vp['post_max_pitch_change'])}°，回穩 {fmt(vp['post_recover_s'])} s",
        }
    cols = {k: col(k) for k in STY}
    rows = list(cols["lqr_nom"].keys())
    lines = ["| 項目 | LQR 標稱 | RL 標稱 | LQR 雜訊 + 20 ms | RL 雜訊 + 20 ms |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r} | {cols['lqr_nom'][r]} | {cols['rl_nom'][r]} | {cols['lqr_nl'][r]} | {cols['rl_nl'][r]} |")
    (out / "TABLE.md").write_text("\n".join(lines) + "\n")
    json.dump({k: D[k][1] for k in STY}, open(out / "all_summaries.json", "w"), indent=1, ensure_ascii=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
