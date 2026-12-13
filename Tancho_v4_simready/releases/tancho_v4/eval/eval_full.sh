#!/bin/bash
# Full evaluation of one training checkpoint (the numbers in ../SIM2SIM.md and ../README.md).
#   bash releases/tancho_v4/eval/eval_full.sh <run_dir> <iter> <tag>
# Outputs go to logs/v4_eval/<tag>/ (git-ignored; override with TANCHO_EVAL_DIR). Takes about 15 min.
set -e
E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); cd "$E/../../.."   # -> Tancho_v4_simready
R=$1; I=$2; T=$3; O=${TANCHO_EVAL_DIR:-logs/v4_eval}/$T
M="python releases/tancho_v4/evaluate_stand_mujoco.py"
mkdir -p $O; cp $R/model_$I.pt $O/
python scripts/export.py --checkpoint $O/model_$I.pt > /dev/null 2>&1
P=$O/exported/policy.pt

# 1. MuJoCo: skills (LT, RT, hop, crouch) nominal x1 + noise/20 ms x6; 1.2 m/s command noise x3
K="--duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12"
$M --checkpoint $P --output-dir $O/skills/nom $K > /dev/null &
for s in 0 1 2 3 4 5; do $M --checkpoint $P --output-dir $O/skills/nl_s$s $K --obs-noise --latency-ms 20 --seed $s > /dev/null & done
for s in 0 1 2; do $M --checkpoint $P --output-dir $O/speed/s$s --duration 12 --cmd 0:1.2:0,8:0:0 --obs-noise --latency-ms 20 --seed $s > /dev/null & done
wait
# 2. MuJoCo: random presses while pushed +-0.5 m/s, 990 combinations
python releases/tancho_v4/eval/press_sweep.py --checkpoint $P --out $O/pushpress --jobs 16 --n 990 --push 0.5 > /dev/null
# 3. Isaac: 60 s zero-command stand, nominal x6 and noise/20 ms x12 (one Isaac Sim at a time)
python releases/tancho_v4/eval/isaac_stand.py --headless --checkpoint $P --num 6 --out $O/isaac_nom > /dev/null 2>&1
python releases/tancho_v4/eval/isaac_stand.py --headless --checkpoint $P --num 12 --obs-noise --latency-substeps 4 --out $O/isaac_nl > /dev/null 2>&1

python - $O <<'PY'
import glob, json, sys
import numpy as np
O = sys.argv[1]
S = [json.load(open(f)) for f in sorted(glob.glob(f"{O}/skills/*/summary.json"))]
print("MuJoCo skills: fell", sum(s["fell_at_s"] is not None for s in S), "/", len(S),
      "| min chassis", round(min(s["min_chassis_bottom_m"] for s in S) * 100, 1), "cm")
V = [json.load(open(f)) for f in sorted(glob.glob(f"{O}/speed/*/summary.json"))]
print("MuJoCo 1.2 m/s:", " ".join("fell" if s["fell_at_s"] else f"{s['tracking'][0]['mean_vx']:.2f}" for s in V))
p = json.load(open(f"{O}/pushpress/sweep.json"))["summary"]; print("push while pressing: fell", p["falls"], "/", p["runs"])
for m in ("isaac_nom", "isaac_nl"):
    d = json.load(open(f"{O}/{m}/isaac_stand.json")); md = np.array(d["max_drift_m"]) * 100
    print(f"Isaac {m[6:]}: fell {sum(d['fell'])}/{len(d['fell'])}, |yaw| median {np.median(np.abs(d['end_yaw_deg'])):.0f} deg, drift median {np.median(md):.1f} cm")
PY
