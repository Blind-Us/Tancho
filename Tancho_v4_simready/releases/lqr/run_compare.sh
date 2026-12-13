#!/bin/bash
# LQR vs the V4 RL policy in the same MuJoCo harness (CPU only).
#   bash run_compare.sh        # writes runs/ and results/TABLE.md
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=${PY:-python}
G=gains_full_v2.json
$PY suite.py --controller lqr --gains $G --out runs/lqr_nominal > /dev/null
$PY suite.py --controller lqr --gains $G --noise --cf-tau 0.1 --latency-ms 20 --out runs/lqr_nl > /dev/null
$PY suite.py --controller rl --out runs/rl_nominal > /dev/null
$PY suite.py --controller rl --noise --latency-ms 20 --out runs/rl_nl > /dev/null
$PY compare.py runs/lqr_nominal runs/lqr_nl runs/rl_nominal runs/rl_nl --out results > /dev/null
cat results/TABLE.md
