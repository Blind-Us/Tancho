#!/usr/bin/env python3
"""Check policy.pt (and policy.onnx if the onnx package is installed) against reference_io.json.

    python check_reference_io.py          # run in the folder that holds policy.pt and reference_io.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
ref = json.load(open(D / "reference_io.json"))
obs = np.array([r["obs"] for r in ref], dtype=np.float32)
act = np.array([r["actions"] for r in ref], dtype=np.float32)
ok = True

m = torch.jit.load(str(D / "policy.pt")).eval()
with torch.no_grad():
    out = m(torch.from_numpy(obs)).numpy()
err = float(np.abs(out - act).max())
ok &= err < 1e-4
print(f"policy.pt   max error {err:.1e}")

try:
    from onnx.reference import ReferenceEvaluator
except ImportError:
    print("policy.onnx skipped (pip install onnx to check it)")
else:
    r = ReferenceEvaluator(str(D / "policy.onnx"))
    out = np.stack([r.run(None, {r.input_names[0]: o[None]})[0][0] for o in obs])
    err = float(np.abs(out - act).max())
    ok &= err < 1e-4
    print(f"policy.onnx max error {err:.1e}")

print("PASS" if ok else "FAIL (must be < 1e-4)")
sys.exit(0 if ok else 1)
