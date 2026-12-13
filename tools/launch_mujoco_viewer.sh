#!/usr/bin/env bash
set -euo pipefail

# Launch the official empty MuJoCo Simulate GUI.  Models are opened from the
# program UI or by dropping an XML/MJCF file into its window.
exec python -m mujoco.viewer   # run inside the conda env: conda activate env_isaaclab
