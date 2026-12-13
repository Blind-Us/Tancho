# Tancho V4: a 6-DOF wheel-legged biped

[中文](README.md) | English

Tancho is named after the red-crowned crane (タンチョウ in Japanese). Its long, backward-bending legs inspired a wheel-legged robot: each side has a hip, a reverse-bending knee and a wheel, for 6 actuated joints in total. A Raspberry Pi 4 on the body runs a reinforcement-learning (RL) policy, trained with PPO in Isaac Lab and then validated across simulators (sim2sim) in MuJoCo.

![Tancho V4](docs/assets/renders/Tancho_wetland.jpg)

---

## 1. Mechanical design

The robot is a central body, two reverse-bending legs and the wheel motors, modelled as an assembly in Autodesk Fusion. Parts are placed by how often they are handled and how likely they are to be damaged: the Raspberry Pi module sits on top; the switch, the Pi power slot and the battery drawer are at the back; the circuit-board mount and an expansion recess are at the front; the legs run from both sides of the body down to the wheels.

The leg links follow the crane's reverse-bending leg: down from the hip on the body, bending backwards at the knee, then on to the wheel motor. The upper link from hip to knee has triangular cut-outs, keeping diagonal ribs between its two ends.

The battery sits in a drawer at the back; the drawer latches with a snap fit that uses the 3D-printed part's own elasticity. The computer module has three layers, top to bottom: an orange sliding cover, the Raspberry Pi, and a heat sink. Loosen the two front screws and the module slides forward along its guide, then lifts out.

Wiring runs directly, with a small adapter board between the knee and the wheel motor. Each wheel is a 3D-printed core with a TPU tyre.

<table>
<tr>
<td align="center"><img src="docs/assets/renders/Tancho_overall.png" width="280" alt="Overall view"><br>Overall view</td>
<td align="center"><img src="docs/assets/renders/rib_fixed.png" width="280" alt="Leg side view"><br>Leg side view</td>
<td align="center"><img src="docs/assets/renders/detail_switch.png" width="280" alt="Rear switch side"><br>Rear switch side</td>
</tr>
<tr>
<td align="center"><img src="docs/assets/renders/pi_front.png" width="280" alt="Computer module, front"><br>Computer module, front</td>
<td align="center"><img src="docs/assets/renders/detail_front_mount.png" width="280" alt="Body front"><br>Body front</td>
<td align="center"><img src="docs/assets/renders/wheel_core_tpu.png" width="280" alt="Wheel core and TPU tyre"><br>Wheel core and TPU tyre</td>
</tr>
</table>

- [`CAD/`](CAD/): the V4 CAD. The Fusion 360 (F3Z) and STEP source files are attached to [Release v4.0](https://github.com/Blind-Us/Tancho/releases/tag/v4.0); renders and notes are in [`CAD/README.md`](CAD/README.md).
- [`Tancho_v3/`](Tancho_v3/): the V3 simulation model (URDF, MuJoCo XML, meshes). The V4 policy was trained and validated on this model. To open it in MuJoCo, see [`MUJOCO使用說明.md`](Tancho_v3/MUJOCO使用說明.md).

## 2. Reinforcement learning

Pick one; they do not depend on each other. To deploy or check the ready-made policy, read 2.1. To train yourself or change the environment, read 2.2.

### 2.1 Deploy the ready-made policy (no GPU needed)

For putting the policy on the robot or checking it in MuJoCo: download the deployment package. No clone, no Isaac.

Download **[`Tancho_v4_deploy.zip`](https://github.com/Blind-Us/Tancho/releases/download/v4.0/Tancho_v4_deploy.zip)** (about 5 MB) from GitHub Release v4.0. It works on its own once unzipped:

| File | Contents |
|---|---|
| `policy.pt`, `policy.onnx` | V4 policy (34 inputs, 6 outputs, 50 Hz) |
| `DEPLOY.md`, `DEPLOY.en.md`, `config.json` | Deployment spec and parameters |
| `hardware/` | Circuit diagram and board images |
| `reference_io.json` | 8 reference input/output pairs; policy error must be < 1e-4 |
| `reference_lift_table.csv` | Reference motion table for leg lifts and the hop |
| `check_reference_io.py` | Checks the policy against `reference_io.json` |
| `evaluate_stand_mujoco.py`, `robot/` | MuJoCo self-check script, with the V3 URDF and meshes |
| `README.txt`, `SHA256SUMS` | Short readme; SHA256 of every file in the package |

Check it from the unzipped folder (needs Python 3.10–3.12, tested with 3.11; 3.13+ has no torch 2.7.0):

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.13.0 numpy==1.26.0 onnx==1.22.0
sha256sum -c SHA256SUMS                  # every file must be OK
python check_reference_io.py             # must print PASS
python evaluate_stand_mujoco.py --checkpoint policy.pt --output-dir out --duration 20 \
  --presses LT:3,RT:6,LT+RT:9,CHG:12
```

The script's motor and button defaults are already V4 (wheel Kd 1.0; crouch -0.45 / 1.10 rad over 0.45 s; stands back up on release without jumping). Results are in `out/summary.json`: `pass_no_fall` must be `true`. The wheels slip in MuJoCo (about 0.25 m displacement), so `pass_drift` and `pass_all` being `false` is expected (about 6.5 cm in Isaac).

### 2.2 Train it yourself (NVIDIA GPU needed)

For retraining, Play or changing the environment: clone the whole repo.

**Prerequisites (install these yourself)**

- NVIDIA GPU and driver (tested: RTX 5060 Laptop, driver 580.196.07, CUDA 13.0)
- Ubuntu 24.04
- conda (Miniconda or Anaconda)
- git (only needed by the install script to download Isaac Lab)

The install script handles the rest (Isaac Sim 5.1.0, Isaac Lab, torch 2.7.0, RSL-RL); it takes about 30 GB once installed (including the pip download cache); have at least 40 GB free, plus room for training logs and evaluation results.

**Get the code**

```bash
git clone https://github.com/Blind-Us/Tancho.git
cd Tancho/Tancho_v4_simready
```

**Install**

The install script creates the `env_isaaclab` environment with the packages above; then install this project's task package. Run it in a normal terminal: while installing Isaac Lab it asks you to accept the NVIDIA Omniverse license (EULA), and you type `Yes` yourself. The script installs torch 2.7.0+cu128 last and runs one GPU test; version-conflict warnings pip prints along the way (tensordict, packaging, psutil, torchaudio, stable-baselines3, ...) can be ignored for this project's training and evaluation as long as it ends with `Tancho V4 Isaac Lab / Isaac Sim environment is ready.`

```bash
bash scripts/setup_tancho_v4_isaac_lab_env.sh
conda activate env_isaaclab
pip install -e source/tancho_v4_lab
```

The environment name and install location can be changed: `ENV_NAME=my_env INSTALL_ROOT=/path bash scripts/setup_tancho_v4_isaac_lab_env.sh`; then `conda activate` the same name.

You can also hand it to an AI agent: see [Hand off to an AI agent](Tancho_v4_simready/README.en.md#hand-off-to-an-ai-agent).

**After installing**

Continue with the SimReady training guide [`Tancho_v4_simready/README.en.md`](Tancho_v4_simready/README.en.md):

- [Install notes](Tancho_v4_simready/README.en.md#1-install): tested versions and what the install script does.
- [Training](Tancho_v4_simready/README.en.md#3-training): checks before training, training from scratch or continuing from V4.
- [Keyboard Play](Tancho_v4_simready/README.en.md#4-play-keyboard): drive the V4 policy with the keyboard in Isaac Sim.
- [Export a policy](Tancho_v4_simready/README.en.md#5-export-a-policy): export a trained checkpoint to `policy.pt` / `policy.onnx`.
- [Evaluation](Tancho_v4_simready/README.en.md#6-evaluation): MuJoCo and Isaac tests to run after training.

The training environment also carries the same deployment files: [`Tancho_v4_simready/releases/tancho_v4/`](Tancho_v4_simready/releases/tancho_v4/).

---

Version history (V1–V4, Chinese): [`docs/HISTORY.md`](docs/HISTORY.md)
