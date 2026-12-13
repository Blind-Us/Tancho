# Tancho V4 Isaac Lab training project

Isaac Lab / RSL-RL training environment for Tancho. The task package is `tancho_v4_lab` (the robot model is still the V3 simulation URDF); the V4 deployment files are in [`releases/tancho_v4/`](releases/tancho_v4/).

中文：[README.zh.md](README.zh.md)

## Hand off to an AI agent

Copy either prompt below into an AI agent (Codex, Claude Code, Antigravity, Cursor, ...); it will take over by following [`AGENTS.md`](AGENTS.md).

The training-monitor skill ships in both forms: Claude Code uses [`.claude/skills/tancho-training-monitor`](../.claude/skills/tancho-training-monitor/SKILL.md), Codex uses [`.agents/skills/tancho-training-monitor`](../.agents/skills/tancho-training-monitor/SKILL.md); both load automatically when the agent is opened in the repo.

Take over training:

```text
Clone https://github.com/Blind-Us/Tancho and read Tancho_v4_simready/AGENTS.md first.
Follow it to set up the environment with the install script, then run list_envs and zero_agent to check it.
Report the results and wait for my next instruction.
```

Deployment check (no GPU needed):

```text
Download Tancho_v4_deploy.zip from https://github.com/Blind-Us/Tancho/releases/tag/v4.0 and unzip it.
Verify the files with sha256sum -c SHA256SUMS, run the MuJoCo check in DEPLOY.en.md "Self-check", and report the results.
```

## 1. Install

Install as in [2.2 training setup](../README.md#22-自行訓練需-nvidia-gpu) on the front page.

- The install script `scripts/setup_tancho_v4_isaac_lab_env.sh` creates the conda environment `env_isaaclab` (Python 3.11), pip-installs Isaac Sim 5.1.0, clones Isaac Lab with git into `~/IsaacLab`, checks out the verified version and installs it, installs rsl-rl-lib and `requirements.txt`, and finally installs torch 2.7.0+cu128 (needed by RTX 50-series GPUs) and runs one GPU test. Override the environment name and Isaac Lab location with `ENV_NAME` and `INSTALL_ROOT` (or `ISAACLAB_DIR`). While installing Isaac Lab it asks you to accept the EULA; type `Yes` yourself in a normal terminal. This is the only step that needs git.
- If `conda activate` says "Run 'conda init' before 'conda activate'": run `conda init bash` and reopen the terminal. If conda asks you to accept channel Terms of Service, review and accept them yourself.
- Verified versions: Python 3.11, Isaac Sim 5.1.0, Isaac Lab (isaaclab 0.54.4), torch 2.7.0+cu128, rsl-rl-lib 5.0.1.

## 2. V4 tasks

| Task | Use |
|---|---|
| `TanchoV4-Train-v0` | Training: 4096 envs, randomization, pushes |
| `TanchoV4-Play-v0` | Play, export checks, evaluation: 1 robot |

The environments are defined in [`source/tancho_v4_lab/tancho_v4_lab/tasks/`](source/tancho_v4_lab/tancho_v4_lab/tasks/):

| File | Contents |
|---|---|
| `__init__.py` | Registers the two tasks above |
| `env_cfg.py` | Observations, actions, rewards, randomization, Train / Play |
| `mdp.py` | Custom reward, observation, event, termination functions |
| `skills.py` | Button commands, reference motions, delayed action terms |
| `scene.py` | Robot, IMU, sensors, terrain |
| `ppo_cfg.py` | RSL-RL PPO settings |

To train your own environment, subclass `TanchoV4EnvCfg` in `env_cfg.py`, then register a new task name in `tasks/__init__.py` the same way; every script's `--task` then accepts it.

The other V3-era tasks (wheel-only, stand, walk, step climbing, hops, etc.) were removed from here. They can be recovered from git tag `v3-final` (`Tancho_v3_simready/source/tancho_v3_lab/tancho_v3_lab/tasks/staged/`) or from commit `d480b6d` before the cleanup (`Tancho_v4_simready/source/tancho_v4_lab/tancho_v4_lab/tasks/staged/`).

## 3. Training

### Before training

```mermaid
flowchart LR
    A["1. Enter env"] --> C["2. list_envs"]
    C --> D["3. zero_agent"]
    D -- fail --> X["Check install"]
    X --> C
    D -- pass --> G["4. Train"]
    G --> P["5. play<br>export"]
    P --> K["6. Evaluate"]
    K -- not good --> T["Tune"]
    T --> G
```

In order. An 8 GB GPU runs only one Isaac Sim at a time: before zero_agent, training, Play or evaluation, check with `nvidia-smi` that no other Isaac Sim is using GPU memory, or you get CUDA out of memory.


```bash
# 1. Enter the environment: this folder (run every later command from here; skip the cd if you are already in it) and the conda env from the install script (use your ENV_NAME if you changed it)
cd Tancho_v4_simready
conda activate env_isaaclab

# 2. Check the tasks are registered: should list TanchoV4-Train-v0 and TanchoV4-Play-v0
python scripts/list_envs.py

# 3. Zero-agent check; should end with ZERO_AGENT_GATE status=passed (see below; if it is not printed, the check failed even if the program exited)
python scripts/zero_agent.py --headless --task TanchoV4-Train-v0 --num_envs 8 --max_steps 200
```

**What the zero-agent check does**: it loads no policy and sends zero actions, running the training task with 8 environments for 200 steps. It confirms that the task config, robot URDF, contact sensor and action terms build and step correctly. It prints the joint-to-action mapping, the total robot mass (about 2.62 kg) and the center of mass relative to the wheel axle, and finally counts each termination reason. Without a policy the robot falls within a second; that is expected. The default gate ignores falls and prints `status=passed` as long as nothing raised an error. Running it before a training run of tens of minutes catches install or task-file errors in tens of seconds. For your own task, change `--task`.

The commands for steps 4-6 are under "Start training" below, [4. Play](#4-play-keyboard), [5. Export a policy](#5-export-a-policy) and [6. Evaluation](#6-evaluation).

### Start training

The defaults are the V4 settings (`TanchoV4-Train-v0`, 4096 environments, 400 iterations, seed 69):

```bash
python scripts/train.py --headless            # from scratch
python scripts/train.py --headless --resume   # continue from V4 (releases/tancho_v4/train/model_399.pt)
```

`train.py` options:

| Option | Default | Effect |
|---|---|---|
| `--task` | `TanchoV4-Train-v0` | Task to train; can be your own |
| `--num_envs` | `4096` | Parallel environments; faster, more GPU memory |
| `--max_iterations` | `400` | Number of training iterations |
| `--seed` | `69` | Random seed |
| `--resume` | off | Continue from the trained V4 weights instead of from zero |
| `--init_checkpoint` | none | Continue from a given checkpoint |
| `--keep_obs_norm` | off | Keep the checkpoint's input scaling; add when continuing |
| `--headless` | off | No window; recommended for training |
| `--device` | `cuda:0` | Which GPU |
| `--experiment_name` | `tancho_v4` | Output folder name |
| `--run_name` | none | Added to the run folder name |
| `--logger` | `tensorboard` | tensorboard, wandb or neptune |

Observation normalization is the input scaling stored in the checkpoint; `--keep_obs_norm` reuses it instead of recomputing it. To continue from another checkpoint: `--init_checkpoint <file> --keep_obs_norm`.

Output goes to `logs/rsl_rl/tancho_v4/<date_time>_<run_name>_<commit>/` (`<date_time>_<commit>` without `--run_name`; the commit gets `-dirty` when the task source or `train.py` has uncommitted changes, and is `nogit` without git; neither affects training). It holds a `model_<iter>.pt` every 50 iterations, the last iteration's checkpoint (`model_399.pt` for 400 iterations), `model_final.pt`, `exported/policy.pt` and `policy.onnx`, and the full config under `params/`. `logs/` is not tracked by git; view it with `tensorboard --logdir logs/rsl_rl`.

Examples:

```bash
# Less GPU memory: fewer environments
python scripts/train.py --headless --num_envs 1024

# Train a task you registered, into a separate output folder
python scripts/train.py --headless --task <your task> --experiment_name <folder name>

# Continue 200 iterations from a checkpoint, keeping its observation normalization
python scripts/train.py --headless --init_checkpoint <path to your checkpoint> --keep_obs_norm --max_iterations 200
```

Any value of the environment or PPO config can also be overridden at the end of the command, for example `env.rewards.overspeed.weight=-2.0` or `agent.algorithm.learning_rate=1e-4`.

## 4. Play (keyboard)

Needs the Isaac Sim window; do not add `--headless`.

```bash
python scripts/play.py
```

**Options**

| Option | Default | Effect |
|---|---|---|
| `--checkpoint` | `releases/tancho_v4/policy.pt` | Policy to drive |
| `--task` | `TanchoV4-Play-v0` | Task; can be your own |
| `--terrain` | task default (flat) | `flat`, or `rough` (0-2 cm bumps) |
| `--no-fast` | off | Slow speed levels (up to 0.6 m/s) |

**Keys (click the Isaac Sim window first)**

| Key | Action |
|---|---|
| W / S | Forward / back (hold) |
| A / D | Turn left / right (hold) |
| 1 / 2 / 3 | Speed level: slow / medium / fast |
| Q | Lift left leg |
| E | Lift right leg |
| Q + E | Small hop |
| Shift or J | Hold to crouch, release to stand |
| R | Reset |

## 5. Export a policy

Export a training checkpoint to `policy.pt` (TorchScript) and `policy.onnx`, with observation normalization included; CPU only, no Isaac Sim:

```bash
python scripts/export.py --checkpoint <path to your checkpoint>
```

Checkpoints are in the training run folder, `logs/rsl_rl/<experiment_name>/<run folder>/model_<iter>.pt`; the two exported files are written to `exported/` in the same run folder (replacing the files exported automatically at the end of training).

## 6. Evaluation

**Full evaluation (one command)**:

```bash
bash releases/tancho_v4/eval/eval_full.sh releases/tancho_v4/train 399 m399
```

| Argument | Meaning |
|---|---|
| `run` | Folder holding `model_<iter>.pt` (a training run folder, or `releases/tancho_v4/train`) |
| `iter` | Checkpoint number, e.g. `399` |
| `tag` | Result folder name; results go to `logs/v4_eval/<tag>/` |

About 9–15 min. V4 reference: MuJoCo skills 0/7 falls, 1.2 m/s about 1.00, pushed while pressing 19/990 falls, Isaac nominal 0/6 falls (6.5 cm drift), noise 0/12 falls.

**Individual tests**:

Tests you can run after training; replace `<your policy.pt>`, and `<your task>` with your own; each test gets its own output folder (`logs/` is not tracked by git):

| Test | What it checks |
|---|---|
| MuJoCo stand and buttons | Stand 20 s pressing each button; does it fall |
| MuJoCo push | Recovers from a 0.5 m/s push |
| MuJoCo noise and latency | Standing with sensor noise and 20 ms latency |
| MuJoCo velocity tracking | Drive 1.2 m/s then stop: tracking and drift |
| MuJoCo button stress test | Falls over many random button combinations |
| Isaac stand | Drift and heading over 60 s of standing |

```bash
# MuJoCo stand and buttons (no Isaac needed; result in logs/eval/stand/summary.json)
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <your policy.pt> --output-dir logs/eval/stand --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12

# MuJoCo push
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <your policy.pt> --output-dir logs/eval/push --duration 30 --push-time 10 --push-vel 0.5

# MuJoCo noise and latency
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <your policy.pt> --output-dir logs/eval/noise --duration 60 --obs-noise --latency-ms 20

# MuJoCo velocity tracking
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <your policy.pt> --output-dir logs/eval/speed --duration 30 --cmd 0:1.2:0,8:0:0 --obs-noise --latency-ms 20

# MuJoCo button stress test (add --push 0.5 for pushes as well)
python releases/tancho_v4/eval/press_sweep.py --checkpoint <your policy.pt> --out logs/eval/sweep

# Isaac stand (add --obs-noise --latency-substeps 4 for noise and 20 ms latency)
python releases/tancho_v4/eval/isaac_stand.py --headless --task <your task> --checkpoint <your policy.pt> --num 6 --out logs/eval/isaac_stand
```

Reading the results: MuJoCo writes `summary.json`. `pass_no_fall` means it did not fall. `pass_drift` means standing displacement < 5 cm; the wheels slip in MuJoCo, so even V4 gets `false` (about 0.25 m), and `pass_no_fall` is the one to watch. `pass_all` means both. V4 reference numbers are in [`releases/tancho_v4/SIM2SIM.md`](releases/tancho_v4/SIM2SIM.md). A policy trained for only a few iterations cannot stand yet, so it falls right away in these tests; that is expected.

The MuJoCo scripts default to the V4 motor and button settings; `isaac_stand.py --task` should be the Play version of the task (`TanchoV4-Play-v0` for V4).
