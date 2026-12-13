#!/usr/bin/env python3
"""Train a Tancho task (``tancho_v4_lab.tasks``) with RSL-RL.  Defaults are the V4 run.

Based on Isaac Lab's ``scripts/reinforcement_learning/rsl_rl/train.py``.

Additions over the stock script:
  * registers the Tancho tasks (``import tancho_v4_lab.tasks``);
  * writes the Tancho git commit to ``<log_dir>/git_commit.txt`` and the run name when
    git is available ("-dirty" with uncommitted source changes, "nogit" without git);
  * ``--init_checkpoint``: start from another run's weights; ``--resume``: from the V4 checkpoint;
  * exports ``exported/policy.pt`` (TorchScript) and ``policy.onnx`` at the end.

    python scripts/train.py --headless             # V4 task from scratch (4096 envs, 400 iter, seed 69)
    python scripts/train.py --headless --resume    # continue from releases/tancho_v4/train/model_399.pt
    python scripts/train.py --headless --task <TaskName> --init_checkpoint <model.pt>
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli_args  # noqa: E402  isort: skip

REPO_DIR = Path(__file__).resolve().parents[1]
# Changes here mark the run "-dirty" (recorded only; training is never blocked).
TRACKED_PATHS = ["source/tancho_v4_lab", "scripts/train.py", "scripts/cli_args.py"]

parser = argparse.ArgumentParser(description="Train Tancho with RSL-RL (defaults: the V4 run).")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--task", type=str, default="TanchoV4-Train-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=69)
parser.add_argument("--max_iterations", type=int, default=400)
parser.add_argument("--init_checkpoint", type=str, default=None, help="Model weights to start from; iteration count restarts at 0.")
parser.add_argument(
    "--keep_obs_norm",
    action="store_true",
    help="With --init_checkpoint: keep the checkpoint's observation statistics (same observation distribution, e.g. walk -> rough).",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.resume:
    args_cli.init_checkpoint = args_cli.init_checkpoint or str(
        Path(__file__).resolve().parents[1] / "releases/tancho_v4/train/model_399.pt"
    )
    args_cli.keep_obs_norm = True
    args_cli.resume = False  # handled here; RSL-RL's own resume-from-log is not used by this script


def _git(*cmd: str) -> str | None:
    try:
        return subprocess.run(["git", *cmd], cwd=REPO_DIR, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


COMMIT = _git("rev-parse", "HEAD")
DIRTY = _git("status", "--porcelain", "--", *TRACKED_PATHS) if COMMIT else ""
if COMMIT is None:
    print("[INFO] git commit not available (no git or not a git repo); run is labelled 'nogit'.")
elif DIRTY:
    print("[INFO] uncommitted changes in the task source; run is labelled '-dirty' (training continues).")

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import tancho_v4_lab.tasks  # noqa: E402,F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs or env_cfg.scene.num_envs
    agent_cfg.max_iterations = args_cli.max_iterations or agent_cfg.max_iterations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device or env_cfg.sim.device
    agent_cfg.device = args_cli.device or agent_cfg.device

    short = (COMMIT[:7] + ("-dirty" if DIRTY else "")) if COMMIT else "nogit"
    agent_cfg.run_name = f"{agent_cfg.run_name}_{short}" if agent_cfg.run_name else short
    log_root = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    log_dir = os.path.join(log_root, f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{agent_cfg.run_name}")
    env_cfg.log_dir = log_dir
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "git_commit.txt"), "w") as stream:
        stream.write(f"commit {COMMIT or 'unknown'}\ndirty_task_files {'yes' if DIRTY else 'no'}\n{DIRTY}\n")
    print(f"[INFO] Tancho commit {COMMIT or 'unknown'} (dirty: {bool(DIRTY)}) -> {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    start = time.time()
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)
    if args_cli.init_checkpoint:
        runner.load(args_cli.init_checkpoint, load_cfg={"actor": True, "critic": True})
        # Restart the observation statistics.  The stand checkpoint saw a zero
        # command for ~3e8 samples, so its command std is 0 and the running
        # average would need ~1e9 walk samples to catch up: a 0.3 m/s command
        # was normalized to ~4 instead of ~0.9 and the policy overshot to 1 m/s.
        # With count 0 the first batch replaces mean/var, then they keep updating.
        # Between tasks with the same observation distribution (walk -> rough)
        # the reset is harmful: the first batch is near-identical reset states,
        # the tiny variance blows the inputs up, and a policy that walked falls
        # within 0.2 s and needs hundreds of iterations to recover.
        if not args_cli.keep_obs_norm:
            for model in (runner.alg.actor, runner.alg.critic):
                if hasattr(model.obs_normalizer, "count"):
                    model.obs_normalizer.count.zero_()
        with open(os.path.join(log_dir, "git_commit.txt"), "a") as stream:
            stream.write(f"init_checkpoint {os.path.abspath(args_cli.init_checkpoint)}\n")
            stream.write(f"keep_obs_norm {args_cli.keep_obs_norm}\n")
        print(f"[INFO] Initialized from {args_cli.init_checkpoint}")
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    runner.save(os.path.join(log_dir, "model_final.pt"))
    export_dir = os.path.join(log_dir, "exported")
    runner.export_policy_to_jit(path=export_dir, filename="policy.pt")
    runner.export_policy_to_onnx(path=export_dir, filename="policy.onnx")
    print(f"[INFO] Exported policy to {export_dir}")
    print(f"Training time: {round(time.time() - start, 2)} seconds")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
