#!/usr/bin/env python3
"""Zero-command standing drift in Isaac, N envs at once: planar drift and heading drift.

    python isaac_stand.py --headless --checkpoint policy.pt --num 6 --duration 60 --obs-noise --latency-substeps 4 --out dir
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="TanchoV4-Play-v0")
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--num", type=int, default=6)
parser.add_argument("--duration", type=float, default=60.0)
parser.add_argument("--latency-substeps", type=int, default=0)
parser.add_argument("--obs-noise", action="store_true")
parser.add_argument("--terrain", choices=["default", "flat", "rough"], default="flat")
parser.add_argument("--yaw-loop", default="", help="kp,kd,max_wz: deploy-side heading loop on the wheel differential")
parser.add_argument("--track", type=float, default=0.25)
parser.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import tancho_v4_lab.tasks  # noqa: E402,F401


def yaw_of(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num, use_fabric=True)
cfg.episode_length_s = max(cfg.episode_length_s, args.duration + 1.0)
if args.terrain != "default":
    from tancho_v4_lab.tasks.scene import TERRAIN, make_terrain, play_generator
    cfg.scene.terrain = make_terrain(play_generator(TERRAIN, args.terrain, 1.0, size=16.0), max_init_level=None)
if args.latency_substeps:
    for term in (cfg.actions.leg_pos, cfg.actions.wheel_vel):
        term.min_delay_substeps = term.max_delay_substeps = args.latency_substeps
if args.obs_noise:
    cfg.observations.policy.enable_corruption = True
cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
cfg.commands.base_velocity.rel_standing_envs = 1.0
r = cfg.commands.base_velocity.ranges
r.lin_vel_x = r.lin_vel_y = r.ang_vel_z = (0.0, 0.0)
env = gym.make(args.task, cfg=cfg)
core = env.unwrapped
robot = core.scene["robot"]
policy = torch.jit.load(str(args.checkpoint.resolve()), map_location=core.device).eval()
obs, _ = env.reset()
wheel_ids = robot.find_joints(["joint_wheel_L", "joint_wheel_R"], preserve_order=True)[0]
q_hold = robot.data.joint_pos[:, wheel_ids].clone()
xy0 = robot.data.root_pos_w[:, :2].clone()
yaw_prev = yaw_of(robot.data.root_quat_w)
yaw_acc = torch.zeros_like(yaw_prev)
steps = math.ceil(args.duration / core.step_dt)
disp_hist, yaw_hist, odom_hist, fwd_hist = [], [], [], []
fell = torch.zeros(args.num, dtype=torch.bool, device=core.device)
for k in range(steps):
    with torch.inference_mode():
        act = policy(obs["policy"]).clone()
        if args.yaw_loop:
            kp, kd, mx = (float(x) for x in args.yaw_loop.split(","))
            od = (robot.data.joint_pos[:, wheel_ids] - q_hold) * 0.03614
            e = (od[:, 1] - od[:, 0]) / args.track
            gz = robot.data.root_ang_vel_b[:, 2]
            wz = (-kp * e - kd * gz).clamp(-mx, mx)
            dw = wz * (args.track / 2) / 0.03614 / 52.3598776
            act = act.clamp(-1, 1)
            act[:, 4] -= dw
            act[:, 5] += dw
        obs, _, term, trunc, _ = env.step(act)
    fell |= term
    y = yaw_of(robot.data.root_quat_w)
    d = y - yaw_prev
    yaw_acc += torch.atan2(torch.sin(d), torch.cos(d))
    yaw_prev = y
    disp_hist.append((robot.data.root_pos_w[:, :2] - xy0).norm(dim=-1).cpu().numpy())
    yaw_hist.append(yaw_acc.cpu().numpy().copy())
    odom_hist.append(((robot.data.joint_pos[:, wheel_ids] - q_hold) * 0.03614).cpu().numpy())
    fwd_hist.append(((robot.data.root_pos_w[:, :2] - xy0) * torch.stack([torch.cos(yaw_of(robot.data.root_quat_w)), torch.sin(yaw_of(robot.data.root_quat_w))], -1)).sum(-1).cpu().numpy())
D, Y = np.array(disp_hist), np.degrees(np.array(yaw_hist))
f = fell.cpu().numpy()
res = dict(checkpoint=str(args.checkpoint), noise=args.obs_noise, latency_substeps=args.latency_substeps, duration=args.duration,
           fell=[bool(x) for x in f],
           max_drift_m=[float(x) for x in D.max(0)], end_drift_m=[float(x) for x in D[-1]],
           max_abs_yaw_deg=[float(x) for x in np.abs(Y).max(0)], end_yaw_deg=[float(x) for x in Y[-1]])
args.out.mkdir(parents=True, exist_ok=True)
(args.out / "isaac_stand.json").write_text(json.dumps(res, indent=1))
np.savez(args.out / "isaac_stand_trace.npz", disp=D, yaw_deg=Y, odom=np.array(odom_hist), fwd=np.array(fwd_hist))
print("ISAAC_STAND", json.dumps(dict(fell=int(f.sum()), max_drift_cm=[round(100 * x, 1) for x in res["max_drift_m"]],
                                    max_yaw_deg=[round(x, 1) for x in res["max_abs_yaw_deg"]])))
env.close()
simulation_app.close()
