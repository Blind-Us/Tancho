#!/usr/bin/env python3
"""Drive the V4 policy with the keyboard.

    python scripts/play.py                       # TanchoV4-Play-v0, releases/tancho_v4/policy.pt
    python scripts/play.py --checkpoint <policy.pt> [--task <Task>] [--no-fast]

Click the Isaac Sim viewport first so it has keyboard focus, then:

  W / S      forward / backward   (hold)
  A / D      turn left / right    (hold)
  1 / 2 / 3  speed level: slow / medium / fast
  R          reset the robot

LT / RT and the charge button on the keyboard (hold):

  Q          LT: lift the left leg
  E          RT: lift the right leg
  Q + E      LT+RT: small hop
  SHIFT / J  charge button: crouch while held, stand back up on release
             (not SPACE: Isaac Sim's play / pause key)

``--terrain flat|rough`` picks one 16 m tile (rough = 0-2 cm bumps); default: the
task's own ground (Play: flat).

Speed levels are inside the training ranges (vx +/-1.2 m/s, yaw rate +/-1.5 rad/s).
Releasing every key commands zero, i.e. stand still.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="TanchoV4-Play-v0", help="registered task (default: TanchoV4-Play-v0; your own task works if it has the same commands)")
parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parents[1] / "releases/tancho_v4/policy.pt", help="exported TorchScript policy.pt (default: V4)")
parser.add_argument("--terrain", choices=("flat", "rough"), default=None, help="one 16 m tile: flat, or rough (0-2 cm bumps)")
parser.add_argument("--max-tilt-deg", type=float, default=None, help="reset only beyond this body tilt (default: the task's 15 deg / 35 deg while a trigger is pressed)")
parser.add_argument("--guidance", type=float, default=1.0, help="reference-lift injection scale (the Pi uses 1)")
parser.add_argument("--camera-height", type=float, default=0.9, help="Fixed world-space camera height in m")
parser.add_argument("--fast", action=argparse.BooleanOptionalAction, default=True, help="speed levels up to 1.2 m/s / 1.5 rad/s (default on; --no-fast for the slow levels)")
parser.add_argument("--camera-distance", type=float, default=1.4, help="Horizontal follow distance in m")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if getattr(args, "headless", False):
    sys.exit("play.py is driven from the keyboard and needs the Isaac Sim window; run it without --headless.")
simulation_app = AppLauncher(args).app

import carb  # noqa: E402
import gymnasium as gym  # noqa: E402
import omni.appwindow  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import tancho_v4_lab.tasks  # noqa: E402,F401

# (vx m/s, yaw rate rad/s) per speed level
SPEED_LEVELS = {"KEY_1": (0.2, 0.5), "KEY_2": (0.4, 0.8), "KEY_3": (0.6, 1.0)}
if args.fast:
    SPEED_LEVELS = {"KEY_1": (0.4, 0.6), "KEY_2": (0.8, 1.0), "KEY_3": (1.2, 1.5)}
MOVE_KEYS = {"W": (1, 0), "S": (-1, 0), "A": (0, 1), "D": (0, -1)}
# Not SPACE: in the Isaac Sim window it toggles timeline play / pause.
TRIGGER_KEYS = {
    "Q": (1.0, 0.0),
    "E": (0.0, 1.0),
    "J": (1.0, 1.0),
    "LEFT_SHIFT": (1.0, 1.0),
    "RIGHT_SHIFT": (1.0, 1.0),
    "SHIFT": (1.0, 1.0),
}
# With a charge command (V4) these are the charge button instead of LT+RT.
CHARGE_KEYS = ("J", "LEFT_SHIFT", "RIGHT_SHIFT", "SHIFT")


class WasdKeyboard:
    def __init__(self):
        self.held: set[str] = set()
        self.vx_max, self.wz_max = SPEED_LEVELS["KEY_2"]
        self.reset_requested = False
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_event)

    def _on_event(self, event, *args, **kwargs) -> bool:
        # CHAR events carry the typed character as a plain str; only key press/release matter here.
        if event.type not in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_RELEASE):
            return True
        name = event.input if isinstance(event.input, str) else event.input.name
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if name in MOVE_KEYS or name in TRIGGER_KEYS or name in CHARGE_KEYS:
                self.held.add(name)
                print(f"[teleop] {name} down", flush=True)
            elif name in SPEED_LEVELS:
                self.vx_max, self.wz_max = SPEED_LEVELS[name]
                print(f"[teleop] speed level: vx {self.vx_max} m/s, yaw {self.wz_max} rad/s", flush=True)
            elif name == "R":
                self.reset_requested = True
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self.held.discard(name)
        return True

    def command(self) -> tuple[float, float]:
        moves = [MOVE_KEYS[k] for k in self.held if k in MOVE_KEYS]
        fwd = sum(m[0] for m in moves)
        turn = sum(m[1] for m in moves)
        return fwd * self.vx_max, turn * self.wz_max

    def triggers(self, charge_mode: bool = False) -> tuple[float, float]:
        keys = [k for k in self.held if k in TRIGGER_KEYS and not (charge_mode and k in CHARGE_KEYS)]
        lt = max((TRIGGER_KEYS[k][0] for k in keys), default=0.0)
        rt = max((TRIGGER_KEYS[k][1] for k in keys), default=0.0)
        return lt, rt


def main() -> None:
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1, use_fabric=True)
    cfg.episode_length_s = 1.0e6  # no time-out reset while driving
    cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
    cfg.commands.base_velocity.rel_standing_envs = 0.0
    ranges = cfg.commands.base_velocity.ranges
    ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.0, 0.0)
    is_climb = hasattr(cfg.commands, "climb")
    if is_climb:
        from tancho_v4_lab.tasks.scene import TERRAIN, make_terrain, play_generator

        # Only the keyboard presses the triggers.
        cfg.commands.climb.random_press_prob = 0.0
        cfg.actions.leg_pos.guidance_scale = args.guidance
        if args.terrain:
            gen = play_generator(TERRAIN, args.terrain, 0.0 if args.terrain == "flat" else 1.0, size=16.0)
            cfg.scene.terrain = make_terrain(gen, max_init_level=None)
    if args.max_tilt_deg is not None and getattr(cfg.terminations, "tilt", None) is not None:
        import math

        params = cfg.terminations.tilt.params
        params["limit_angle"] = math.radians(args.max_tilt_deg)
        if "limit_angle_lift" in params:
            params["limit_angle_lift"] = max(params["limit_angle_lift"], math.radians(args.max_tilt_deg))
    env = gym.make(args.task, cfg=cfg)
    core = env.unwrapped
    command = core.command_manager.get_term("base_velocity")
    climb = core.command_manager.get_term("climb") if is_climb else None
    charge = core.command_manager.get_term("charge") if hasattr(cfg.commands, "charge") else None
    policy = torch.jit.load(str(args.checkpoint.resolve()), map_location=core.device).eval()
    keys = WasdKeyboard()
    print(__doc__, flush=True)

    def update_camera() -> None:
        """Follow the robot in XY while keeping camera and target heights fixed."""
        x, y = core.scene["robot"].data.root_pos_w[0, :2].tolist()
        d = args.camera_distance / (2.0**0.5)
        core.sim.set_camera_view(
            eye=[x + d, y + d, args.camera_height],
            target=[x, y, 0.16],
        )

    obs, _ = env.reset()
    update_camera()
    while simulation_app.is_running():
        start = time.time()
        if keys.reset_requested:
            keys.reset_requested = False
            obs, _ = env.reset()
        vx, wz = keys.command()
        with torch.inference_mode():
            command.vel_command_b[0] = torch.tensor([vx, 0.0, wz], device=core.device)
            if climb is not None:
                # Refresh the trigger every step while held. Squat tasks clamp their
                # reference phase at full depth until the key is released.
                # (Inside inference mode: the term's buffers become inference tensors.)
                lt, rt = keys.triggers(charge_mode=charge is not None)
                if lt or rt:
                    climb.random_mode[0] = torch.tensor([lt, rt], device=core.device)
                    climb.random_timer[0] = 1.5 * core.step_dt
            if charge is not None and any(k in keys.held for k in CHARGE_KEYS):
                # Hold to crouch; the release ends the timer and starts the jump.
                charge.hold_timer[0] = 1.5 * core.step_dt
            obs, _, term, _, _ = env.step(policy(obs["policy"]))
        update_camera()
        if bool(term[0]):
            print("[teleop] fell over (tilt > 15 deg or body contact); reset", flush=True)
        # Real time: one 0.02 s policy step per 0.02 s of wall clock.
        time.sleep(max(0.0, core.step_dt - (time.time() - start)))
    env.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        code = 1
    if code:
        # Isaac Sim's shutdown can swallow the exit status, so leave with it directly.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    simulation_app.close()
