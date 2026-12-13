"""Operator buttons, their reference leg motions and the leg / wheel action terms.

* ``climb`` command (2 dims, LT / RT): lift the left / right leg; LT+RT together is the
  small hop.  A rising edge starts that side's 0.4 s reference lift (``reference_offsets``).
* ``charge`` command (1 dim, teleop Shift / J): hold to crouch both legs; release stands
  back up (V4: ``jump = False``, no push-off).
* The Pi plays the same reference offsets on a press and adds them to the policy's leg
  action (``ClimbLegAction``, guidance 1).
* Training only: random presses, 10-20 ms control latency (``*Delayed`` action terms).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as mdp
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

WHEEL_BODIES = ["wheel_L", "wheel_R"]  # command[:, 0] = LT = left, command[:, 1] = RT = right

# -- reference lift (v1) ------------------------------------------------------------------
# Leg offsets from the nominal pose (dthigh, dcalf), started on the trigger's rising edge:
# a short push (axle 21 mm away from the body), a tuck (axle 42 mm toward the body), then
# a linear return.  Both sides started together is the small hop.
REF_EXTEND = (0.275, -0.6)
REF_TUCK = (-0.3, 0.6)
REF_T_PUSH = 0.02
REF_T_TUCK_END = 0.22
REF_T_END = 0.40
PHASE_CLIP_S = 0.6
REF_LOCKOUT_S = REF_T_END - 1.0e-3  # float slack on the accumulated phase
HOP_SYNC_S = 0.07  # both phases within this: a hop (random LT+RT presses are skewed up to 60 ms)


def reference_offsets(phase: torch.Tensor, style: str = "v1") -> torch.Tensor:
    """(N, 2) time since each side's press -> (N, 4) offsets thigh_L, calf_L, thigh_R, calf_R."""
    if style != "v1":
        raise ValueError(f"only the v1 reference is kept in V4 (got {style!r})")
    ext = torch.tensor(REF_EXTEND, device=phase.device)
    tuck = torch.tensor(REF_TUCK, device=phase.device)
    p = phase.unsqueeze(-1)  # (N, 2, 1)
    back = (1.0 - (p - REF_T_TUCK_END) / (REF_T_END - REF_T_TUCK_END)).clamp(0.0, 1.0)
    off = torch.where(p < REF_T_PUSH, ext, torch.where(p < REF_T_TUCK_END, tuck, tuck * back))
    off = torch.where(p < REF_T_END, off, torch.zeros_like(off))
    return off.reshape(-1, 4)


def is_hop(phase: torch.Tensor, sync_s: float = HOP_SYNC_S) -> torch.Tensor:
    """(N, 2) phases -> (N,) both sides running and started together."""
    return (phase < REF_T_END).all(dim=1) & ((phase[:, 0] - phase[:, 1]).abs() < sync_s)


def _keyframes(p: torch.Tensor, keys) -> torch.Tensor:
    """(N, 2) phase -> (N, 2, 2) linear interpolation of (dthigh, dcalf); 0 outside."""
    out = torch.zeros(*p.shape, 2, device=p.device)
    for (t0, a0, b0), (t1, a1, b1) in zip(keys[:-1], keys[1:]):
        w = ((p - t0) / (t1 - t0)).clamp(0.0, 1.0).unsqueeze(-1)
        seg = torch.tensor([a0, b0], device=p.device) * (1 - w) + torch.tensor([a1, b1], device=p.device) * w
        inside = ((p >= t0) & (p < t1)).unsqueeze(-1)
        out = torch.where(inside, seg, out)
    return out


# -- privileged ground scan under / ahead of the wheels -------------------------------------
def _wheel_scan(env: ManagerBasedRLEnv, sensor_name: str, robot_name: str = "robot"):
    """Per wheel: local (yaw-frame) ray offsets from the wheel and ground heights.

    Returns ``dx`` (N, 2, R), ``dy`` (N, 2, R), ``hit_z`` (N, R), ``wheel_z`` (N, 2).
    """
    sensor = env.scene.sensors[sensor_name]
    robot = env.scene[robot_name]
    if not hasattr(env, "_climb_wheel_ids"):
        env._climb_wheel_ids = robot.find_bodies(WHEEL_BODIES, preserve_order=True)[0]
    wheel_w = robot.data.body_pos_w[:, env._climb_wheel_ids]  # (N, 2, 3)
    q = yaw_quat(robot.data.root_quat_w)
    hits = sensor.data.ray_hits_w  # (N, R, 3)
    rel = hits.unsqueeze(1) - wheel_w.unsqueeze(2)  # (N, 2, R, 3)
    n, _, r, _ = rel.shape
    rel_b = quat_apply_inverse(q.repeat_interleave(2 * r, dim=0), rel.reshape(-1, 3)).reshape(n, 2, r, 3)
    hit_z = torch.nan_to_num(hits[..., 2], nan=-10.0, posinf=-10.0, neginf=-10.0)
    return rel_b[..., 0], rel_b[..., 1], hit_z, wheel_w[..., 2]


def _ground_under(dx, dy, hit_z):
    """Ground height under each wheel: highest hit within 4 cm of the contact point."""
    near = (dx.abs() < 0.04) & (dy.abs() < 0.04)
    z = torch.where(near, hit_z.unsqueeze(1).expand_as(dx), torch.full_like(dx, -10.0))
    z_max = z.max(dim=-1).values
    # Fallback (no ray close enough): nearest ray.
    nearest = (dx.square() + dy.square()).argmin(dim=-1, keepdim=True)
    z_near = torch.gather(hit_z.unsqueeze(1).expand_as(dx), -1, nearest).squeeze(-1)
    return torch.where(z_max > -9.0, z_max, z_near)


# -- LT / RT command -------------------------------------------------------------------------
class ClimbTriggerCommand(CommandTerm):
    """LT / RT (0/1 each).  In training, random presses (L, R or both, 0.2-0.5 s) with
    follow-up presses."""

    cfg: "ClimbTriggerCommandCfg"

    def __init__(self, cfg: "ClimbTriggerCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.trigger = torch.zeros(n, 2, device=dev)
        self.random_mode = torch.zeros(n, 2, device=dev)
        self.random_timer = torch.zeros(n, device=dev)
        self.random_elapsed = torch.zeros(n, device=dev)
        self.side_delay = torch.zeros(n, 2, device=dev)  # a human "LT+RT" is not simultaneous
        self.burst_timer = torch.zeros(n, device=dev)  # > 0: a follow-up press is pending
        self.recent_timer = torch.zeros(n, device=dev)
        self.phase = torch.full((n, 2), 10.0, device=dev)  # s since each side's reference lift started
        self.queued = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.metrics["press_any"] = torch.zeros(n, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self.trigger

    @property
    def phase_obs(self) -> torch.Tensor:
        """Time since each trigger's rising edge, 0 -> 1 over 0.6 s, 1 when idle (Pi: timer from the press)."""
        return self.phase.clamp(max=PHASE_CLIP_S) / PHASE_CLIP_S

    @property
    def recently_pressed(self) -> torch.Tensor:
        """1 while a trigger is held and for ``recent_s`` after release (lift + landing)."""
        return (self.recent_timer > 0.0).float()

    def _update_metrics(self):
        self.metrics["press_any"] += (self.trigger.max(dim=1).values > 0).float() * self._env.step_dt

    def _resample_command(self, env_ids: Sequence[int]):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        k = len(ids)
        start = torch.rand(k, device=self.device) < self.cfg.random_press_prob
        mode_id = torch.randint(0, 3 if self.cfg.allow_both else 2, (k,), device=self.device)  # 0 L, 1 R, 2 both
        mode = torch.stack([(mode_id != 1).float(), (mode_id != 0).float()], dim=1)
        self.random_mode[ids] = torch.where(start.unsqueeze(1), mode, self.random_mode[ids])
        dur = torch.empty(k, device=self.device).uniform_(*self.cfg.random_press_s)
        self.random_timer[ids] = torch.where(start, dur, self.random_timer[ids])
        self.random_elapsed[ids] = torch.where(start, torch.zeros_like(dur), self.random_elapsed[ids])
        self.side_delay[ids] = torch.where(start.unsqueeze(1), self._sample_skew(k), self.side_delay[ids])

    def _sample_skew(self, k: int) -> torch.Tensor:
        """(k, 2) per-side start delay: one random side is late by up to ``both_skew_s``."""
        skew = torch.rand(k, device=self.device) * self.cfg.both_skew_s
        late = torch.randint(0, 2, (k,), device=self.device)
        return torch.stack([skew * (late == 0), skew * (late == 1)], dim=1)

    def _start_random_press(self, mask: torch.Tensor):
        """Start a random L / R / both press now where ``mask``."""
        k = self.num_envs
        mode_id = torch.randint(0, 3 if self.cfg.allow_both else 2, (k,), device=self.device)
        mode = torch.stack([(mode_id != 1).float(), (mode_id != 0).float()], dim=1)
        dur = torch.empty(k, device=self.device).uniform_(*self.cfg.random_press_s)
        self.random_mode = torch.where(mask.unsqueeze(1), mode, self.random_mode)
        self.random_timer = torch.where(mask, dur, self.random_timer)
        self.random_elapsed = torch.where(mask, torch.zeros_like(dur), self.random_elapsed)
        self.side_delay = torch.where(mask.unsqueeze(1), self._sample_skew(k), self.side_delay)

    def _update_command(self):
        dt = self._env.step_dt
        # -- random presses (with follow-up bursts: double hops, L-R-L shuffles)
        due = (self.burst_timer > 0.0) & (self.burst_timer <= dt)
        self.burst_timer = (self.burst_timer - dt).clamp(min=0.0)
        self._start_random_press(due)
        on = (self.random_timer > 0.0).unsqueeze(1) & (self.random_elapsed.unsqueeze(1) >= self.side_delay)
        rnd = self.random_mode * on.float()
        ending = (self.random_timer > 0.0) & (self.random_timer <= dt)
        self.random_timer = (self.random_timer - dt).clamp(min=0.0)
        self.random_elapsed += dt
        follow = ending & (torch.rand(self.num_envs, device=self.device) < self.cfg.burst_prob)
        gap = torch.empty(self.num_envs, device=self.device).uniform_(*self.cfg.burst_gap_s)
        self.burst_timer = torch.where(follow, gap, self.burst_timer)
        new = rnd
        # A rising edge starts that side's reference lift.  An edge while the previous lift
        # is still running is queued (at most one) and starts it the moment the previous one
        # ends, so a fast double tap gives two lifts 0.4 s apart instead of restarting
        # mid-tuck.  Pi: the same rule on the press timer.
        edge = (new > 0.0) & (self.trigger <= 0.0)
        self.phase = self.phase + dt
        busy = self.phase < REF_LOCKOUT_S
        self.queued = self.queued | (edge & busy)
        start = (edge & ~busy) | (self.queued & ~busy)
        # A hop pressed while one leg is still lifting waits for that leg, so both legs
        # start together (otherwise LT then LT+RT gives two staggered lifts).
        both = (edge | self.queued).all(dim=1, keepdim=True) & busy.any(dim=1, keepdim=True)
        self.queued = self.queued | (both & edge)
        start = start & ~both
        self.queued = self.queued & ~start
        self.phase = torch.where(start, torch.zeros_like(self.phase), self.phase)
        self.trigger = new
        pressed = self.trigger.max(dim=1).values > 0.0
        self.recent_timer = torch.where(pressed, torch.full_like(self.recent_timer, self.cfg.recent_s), (self.recent_timer - dt).clamp(min=0.0))

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.trigger[ids] = 0.0
        self.recent_timer[ids] = 0.0
        self.phase[ids] = 10.0
        self.queued[ids] = False
        self.random_timer[ids] = 0.0
        self.burst_timer[ids] = 0.0
        return super().reset(env_ids)


@configclass
class ClimbTriggerCommandCfg(CommandTermCfg):
    class_type: type = ClimbTriggerCommand
    resampling_time_range: tuple[float, float] = (2.0, 5.0)
    recent_s: float = 0.6
    random_press_prob: float = 0.4
    random_press_s: tuple[float, float] = (0.2, 0.5)
    burst_prob: float = 0.0
    """After a random press is released, chance of another one ``burst_gap_s`` later (chains)."""
    burst_gap_s: tuple[float, float] = (0.1, 0.8)
    both_skew_s: float = 0.0
    """A "both" random press starts one side up to this much later (s)."""
    allow_both: bool = True
    """False: random presses are L or R only (no LT+RT hop)."""


# -- charge (hold to crouch) command ------------------------------------------------------------
EXTEND = (0.245, -0.60)
TUCK = (-0.305, 0.75)
CHARGE_STEP_S = 0.01
# (t after release, dthigh, dcalf): extension held, tuck, hold, return (only with jump = True).
CHARGE_KEYS = ((CHARGE_STEP_S, *EXTEND), (0.07, *EXTEND), (0.08, *TUCK), (0.16, *TUCK), (0.28, 0.0, 0.0))
CHARGE_END_S = CHARGE_KEYS[-1][0]
CHARGE_PHASE_CLIP_S = 0.6


class ChargeCommand(CommandTerm):
    """Held (0/1).  Policy observation: held, crouch level 0-1, time since release (0 -> 1 over 0.6 s)."""

    cfg: "ChargeCommandCfg"

    def __init__(self, cfg: "ChargeCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.held = torch.zeros(n, device=dev)
        self.level = torch.zeros(n, device=dev)
        self.release_level = torch.zeros(n, device=dev)
        self.phase = torch.full((n,), 10.0, device=dev)  # s since release
        self.hold_timer = torch.zeros(n, device=dev)
        self.metrics["charge_s"] = torch.zeros(n, device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self.held.unsqueeze(1)

    @property
    def obs(self) -> torch.Tensor:
        return torch.stack([self.held, self.level, self.phase.clamp(max=CHARGE_PHASE_CLIP_S) / CHARGE_PHASE_CLIP_S], dim=1)

    @property
    def active(self) -> torch.Tensor:
        """Crouching, or the release motion still running."""
        return (self.held > 0.0) | (self.phase < CHARGE_END_S)

    def _update_metrics(self):
        self.metrics["charge_s"] += self.held * self._env.step_dt

    def _resample_command(self, env_ids: Sequence[int]):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        k = len(ids)
        idle = (self.hold_timer[ids] <= 0.0) & (self.phase[ids] > 1.0)
        start = idle & (torch.rand(k, device=self.device) < self.cfg.press_prob)
        dur = torch.empty(k, device=self.device).uniform_(*self.cfg.press_s)
        self.hold_timer[ids] = torch.where(start, dur, self.hold_timer[ids])

    def _update_command(self):
        dt = self._env.step_dt
        new = (self.hold_timer > 0.0).float()
        self.hold_timer = (self.hold_timer - dt).clamp(min=0.0)
        released = (new <= 0.0) & (self.held > 0.0)
        self.release_level = torch.where(released, self.level, self.release_level)
        self.phase = torch.where(released, torch.zeros_like(self.phase), self.phase + dt)
        self.level = torch.where(new > 0.0, (self.level + dt / self.cfg.crouch_s).clamp(max=1.0), torch.zeros_like(self.level))
        self.held = new
        # Keep the climb term's posture gates open while crouching / standing back up.
        climb = self._env.command_manager.get_term(self.cfg.climb_command_name)
        climb.recent_timer = torch.where(self.active, torch.full_like(climb.recent_timer, climb.cfg.recent_s), climb.recent_timer)

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self.held[ids] = 0.0
        self.level[ids] = 0.0
        self.release_level[ids] = 0.0
        self.phase[ids] = 10.0
        self.hold_timer[ids] = 0.0
        return super().reset(env_ids)


@configclass
class ChargeCommandCfg(CommandTermCfg):
    class_type: type = ChargeCommand
    resampling_time_range: tuple[float, float] = (2.0, 5.0)
    climb_command_name: str = "climb"
    press_prob: float = 0.5
    press_s: tuple[float, float] = (0.15, 1.5)
    """Hold time (s): short presses are shallow crouches, >= ``crouch_s`` full ones."""
    crouch: tuple[float, float] = (-0.305, 0.75)
    """Full-depth (dthigh, dcalf) offset while held."""
    crouch_s: float = 0.35
    """Time to reach full depth while held (s)."""
    jump: bool = True
    """False: releasing stands back up (squat only), no push-off."""


def charge_offsets(term: ChargeCommand) -> torch.Tensor:
    """(N, 4) leg offsets thigh_L, calf_L, thigh_R, calf_R (both legs the same)."""
    dev = term.device
    crouch = torch.tensor(term.cfg.crouch, device=dev)
    held = term.held.unsqueeze(1) * term.level.unsqueeze(1) * crouch  # (N, 2)
    p = term.phase.unsqueeze(1)  # (N, 1)
    start = term.release_level.unsqueeze(1) * crouch
    if not term.cfg.jump:
        # Squat only: back up linearly from the crouch reached, over the hop's duration.
        rise = start * (1.0 - p / CHARGE_END_S).clamp(0.0, 1.0)
        off = torch.where(term.held.unsqueeze(1) > 0.0, held, torch.where(p < CHARGE_END_S, rise, torch.zeros_like(rise)))
        return off.repeat(1, 2)
    w = (p / CHARGE_STEP_S).clamp(0.0, 1.0)
    first = start * (1.0 - w) + torch.tensor(EXTEND, device=dev) * w
    rest = _keyframes(p, CHARGE_KEYS).squeeze(1)  # (N, 2); 0 before the first / after the last key
    after = torch.where(p < CHARGE_STEP_S, first, rest)
    off = torch.where(term.held.unsqueeze(1) > 0.0, held, torch.where(p < CHARGE_END_S, after, torch.zeros_like(after)))
    return off.repeat(1, 2)


# -- actions ---------------------------------------------------------------------------------------
class ClimbLegAction(mdp.JointPositionAction):
    """Joint position action + ``guidance_scale`` * (reference lift + crouch) offsets (rad)."""

    cfg: "ClimbLegActionCfg"

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        scale = getattr(self._env, "_climb_ref_scale", self.cfg.guidance_scale)
        if scale > 0.0:
            term = self._env.command_manager.get_term(self.cfg.command_name)
            self._processed_actions += scale * reference_offsets(term.phase, self.cfg.ref_style)
            if self.cfg.charge_command_name is not None:
                self._processed_actions += scale * charge_offsets(self._env.command_manager.get_term(self.cfg.charge_command_name))


@configclass
class ClimbLegActionCfg(mdp.JointPositionActionCfg):
    class_type: type = ClimbLegAction
    command_name: str = "climb"
    guidance_scale: float = 1.0
    ref_style: str = "v1"
    charge_command_name: str | None = None


class _DelayMixin:
    """Per env, the first ``d`` of the 4 physics substeps after a policy step still use
    the previous target (d ~ U{min..max_delay_substeps}, resampled on reset): Pi -> motor
    latency at 5 ms resolution."""

    def _delay_init(self):
        n = self.num_envs
        self._prev_target = None
        self._substep = 0
        self._delay = torch.zeros(n, 1, dtype=torch.long, device=self.device)

    def _delay_reset(self, env_ids):
        if not hasattr(self, "_delay"):
            self._delay_init()
        ids = slice(None) if env_ids is None else env_ids
        k = self.num_envs if env_ids is None else len(env_ids)
        self._delay[ids] = torch.randint(self.cfg.min_delay_substeps, self.cfg.max_delay_substeps + 1, (k, 1), device=self.device)
        if getattr(self, "_fresh", None) is not None:
            self._fresh[ids] = True

    def _fresh_prev(self):
        """After a reset there is no previous command: hold the new one."""
        fresh = getattr(self, "_fresh", None)
        if fresh is None:
            self._prev_target = self._processed_actions.clone()
        elif fresh.any():
            self._prev_target[fresh] = self._processed_actions[fresh]
        self._fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _delayed_target(self) -> torch.Tensor:
        cur = self.processed_actions
        if self._prev_target is None or self.cfg.max_delay_substeps == 0:
            return cur
        return torch.where(self._substep < self._delay, self._prev_target, cur)


class ClimbLegActionDelayed(_DelayMixin, ClimbLegAction):
    def process_actions(self, actions: torch.Tensor):
        if not hasattr(self, "_delay"):
            self._delay_reset(None)
        self._prev_target = self._processed_actions.clone()
        super().process_actions(actions)
        self._fresh_prev()
        self._substep = 0

    def apply_actions(self):
        self._asset.set_joint_position_target(self._delayed_target(), joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._delay_reset(env_ids)


@configclass
class ClimbLegActionDelayedCfg(ClimbLegActionCfg):
    class_type: type = ClimbLegActionDelayed
    min_delay_substeps: int = 0
    max_delay_substeps: int = 4


class JointVelocityActionDelayed(_DelayMixin, mdp.JointVelocityAction):
    def process_actions(self, actions: torch.Tensor):
        if not hasattr(self, "_delay"):
            self._delay_reset(None)
        self._prev_target = self._processed_actions.clone()
        super().process_actions(actions)
        self._fresh_prev()
        self._substep = 0

    def apply_actions(self):
        self._asset.set_joint_velocity_target(self._delayed_target(), joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._delay_reset(env_ids)


@configclass
class JointVelocityActionDelayedCfg(mdp.JointVelocityActionCfg):
    class_type: type = JointVelocityActionDelayed
    min_delay_substeps: int = 0
    max_delay_substeps: int = 4
