# Tancho V4 deployment spec

[中文](DEPLOY.md) | English

One policy covers: forward, back and turning (command limits 1.2 m/s and 1.5 rad/s; about 1.0 m/s in practice), holding position when the controls are released, left leg lift, right leg lift, a small hop when both are triggered together, and crouching while the crouch button is held (chassis about 11 cm off the ground), standing back up on release.

| Item | Value |
|---|---|
| Training | `TanchoV4-Train-v0`, iteration 399 (`train/model_399.pt`) |
| Files | `policy.pt` (TorchScript), `policy.onnx` (input [1, 34], output [1, 6], observation normalization included); SHA256 in `SHA256SUMS` |
| Rate | policy 50 Hz; motor loops as usual |
| **Wheel motors** | DM-H3510 velocity mode, **Kd = 1.0**, torque limit ±0.45 N·m |
| Leg motors | DM-J4310 position mode, Kp 20, Kd 0.2, ±12.5 N·m |

## Hardware

| Part | Details |
|---|---|
| Controller | Raspberry Pi 4, 5 V from a UBEC |
| Leg motors ×4 | DAMIAO DM-J4310-2EC V1.1 (hip, knee), XT30 2+2 |
| Wheel motors ×2 | DAMIAO DM-H3510, SHR 1.0 8-pin via the adapter board |
| IMU | USB-A to the Raspberry Pi |
| Communication | Dual-channel CANFD board, one CAN bus per leg |
| Battery | 6S 1000–1200 mAh FPV LiPo, 24 V |
| Power board | Custom PCB: XT60 in, XT30 to both legs and the UBEC |

The battery bay is about 85 × 40 × 40 mm (size to be confirmed); 6S 1000 or 1200 mAh FPV batteries both fit.

<img src="hardware/circuit.png" width="720" alt="System circuit and wiring">

System circuit and wiring (thesis figure 3.19; labels in Chinese)

<table>
<tr><th>Board</th><th>Purpose and connectors</th><th>Design</th><th>Installed</th></tr>
<tr><td>Power board</td><td>Distributes power and signals<br>XT60 in, XT30 to both legs<br>one branch to the UBEC</td><td><img src="hardware/power_board_design.jpg" width="240"></td><td><img src="hardware/power_board_installed.jpg" width="240"></td></tr>
<tr><td>Adapter board</td><td>Carries power and CAN<br>between leg and wheel motors<br>XT30 to SHR 1.0 8-pin</td><td><img src="hardware/adapter_board_design.jpg" width="240"></td><td><img src="hardware/adapter_board_installed.jpg" width="240"></td></tr>
</table>

## Input obs [34]

| index | Contents |
|---|---|
| 0–2 | IMU gravity direction (IMU frame; upright = (0, −1, 0)) |
| 3–5 | IMU angular velocity × 0.25 |
| 6–8 | Velocity command (vx, 0, yaw), vx ±1.2 m/s, yaw ±1.5 rad/s |
| 9–10 | Wheel speed × 0.05 |
| 11–16 | Previous action (after clip, without offsets) |
| 17–20 | Leg angle − nominal (−0.50, +0.87) |
| 21–24 | Leg speed × 0.05 |
| 25–26 | Left, right leg lift triggered (0 / 1) |
| 27–28 | Time since left, right leg lift started: min(t, 0.6) / 0.6; 1 when idle |
| 29–30 | Wheel odometry 2·clip(0.03614·(q_wheel − q_hold), ±0.5); whenever the command is non-zero, set q_hold = q_wheel every step |
| 31–33 | Crouch: [held 0/1, depth level, time since release min(t, 0.6)/0.6] |

## Each step (every 0.02 s)

| Order | What to do |
|---|---|
| 1 | Read the IMU, motors and operator input |
| 2 | Update the leg-lift / hop timers |
| 3 | Update the crouch depth |
| 4 | Build the 34 inputs → policy → 6 outputs a, clip to ±1 |
| 5 | Leg target angle = nominal + 0.6 × a[0:4] + leg-lift offset + crouch offset |
| 6 | Wheel target speed = 52.36 × a[4:6] rad/s |

### Parameters (tied to training; changing them means retraining)

These are the settings used in simulation (Isaac / MuJoCo). They have not been verified on the real robot and may need adjusting.

| Item | Value |
|---|---|
| Control period | 0.02 s (50 Hz) |
| One leg lift | 0.4 s; offset from `reference_lift_table.csv` (row k = time k × 0.02 s) |
| Leg-lift timer input | min(t, 0.6) / 0.6; 1 when idle (phase = 10 s at boot) |
| Pressed again mid-motion | Queued once, starts when the current one ends |
| Small hop | Both sides triggered together; if one side is still moving, both wait |
| Crouch button held | offset = level × (−0.45, +1.10); level += 0.02/0.45 per step, max 1 |
| t s after crouch release | offset = level at release × (−0.45, +1.10) × max(0, 1 − t/0.28) |

Leg lift / hop implementation (s = left or right):

```
edge[s]   = pressed[s] and not pressed_prev[s]   # pressed = left / right leg-lift trigger
phase[s] += 0.02
busy[s]   = phase[s] < 0.399
queued[s] = queued[s] or (edge[s] and busy[s])
start[s]  = (edge[s] or queued[s]) and not busy[s]

# Hop: both sides want to start but one is still moving -> both wait
if (edge[L] or queued[L]) and (edge[R] or queued[R]) and (busy[L] or busy[R]):
    queued[L] = queued[L] or edge[L]
    queued[R] = queued[R] or edge[R]
    start[L] = start[R] = False

if start[s]:
    queued[s] = False
    phase[s]  = 0
```

How moves are triggered (button mapping, threshold) and any crouch cool-down are up to the robot side; they do not affect the policy.

## Robot bring-up order

Steps 1–3 are done on the robot (Raspberry Pi); there is no code for them in this repo.

1. Write a subscriber for the IMU and all motor feedback; check the readings and that the rate is steady.
2. With the robot propped up, check each leg and wheel motor's direction, and the wheel odometry sign.
3. Check the policy output is clipped to ±1 before converting to motor commands.
4. Only then run the RL policy: stand still 60 s → light push → left / right leg lift → crouch → small hop → slow forward, back and turning → faster. **Do not push it during a leg lift or hop; it slides on slopes.**

## Self-check

- `reference_io.json`: 8 observations with their actions; `python check_reference_io.py` checks that `policy.pt` / `policy.onnx` match within 1e-4 (measured 2026-12-11: torch 1.8e-7, onnx 2.4e-7).
- `obs[11:17]` holds the clipped a, **without** leg-lift / crouch offsets.
- MuJoCo (needs `mujoco`, `torch`): `python evaluate_stand_mujoco.py --checkpoint policy.pt --output-dir out --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12` (wheel Kd, crouch depth and timing default to V4); the robot model is `robot/Tancho_v3.urdf` next to the script (deploy package) or `source/tancho_v4_lab/tancho_v4_lab/assets/robots/Tancho_v3/urdf/Tancho_v3.urdf` in the repo. `pass_no_fall` must be `true`; the wheels slip in MuJoCo (about 0.25 m displacement), so `pass_drift` being `false` is expected.
