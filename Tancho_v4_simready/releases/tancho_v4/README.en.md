# Tancho V4 Policy

[中文](README.md) | English

The V4 policy (34 inputs, 6 outputs, 50 Hz) and its deployment files.

## 1. Training results

Training setup: task `TanchoV4-Train-v0`, 4096 environments, 400 iterations, seed 69; iteration 399 is used.

| Test | Result |
|---|---|
| Isaac, flat stand 60 s, nominal ×6 | 0 falls, yaw 7°, drift 6.5 cm |
| Isaac, flat stand 60 s, noise + 20 ms ×12 | 0–2 falls, median yaw 12°, median drift 8.6 cm |
| MuJoCo, flat stand 60 s, noise ×6 | no falls, median yaw 8° |
| Left / right leg lift clearance | 48 / 49 mm |
| Small hop, both wheels off ground | 44 mm |
| Crouch, lowest chassis height | 11.2 cm |
| 1.2 m/s command ×3 | about 1.00 m/s actual, no falls |
| 0.3 m/s, 1.5 rad/s, mixed commands | no falls |
| Buttons while driving, 1530 combinations | 3 falls (0.2%) |
| Pushed ±0.5 m/s during buttons, 990 combinations | 19 falls (1.9%) |

Except for Isaac nominal, all tests add observation noise and 20 ms latency. More MuJoCo tests (Chinese): [`SIM2SIM.md`](SIM2SIM.md).

## 2. Deploy to the robot

Parts, circuit and boards: [Hardware in `DEPLOY.en.md`](DEPLOY.en.md#hardware).

### Steps

1. Check the files: `sha256sum -c SHA256SUMS`.
2. Check in MuJoCo on a computer first (run from `Tancho_v4_simready/`, no Isaac needed):

   ```bash
   python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint releases/tancho_v4/policy.pt --output-dir <output folder> --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12
   ```

3. Copy `policy.pt` (or `policy.onnx`), `config.json`, `reference_lift_table.csv` and `reference_io.json` to the Raspberry Pi, and run the 8 inputs in `reference_io.json` to confirm the policy output error is below 1e-4.
4. Connect the robot side to this interface:

   | Item | Value |
   |---|---|
   | Input | 34 values; observation normalization is inside the policy |
   | Output | 6 values, clipped to ±1: 4 legs, 2 wheels |
   | Rate | 50 Hz |
   | Leg target | nominal + 0.6 × output + leg-lift / crouch offset |
   | Wheel target speed | 52.36 × output rad/s |
   | Wheel motors | DM-H3510 velocity mode, Kd 1.0, ±0.45 N·m |
   | Leg motors | DM-J4310 position mode, Kp 20, Kd 0.2, ±12.5 N·m |
   | Velocity command | vx ±1.2 m/s, yaw ±1.5 rad/s |
   | Crouch | offset (−0.45, +1.10) rad, full depth in 0.45 s |

5. Before running RL, check three things on the robot (Raspberry Pi). The team does this on the robot; there is no code for it in this repo:
   - write a subscriber for the IMU and all motor feedback, and check the readings;
   - with the robot propped up, check each motor's direction and the wheel odometry sign;
   - check the policy output is clipped to ±1.
6. RL bring-up order: stand still 60 s → light push → left / right leg lift → crouch → small hop → slow forward, back and turning → faster.
7. The meaning of every input, and the leg-lift and crouch calculations, are in [`DEPLOY.en.md`](DEPLOY.en.md).

## 3. Files

| File | Purpose |
|---|---|
| `policy.pt` / `policy.onnx` | V4 policy (TorchScript / ONNX) |
| `config.json` | Deployment parameters |
| `DEPLOY.md` / `DEPLOY.en.md` | Full deployment spec and hardware |
| `hardware/` | Circuit diagram and board images |
| `reference_io.json`, `check_reference_io.py` | Reference inputs and outputs, and the check script |
| `reference_lift_table.csv` | Reference motion table for leg lifts and the hop |
| `SHA256SUMS` | File checksums |
| `evaluate_stand_mujoco.py` | MuJoCo check |

`train/model_399.pt`, `eval/` and `SIM2SIM.md` are for training and evaluation; see the [SimReady README](../../README.en.md).
