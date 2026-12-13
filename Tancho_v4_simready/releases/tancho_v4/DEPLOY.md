# Tancho V4 部署規格

中文 | [English](DEPLOY.en.md)

同一個 policy 包含：前進後退與轉向（命令上限 1.2 m/s、1.5 rad/s；實際最高約 1.0 m/s）、放開按鍵後原地停住、左抬腳、右抬腳、左右同時觸發小跳、按住深蹲鍵深蹲（底盤離地約 11 cm），放開後站回。

| 項目 | 值 |
|---|---|
| 訓練 | `TanchoV4-Train-v0`，第 399 iter（`train/model_399.pt`） |
| 檔案 | `policy.pt`（TorchScript）、`policy.onnx`（輸入 [1, 34]、輸出 [1, 6]，觀測正規化已包含在內），SHA256 在 `SHA256SUMS` |
| 頻率 | policy 50 Hz；馬達迴路照常 |
| **輪馬達** | DM-H3510 速度模式，**Kd = 1.0**，扭力上限 ±0.45 N·m |
| 腿馬達 | DM-J4310 位置模式，Kp 20、Kd 0.2，±12.5 N·m |

## 實機配置

| 元件 | 內容 |
|---|---|
| 主控 | Raspberry Pi 4，UBEC 供 5 V |
| 腿馬達 ×4 | 達妙 DM-J4310-2EC V1.1（髖、膝），XT30 2+2 |
| 輪馬達 ×2 | 達妙 DM-H3510，經轉接板接 SHR 1.0 8-pin |
| IMU | USB-A 接樹莓派 |
| 通訊 | 雙路 CANFD 控制板，左右腿各一路 CAN |
| 電池 | 6S 1000–1200 mAh FPV 鋰電池，24 V |
| 分電盤 | 自製 PCB：XT60 輸入，XT30 分送兩腿與 UBEC |

電池倉約 85 × 40 × 40 mm（尺寸待確認），6S 1000 或 1200 mAh 的 FPV 電池都放得進去。

<img src="hardware/circuit.png" width="720" alt="系統電路與配線架構">

系統電路與配線架構（論文圖 3.19）

<table>
<tr><th>電路板</th><th>用途與接頭</th><th>設計圖</th><th>實機安裝</th></tr>
<tr><td>分電盤</td><td>分配供電與訊號<br>XT60 輸入，XT30 分送兩腿<br>一路接 UBEC</td><td><img src="hardware/power_board_design.jpg" width="240"></td><td><img src="hardware/power_board_installed.jpg" width="240"></td></tr>
<tr><td>轉接板</td><td>傳遞腿部與輪端馬達的<br>電源及 CAN<br>XT30 轉 SHR 1.0 8-pin</td><td><img src="hardware/adapter_board_design.jpg" width="240"></td><td><img src="hardware/adapter_board_installed.jpg" width="240"></td></tr>
</table>

## 輸入 obs [34]

| index | 內容 |
|---|---|
| 0–2 | IMU 重力方向（IMU 座標系，直立時 = (0, −1, 0)） |
| 3–5 | IMU 角速度 × 0.25 |
| 6–8 | 速度命令 (vx, 0, yaw)，vx ±1.2 m/s、yaw ±1.5 rad/s |
| 9–10 | 輪速 × 0.05 |
| 11–16 | 上一步 action（clip 後，不含偏移量） |
| 17–20 | 腿角 − 標稱 (−0.50, +0.87) |
| 21–24 | 腿速 × 0.05 |
| 25–26 | 左、右抬腳是否觸發中（0 / 1） |
| 27–28 | 左、右抬腳開始後經過的時間：min(t, 0.6) / 0.6，閒置時為 1 |
| 29–30 | 輪里程 2·clip(0.03614·(q_wheel − q_hold), ±0.5)；只要命令不為 0，每步都設 q_hold = q_wheel |
| 31–33 | 蹲下：[按住 0/1，深度 level，放開後經過時間 min(t, 0.6)/0.6] |

## 每一步（每 0.02 s）

| 順序 | 做什麼 |
|---|---|
| 1 | 讀 IMU、馬達、操作輸入 |
| 2 | 更新抬腳 / 小跳的計時 |
| 3 | 更新深蹲的深度 |
| 4 | 組成 34 維輸入 → policy → 6 維輸出 a，clip 到 ±1 |
| 5 | 腿目標角 = 標稱 + 0.6 × a[0:4] + 抬腳偏移 + 深蹲偏移 |
| 6 | 輪目標速 = 52.36 × a[4:6] rad/s |

### 參數（跟訓練綁定，改了要重訓）

以下為模擬中（Isaac / MuJoCo）的設定，實機效果尚未驗證，可能需要調整。

| 項目 | 值 |
|---|---|
| 控制週期 | 0.02 s（50 Hz） |
| 抬腳一次 | 0.4 s，偏移查 `reference_lift_table.csv`（第 k 列 = 第 k × 0.02 s） |
| 抬腳計時輸入 | min(t, 0.6) / 0.6，閒置時為 1（開機時 phase = 10 s） |
| 動作中再按 | 排隊一次，做完再開始 |
| 小跳 | 左右同時觸發；有一邊還在動就兩邊一起等 |
| 深蹲鍵按住 | 偏移 = level × (−0.45, +1.10)，level 每步 +0.02/0.45，最多 1 |
| 深蹲放開後 t 秒 | 偏移 = 放開時 level × (−0.45, +1.10) × max(0, 1 − t/0.28) |

抬腳 / 小跳的實作（s = 左或右）：

```
edge[s]   = pressed[s] and not pressed_prev[s]   # pressed = 左 / 右抬腳觸發
phase[s] += 0.02
busy[s]   = phase[s] < 0.399
queued[s] = queued[s] or (edge[s] and busy[s])
start[s]  = (edge[s] or queued[s]) and not busy[s]

# 小跳：兩邊都想開始，但有一邊還在動 → 兩邊都等
if (edge[L] or queued[L]) and (edge[R] or queued[R]) and (busy[L] or busy[R]):
    queued[L] = queued[L] or edge[L]
    queued[R] = queued[R] or edge[R]
    start[L] = start[R] = False

if start[s]:
    queued[s] = False
    phase[s]  = 0
```

觸發方式（按鍵對應、門檻）與深蹲冷卻由實機端自行決定，不影響 policy。

## 上實機的順序

步驟 1–3 在實機端（樹莓派）完成，本 repo 沒有對應程式。

1. 先寫一個 subscriber，訂閱 IMU 與所有馬達的回授，確認讀值正常、頻率穩定。
2. 架高，逐一確認各腳、輪子馬達的正負方向，以及輪里程的正負號。
3. 確認 policy 輸出有 clip 到 ±1，再換算成馬達命令。
4. 以上都確認後才接上 RL policy：原地站 60 s → 輕推 → 左 / 右抬腳 → 蹲下 → 小跳 → 低速前進後退轉向 → 再加速。**不要在抬腳或跳的時候推它；斜坡會溜。**

## 自我檢查

- `reference_io.json`：8 組 obs 與對應 actions，`python check_reference_io.py` 檢查 `policy.pt` / `policy.onnx` 誤差要 < 1e-4（2026-12-11 實測：torch 1.8e-7、onnx 2.4e-7）。
- `obs[11:17]` 存的是 clip 後的 a，**不含**抬腳 / 蹲下偏移。
- MuJoCo 模擬（需要 `mujoco`、`torch`）：`python evaluate_stand_mujoco.py --checkpoint policy.pt --output-dir out --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12`（輪子 Kd、深蹲深度與時間等參數的預設就是 V4），機器人模型自動使用同資料夾的 `robot/Tancho_v3.urdf`（部署包）或 repo 裡的 `source/tancho_v4_lab/tancho_v4_lab/assets/robots/Tancho_v3/urdf/Tancho_v3.urdf`。`pass_no_fall` 要是 `true`；MuJoCo 輪子會打滑（位移約 0.25 m），`pass_drift` 為 `false` 屬正常。
