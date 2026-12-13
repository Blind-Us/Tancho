# Tancho V4 Policy

中文 | [English](README.en.md)

34 維輸入、6 維輸出、50 Hz 的 V4 policy 與部署檔。

## 1. 訓練成果

訓練設定：task `TanchoV4-Train-v0`，4096 環境，400 iter，seed 69，採用第 399 iter。

| 測試 | 結果 |
|---|---|
| Isaac 平地站 60 s，標稱 ×6 | 0 倒，偏航 7°，位移 6.5 cm |
| Isaac 平地站 60 s，雜訊 + 20 ms ×12 | 0–2 倒，偏航中位 12°，位移中位 8.6 cm |
| MuJoCo 平地站 60 s，雜訊 ×6 | 不倒，偏航中位 8° |
| 左 / 右抬腳離地 | 48 / 49 mm |
| 小跳兩輪離地 | 44 mm |
| 深蹲底盤最低 | 11.2 cm |
| 1.2 m/s 命令 ×3 | 實際約 1.00 m/s，不倒 |
| 0.3 m/s、1.5 rad/s、混合命令 | 不倒 |
| 邊走邊按 1530 組合 | 3 倒（0.2%） |
| 按鍵中被推 ±0.5 m/s，990 組合 | 19 倒（1.9%） |

除了 Isaac 標稱，其餘都是 MuJoCo 或 Isaac 加觀測雜訊與 20 ms 延遲。更多 MuJoCo 測試見 [`SIM2SIM.md`](SIM2SIM.md)。

## 2. 部署到實機

實機的元件、電路與電路板見 [`DEPLOY.md` 的實機配置](DEPLOY.md#實機配置)。

### 步驟

1. 驗證檔案：`sha256sum -c SHA256SUMS`。
2. 先在電腦上用 MuJoCo 檢查（在 `Tancho_v4_simready/` 下執行，不需要 Isaac）：

   ```bash
   python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint releases/tancho_v4/policy.pt --output-dir <輸出資料夾> --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12
   ```

3. 把 `policy.pt`（或 `policy.onnx`）、`config.json`、`reference_lift_table.csv`、`reference_io.json` 放到樹莓派，用 `reference_io.json` 的 8 組輸入確認 policy 輸出誤差小於 1e-4。
4. 實機端照下面的介面接上：

   | 項目 | 值 |
   |---|---|
   | 輸入 | 34 維，觀測正規化已包含在 policy 內 |
   | 輸出 | 6 維，clip 到 ±1：4 腿、2 輪 |
   | 頻率 | 50 Hz |
   | 腿目標 | 標稱 + 0.6 × 輸出 + 抬腳 / 深蹲偏移 |
   | 輪目標速 | 52.36 × 輸出 rad/s |
   | 輪馬達 | DM-H3510 速度模式，Kd 1.0，±0.45 N·m |
   | 腿馬達 | DM-J4310 位置模式，Kp 20、Kd 0.2，±12.5 N·m |
   | 速度命令 | vx ±1.2 m/s，yaw ±1.5 rad/s |
   | 深蹲 | 偏移 (−0.45, +1.10) rad，0.45 s 蹲到底 |

5. 上 RL 之前，先在實機端（樹莓派）確認三件事；這部分由團隊在實機上完成，本 repo 沒有對應程式：
   - 寫一個 subscriber 訂閱 IMU 與所有馬達回授，確認讀值正常；
   - 架高確認每顆馬達的正負方向與輪里程正負號；
   - 確認 policy 輸出 clip 到 ±1。
6. 上 RL 的順序：原地站 60 秒 → 輕推 → 左 / 右抬腳 → 深蹲 → 小跳 → 低速前進後退轉向 → 再加速。
7. 輸入每一格的定義、抬腳與深蹲的計算見 [`DEPLOY.md`](DEPLOY.md)。

## 3. 檔案

| 檔案 | 用途 |
|---|---|
| `policy.pt` / `policy.onnx` | V4 policy（TorchScript / ONNX） |
| `config.json` | 部署參數 |
| `DEPLOY.md` / `DEPLOY.en.md` | 完整部署規格、實機配置（中 / 英） |
| `hardware/` | 電路圖與電路板圖片 |
| `reference_io.json`、`check_reference_io.py` | 參考輸入輸出與檢查腳本 |
| `reference_lift_table.csv` | 收腳、小跳的參考動作表 |
| `SHA256SUMS` | 檔案校驗 |
| `evaluate_stand_mujoco.py` | MuJoCo 檢查 |

`train/model_399.pt`、`eval/`、`SIM2SIM.md` 是訓練與評估用，見 [SimReady README](../../README.zh.md)。
