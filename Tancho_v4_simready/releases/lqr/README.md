# LQR 與 V4 RL 比較（MuJoCo）

LQR（線性二次調節器）是傳統控制：把機器人在站姿附近線性化，算出增益矩陣 K，控制量 u = −K·x。這裡在同一個 MuJoCo 環境、同一套測試，比較 LQR 和 V4 的 RL policy（[`../tancho_v4/policy.pt`](../tancho_v4/policy.pt)）。只需要 CPU。

## 執行

```bash
pip install -r ../../../requirements-sim2sim.txt   # 含 mujoco、numpy、torch、scipy、matplotlib
cd Tancho_v4_simready/releases/lqr
bash run_compare.sh      # 約 25 s（24 核），結果寫在 results/TABLE.md 與比較圖
```

## 結果（2026-12-13）

| 測試 | LQR 標稱 | V4 標稱 | LQR 雜訊 + 20 ms | V4 雜訊 + 20 ms |
|---|---|---|---|---|
| 初始俯仰 ±1–10° | 全過 | 全過 | 全過 | 全過 |
| ±10° 恢復時間 | 0.10 s | 3.9 / 4.3 s | 0.12 / 0.11 s | 4.8 / 4.8 s |
| 50 ms 推力：通過 / 失敗 | 80 / 90 N | 39 / 40 N | 50 / 55 N | 34 / 36 N |
| 前進 0.3 m/s（實際） | 0.31 m/s | 0.23 m/s | 0.30 m/s | 0.21 m/s |
| 偏航 1.0 rad/s（實際） | 1.00 rad/s | 1.12 rad/s | 1.00 rad/s | 1.08 rad/s |
| 最低控制頻率 | 50 Hz | 25 Hz | 50 Hz | 25 Hz |
| 站立 60 s 最大位移 | 2.5 cm | 62.5 cm | 2.9 cm | 102.7 cm |
| +0.5 m/s 速度擾動回穩 | 1.9 s | 8.8 s | 1.9 s | 9.1 s |

怎麼看：

- LQR 只會在站姿附近平衡；V4 policy 同時要會行走、抬腳、小跳、深蹲（見 [`../tancho_v4/README.md`](../tancho_v4/README.md)），單看站立平衡指標 LQR 較好。
- LQR 的機身高度與線速度取自模擬器真值，RL 只用實機量得到的觀測；輪端介面也不同（LQR 直接輸出力矩，RL 輸出輪速目標、Kd 1.0）。
- V4 的站立位移大，是 MuJoCo 圓柱輪接觸打滑造成的，Isaac 裡同一個 policy 只有約 6.5 cm（見 [`../tancho_v4/README.md`](../tancho_v4/README.md)）。

## 檔案

| 檔案 | 用途 |
|---|---|
| `run_compare.sh` | 入口：LQR、V4 各跑標稱與雜訊兩組，產生比較表 |
| `suite.py` | 測試集：初始俯仰、三種命令、50 ms 推力、降頻、60 s 站立、速度擾動 |
| `tancho_mj.py` | 共用 MuJoCo 環境，模型與 V4 訓練用的 URDF 相同 |
| `lqr_full.py` | LQR：對完整 MuJoCo 模型線性化（21 狀態）、離散 Riccati |
| `lqr_design.py` | 簡化模型的平衡點設計，`lqr_full.py` 求平衡點時使用 |
| `gains_full_v2.json` | LQR 增益（1 kHz） |
| `gains_full_v2_50Hz.json` | 同權重、20 ms 週期的增益 |
| `tune.py` / `rate_redesign.py` | 權重搜尋 / 各控制頻率重新設計增益 |
| `compare.py` | 產生比較表與比較圖 |

輸出寫在 `runs/`、`results/`（不進 git）。
