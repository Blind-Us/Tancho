# AGENTS.md：接手 Tancho V4

給第一次接手的人或 AI 代理（Codex、Antigravity、Claude Code、Cursor 等）。先讀這份，細節再點連結。回覆使用者用繁體中文。

## 1. 專案在做什麼

Tancho V4 是 6 自由度的雙輪足機器人：每側一個髖、一個膝、一個輪。目標是用強化學習（RL）讓它站穩、行走、抬腳、小跳、深蹲，再放到實機的 Raspberry Pi 上跑。

各部分怎麼接起來：

```mermaid
flowchart LR
    U["機器人模型<br>URDF"] --> T["訓練環境<br>tasks/"]
    T --> R["訓練<br>train.py"]
    R --> P["policy<br>policy.pt / .onnx"]
    P --> M["MuJoCo 檢查"]
    M --> D["部署到實機<br>DEPLOY.md"]
```

| 部分 | 在哪 | 說明 |
|---|---|---|
| 機器人模型 | `source/tancho_v4_lab/tancho_v4_lab/assets/robots/Tancho_v3/` | URDF 結構見 [`../Tancho_v3/README.md`](../Tancho_v3/README.md) |
| 訓練環境 | `source/tancho_v4_lab/tancho_v4_lab/tasks/` | 6 個檔，見下方檔案表 |
| 訓練輸出 | `logs/rsl_rl/tancho_v4/` | 不進 git |
| 已發佈的 policy | `releases/tancho_v4/` | 34 維輸入、6 維輸出、50 Hz |
| 部署規格 | [`releases/tancho_v4/DEPLOY.md`](releases/tancho_v4/DEPLOY.md) | 輸入定義、每一步的計算、實機配置 |

## 2. 怎麼用 skill

repo 附了一個訓練監看 skill，有兩份：[`../.claude/skills/tancho-training-monitor/`](../.claude/skills/tancho-training-monitor/SKILL.md)（Claude Code）和 [`../.agents/skills/tancho-training-monitor/`](../.agents/skills/tancho-training-monitor/SKILL.md)（Codex，多一個 `agents/openai.yaml`）。兩份 `SKILL.md` 必須保持相同，改一份就要複製到另一份。

| 項目 | 內容 |
|---|---|
| 做什麼 | 訓練前檢查、啟動訓練、每 100 iter 回報、驗收 |
| 什麼時候用 | 要「訓練」「跑一下」「看訓練」「驗收」「play」時 |
| Claude Code | 在 repo 裡開啟就會自動載入 |
| Codex | 在 repo 裡開啟就會自動載入（`.agents/skills/`） |
| 其他代理 | 直接讀 `SKILL.md` 照做 |

範例請求：「用 tancho-training-monitor，從 V4 接續訓練 400 iter，每 100 iter 回報，結束後跑完整評估。」

## 3. 標準流程

在 `Tancho_v4_simready/` 下執行：

```bash
bash scripts/setup_tancho_v4_isaac_lab_env.sh       # 第一次：建立 conda 環境 env_isaaclab（中途要使用者自己接受 Isaac Sim EULA）
conda activate env_isaaclab
pip install -e source/tancho_v4_lab
python scripts/list_envs.py                         # 應列出 TanchoV4-Train-v0、TanchoV4-Play-v0
python scripts/zero_agent.py --headless --task TanchoV4-Train-v0 --num_envs 8 --max_steps 200   # 要印出 ZERO_AGENT_GATE status=passed
python scripts/train.py --headless                  # 從頭訓練
python scripts/train.py --headless --resume         # 從 V4 接續
python scripts/play.py                              # Isaac Sim 鍵盤操作
python scripts/export.py --checkpoint <checkpoint 路徑>
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint releases/tancho_v4/policy.pt --output-dir <輸出資料夾> --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12
```

完整評估：`bash releases/tancho_v4/eval/eval_full.sh <run> <iter> <tag>`（約 9–15 分鐘，結果在 `logs/v4_eval/<tag>/`）。參數與 V4 參考結果見 [`README.zh.md` 6. 評估](README.zh.md#6-評估)。

## 4. 檔案

| 檔案 | 內容 |
|---|---|
| `tasks/__init__.py` | 註冊 task；新 task 在這裡加 |
| `tasks/env_cfg.py` | 觀測、動作、獎勵、隨機化、Train / Play 設定 |
| `tasks/mdp.py` | 自訂獎勵、觀測、事件、終止函式 |
| `tasks/skills.py` | 抬腳、小跳、深蹲的命令與參考動作 |
| `tasks/scene.py` | 機器人、IMU、感測器、地形 |
| `tasks/ppo_cfg.py` | RSL-RL PPO 設定 |
| `releases/tancho_v4/policy.pt`、`.onnx` | V4 policy，觀測正規化已包含在內 |
| `releases/tancho_v4/config.json` | 部署參數 |
| `releases/tancho_v4/reference_io.json`、`check_reference_io.py` | 8 組參考輸入輸出與檢查腳本，誤差要 < 1e-4 |
| `releases/tancho_v4/reference_lift_table.csv` | 抬腳、小跳的參考動作表 |
| `releases/tancho_v4/SHA256SUMS` | 檔案校驗 |
| `releases/tancho_v4/train/model_399.pt` | 訓練 checkpoint，`--resume` 用 |
| `releases/lqr/` | LQR 對照 |
