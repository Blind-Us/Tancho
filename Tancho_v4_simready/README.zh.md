# Tancho V4 Isaac Lab 訓練工程

Tancho 的 Isaac Lab / RSL-RL 訓練環境，task 套件是 `tancho_v4_lab`（機器人模型仍是模擬用的 V3 URDF）；V4 部署檔在 [`releases/tancho_v4/`](releases/tancho_v4/)。

English: [README.en.md](README.en.md)

## 交給 AI 接手

把下面任一段複製給 AI 代理（Codex、Claude Code、Antigravity、Cursor 等），它會照 [`AGENTS.md`](AGENTS.md) 接手。

訓練監看 skill 兩種版本都附在 repo：Claude Code 用 [`.claude/skills/tancho-training-monitor`](../.claude/skills/tancho-training-monitor/SKILL.md)，Codex 用 [`.agents/skills/tancho-training-monitor`](../.agents/skills/tancho-training-monitor/SKILL.md)，在 repo 裡開啟都會自動載入。

接手訓練：

```text
請 clone https://github.com/Blind-Us/Tancho ，先讀 Tancho_v4_simready/AGENTS.md。
照裡面的步驟用安裝腳本建立環境，再跑 list_envs 和 zero_agent 確認環境正常。
回報結果後先停下，等我下一步指示。
```

部署檢查（不需要 GPU）：

```text
請從 https://github.com/Blind-Us/Tancho/releases/tag/v4.0 下載 Tancho_v4_deploy.zip 並解壓，
用 sha256sum -c SHA256SUMS 確認檔案，照 DEPLOY.md 的「自我檢查」跑 MuJoCo 檢查，回報結果。
```

## 1. 安裝

照首頁的[2.2 自行訓練](../README.md#22-自行訓練需-nvidia-gpu)安裝。

- 安裝腳本 `scripts/setup_tancho_v4_isaac_lab_env.sh` 會建立 conda 環境 `env_isaaclab`（Python 3.11），用 pip 安裝 Isaac Sim 5.1.0，用 git 把 Isaac Lab 下載到 `~/IsaacLab` 並切到驗證過的版本後安裝，再裝 rsl-rl-lib 與 `requirements.txt`，最後裝 torch 2.7.0+cu128（RTX 50 系列需要）並用 GPU 跑一次測試。環境名稱與 Isaac Lab 位置可用 `ENV_NAME`、`INSTALL_ROOT`（或 `ISAACLAB_DIR`）改。安裝 Isaac Lab 時會詢問是否接受 EULA，要在一般終端機自己輸入 `Yes`。git 只有這一步需要。
- `conda activate` 出現「Run 'conda init' before 'conda activate'」：執行 `conda init bash` 後重開終端機。conda 要求接受頻道使用條款（Terms of Service）時，請自己看過再接受。
- 驗證過的版本：Python 3.11、Isaac Sim 5.1.0、Isaac Lab（isaaclab 0.54.4）、torch 2.7.0+cu128、rsl-rl-lib 5.0.1。

## 2. V4 task

| Task | 用途 |
|---|---|
| `TanchoV4-Train-v0` | 訓練用，4096 個環境，含隨機化與推擾 |
| `TanchoV4-Play-v0` | Play、匯出檢查與評估用，1 個機器人 |

環境定義在 [`source/tancho_v4_lab/tancho_v4_lab/tasks/`](source/tancho_v4_lab/tancho_v4_lab/tasks/)：

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 註冊上面兩個 task |
| `env_cfg.py` | 觀測、動作、獎勵、隨機化，Train / Play 設定 |
| `mdp.py` | 自訂的獎勵、觀測、事件、終止函式 |
| `skills.py` | 按鍵命令、參考動作、含延遲的動作項 |
| `scene.py` | 機器人、IMU、感測器、地形 |
| `ppo_cfg.py` | RSL-RL PPO 設定 |

要訓練自己的環境，可以在 `env_cfg.py` 繼承 `TanchoV4EnvCfg` 改設定，再到 `tasks/__init__.py` 照同樣格式註冊一個新的 task 名稱，之後各腳本的 `--task` 都能用。

V3 時期的其他 task（只有輪子、站立、行走、爬台階、跳躍等）已從這裡移除，需要時可從 git tag `v3-final`（`Tancho_v3_simready/source/tancho_v3_lab/tancho_v3_lab/tasks/staged/`）或精簡前的 commit `d480b6d`（`Tancho_v4_simready/source/tancho_v4_lab/tancho_v4_lab/tasks/staged/`）取回。

## 3. 訓練

### 訓練前

```mermaid
flowchart LR
    A["1. 進入環境"] --> C["2. list_envs"]
    C --> D["3. zero_agent"]
    D -- 失敗 --> X["檢查安裝"]
    X --> C
    D -- 通過 --> G["4. 訓練"]
    G --> P["5. play<br>export"]
    P --> K["6. 評估"]
    K -- 不滿意 --> T["調參"]
    T --> G
```

依序執行。8 GB 顯示卡同時只能跑一個 Isaac Sim：跑 zero_agent、訓練、Play 或評估前，先用 `nvidia-smi` 確認沒有其他 Isaac Sim 在佔用顯存，否則會出現 CUDA out of memory。


```bash
# 1. 進入環境：進到本資料夾（之後所有指令都在這裡執行；已經在裡面就不用 cd），啟用安裝時建立的 conda 環境（安裝時用 ENV_NAME 改過名稱就用那個名稱）
cd Tancho_v4_simready
conda activate env_isaaclab

# 2. 確認 task 有註冊：應列出 TanchoV4-Train-v0 與 TanchoV4-Play-v0
python scripts/list_envs.py

# 3. zero agent 檢查，最後應印出 ZERO_AGENT_GATE status=passed（說明見下方；沒印出就是失敗，即使程式結束了）
python scripts/zero_agent.py --headless --task TanchoV4-Train-v0 --num_envs 8 --max_steps 200
```

**zero agent 檢查做什麼**：不載 policy，所有動作給 0，把訓練用的 task 開 8 個環境跑 200 步。它確認 task 設定、機器人 URDF、接觸感測器和動作項都能正常建立並推進模擬。過程中會印出關節與動作的對應、機器人總質量（應約 2.62 kg）與重心相對輪軸的位置，最後統計各終止原因的次數。沒有 policy 時機器人在 1 秒內就會倒，這是正常的；預設門檻不看倒地，只要中途沒有報錯就印 `status=passed`。在花幾十分鐘訓練之前先跑它，可以在幾十秒內抓到安裝或 task 檔的錯誤。換成自己的 task 時把 `--task` 改掉即可。

4–6 的指令分別在下面的「開始訓練」、[4. Play](#4-play鍵盤操作)、[5. 匯出 policy](#5-匯出-policy)、[6. 評估](#6-評估)。

### 開始訓練

預設就是 V4 的設定（`TanchoV4-Train-v0`、4096 個環境、400 iter、seed 69）：

```bash
python scripts/train.py --headless            # 從頭訓練
python scripts/train.py --headless --resume   # 從 V4（releases/tancho_v4/train/model_399.pt）接續
```

`train.py` 的參數：

| 參數 | 預設值 | 作用 |
|---|---|---|
| `--task` | `TanchoV4-Train-v0` | 要訓練的 task，可換成自己註冊的 |
| `--num_envs` | `4096` | 平行環境數，越多越快也越吃顯存 |
| `--max_iterations` | `400` | 訓練幾個 iter |
| `--seed` | `69` | 隨機種子 |
| `--resume` | 關 | 從 V4 訓練好的權重繼續訓練，不用從零開始 |
| `--init_checkpoint` | 無 | 從指定的 checkpoint 接著練 |
| `--keep_obs_norm` | 關 | 沿用 checkpoint 的觀測正規化，接續訓練時要加 |
| `--headless` | 關 | 不開視窗，訓練建議加 |
| `--device` | `cuda:0` | 用哪張 GPU |
| `--experiment_name` | `tancho_v4` | 輸出資料夾名稱 |
| `--run_name` | 無 | 加在 run 資料夾名稱裡 |
| `--logger` | `tensorboard` | 紀錄方式：tensorboard、wandb、neptune |

觀測正規化是把每個輸入縮放到相近範圍的數值，存在 checkpoint 裡；加 `--keep_obs_norm` 就沿用它、不重新計算。從其他 checkpoint 接續訓練：`--init_checkpoint <檔案> --keep_obs_norm`。

輸出在 `logs/rsl_rl/tancho_v4/<日期_時間>_<run_name>_<commit>/`（沒給 `--run_name` 時是 `<日期_時間>_<commit>`；task 原始碼或 `train.py` 有未 commit 的修改時 commit 後面加 `-dirty`，沒有 git 時是 `nogit`，都不影響訓練）。裡面有每 50 iter 一個的 `model_<iter>.pt`、最後一個 iter 的 checkpoint（400 iter 時是 `model_399.pt`）、`model_final.pt`、`exported/policy.pt` 與 `policy.onnx`，以及 `params/` 下的完整設定。`logs/` 不進 git，用 `tensorboard --logdir logs/rsl_rl` 查看。

組合範例：

```bash
# 顯存不夠時減少環境數
python scripts/train.py --headless --num_envs 1024

# 訓練自己註冊的 task，輸出到另一個資料夾
python scripts/train.py --headless --task <你的 task> --experiment_name <資料夾名稱>

# 從某個 checkpoint 接著練 200 iter，沿用它的觀測正規化
python scripts/train.py --headless --init_checkpoint <你的 checkpoint 路徑> --keep_obs_norm --max_iterations 200
```

環境與 PPO 設定裡的任何值也可以直接在指令後面覆寫，例如 `env.rewards.overspeed.weight=-2.0` 或 `agent.algorithm.learning_rate=1e-4`。

## 4. Play（鍵盤操作）

需要 Isaac Sim 視窗，不能加 `--headless`。

```bash
python scripts/play.py
```

**參數**

| 參數 | 預設值 | 作用 |
|---|---|---|
| `--checkpoint` | `releases/tancho_v4/policy.pt` | 要操作的 policy |
| `--task` | `TanchoV4-Play-v0` | 要用的 task，可換成自己註冊的 |
| `--terrain` | task 預設（平地） | `flat` 平地、`rough` 0–2 cm 起伏 |
| `--no-fast` | 關 | 改用慢速檔位（最快 0.6 m/s） |

**按鍵操作（先用滑鼠點一下 Isaac Sim 視窗）**

| 按鍵 | 動作 |
|---|---|
| W / S | 前進 / 後退（按住） |
| A / D | 左轉 / 右轉（按住） |
| 1 / 2 / 3 | 速度檔位：慢 / 中 / 快 |
| Q | 收左腳 |
| E | 收右腳 |
| Q + E | 小跳 |
| Shift 或 J | 按住深蹲，放開站回 |
| R | 重置 |

## 5. 匯出 policy

把訓練出的 checkpoint 匯出成 `policy.pt`（TorchScript）與 `policy.onnx`，觀測正規化已包含在內，只用 CPU、不開 Isaac Sim：

```bash
python scripts/export.py --checkpoint <你的 checkpoint 路徑>
```

checkpoint 在訓練輸出的 run 資料夾裡，也就是 `logs/rsl_rl/<experiment_name>/<run 資料夾>/model_<iter>.pt`；匯出的兩個檔會寫到同一個 run 資料夾下的 `exported/`（會覆蓋訓練結束時自動匯出的同名檔）。

## 6. 評估

**完整評估（一行跑完）**：

```bash
bash releases/tancho_v4/eval/eval_full.sh releases/tancho_v4/train 399 m399
```

| 參數 | 意思 |
|---|---|
| `run` | 放 `model_<iter>.pt` 的資料夾（訓練的 run 資料夾，或 `releases/tancho_v4/train`） |
| `iter` | checkpoint 編號，例如 `399` |
| `tag` | 結果資料夾名稱，結果在 `logs/v4_eval/<tag>/` |

約 9–15 分鐘。V4 的參考結果：MuJoCo 技能 0/7 倒、1.2 m/s 約 1.00、按鍵中被推 19/990 倒、Isaac 標稱 0/6 倒（漂移 6.5 cm）、雜訊 0/12 倒。

**個別測試**：

訓練完可以跑的測試，把 `<你的 policy.pt>`、`<你的 task>` 換成自己的；每個測試用不同的輸出資料夾（`logs/` 不進 git）：

| 測試 | 測什麼 |
|---|---|
| MuJoCo 站立與按鍵 | 站 20 秒並依序按各按鍵，會不會倒 |
| MuJoCo 推擾 | 被推 0.5 m/s 後能否站穩 |
| MuJoCo 雜訊與延遲 | 加感測器雜訊和 20 ms 延遲後的站立 |
| MuJoCo 速度追蹤 | 1.2 m/s 前進後停車的追速與漂移 |
| MuJoCo 按鍵壓力測試 | 大量隨機按鍵組合的倒地次數 |
| Isaac 站立 | 零命令站 60 秒的位移與偏航 |

```bash
# MuJoCo 站立與按鍵（不需要 Isaac，結果在 logs/eval/stand/summary.json）
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <你的 policy.pt> --output-dir logs/eval/stand --duration 20 --presses LT:3,RT:6,LT+RT:9,CHG:12

# MuJoCo 推擾
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <你的 policy.pt> --output-dir logs/eval/push --duration 30 --push-time 10 --push-vel 0.5

# MuJoCo 雜訊與延遲
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <你的 policy.pt> --output-dir logs/eval/noise --duration 60 --obs-noise --latency-ms 20

# MuJoCo 速度追蹤
python releases/tancho_v4/evaluate_stand_mujoco.py --checkpoint <你的 policy.pt> --output-dir logs/eval/speed --duration 30 --cmd 0:1.2:0,8:0:0 --obs-noise --latency-ms 20

# MuJoCo 按鍵壓力測試（加 --push 0.5 同時推擾）
python releases/tancho_v4/eval/press_sweep.py --checkpoint <你的 policy.pt> --out logs/eval/sweep

# Isaac 站立（加 --obs-noise --latency-substeps 4 測雜訊與 20 ms 延遲）
python releases/tancho_v4/eval/isaac_stand.py --headless --task <你的 task> --checkpoint <你的 policy.pt> --num 6 --out logs/eval/isaac_stand
```

怎麼看結果：MuJoCo 結果在 `summary.json`，`pass_no_fall` 是沒有倒；`pass_drift` 是站立位移 < 5 cm，MuJoCo 輪子會打滑，V4 本身也是 `false`（約 0.25 m），所以主要看 `pass_no_fall`；`pass_all` 是兩者都過。V4 的參考數字見 [`releases/tancho_v4/SIM2SIM.md`](releases/tancho_v4/SIM2SIM.md)。只訓練幾個 iteration 的 policy 還不會站，這些測試一開始就倒是正常的。

MuJoCo 腳本的馬達與按鍵參數預設就是 V4；`isaac_stand.py` 的 `--task` 要用 Play 版的 task（V4 是 `TanchoV4-Play-v0`）。
