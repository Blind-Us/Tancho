---
name: tancho-training-monitor
description: 啟動、監看、診斷與驗收 Tancho Isaac Lab / RSL-RL 訓練。使用者說「訓練」「train」「跑一下」「看訓練」「驗收」「play」，或要求沒過就自己改參數重訓時使用。
---

# Tancho 訓練監看

## 位置

- 在 repo 的 `Tancho_v4_simready/` 下執行；log、checkpoint、評估結果寫在 `logs/`（不進 git）。
- conda 環境 `env_isaaclab`。
- 任務定義在 `source/tancho_v4_lab/tancho_v4_lab/tasks/`（`env_cfg.py`、`mdp.py`、`skills.py`、`scene.py`、`ppo_cfg.py`，說明見 `README.zh.md` §2）。V4 訓練任務是 `TanchoV4-Train-v0`，Play 是 `TanchoV4-Play-v0`；新任務在 `tasks/__init__.py` 註冊。

## 環境設定要點

- 部署介面是 34 維觀測、6 維動作、50 Hz；actor 只能用實機量得到的訊號。
- asset 一律用 `JointDriveCfg(drive_type="force")`。

## 訓練前檢查

1. `python -m py_compile` 檢查改過的檔案。
2. `python scripts/list_envs.py` 確認任務有註冊。
3. `python scripts/zero_agent.py --headless --task <任務> --num_envs 8 --max_steps 200`，要印出 `ZERO_AGENT_GATE status=passed`。

## 啟動與監看

- 用 `scripts/train.py`（預設即 V4 設定；`--resume` 從 V4 接續）。換任務接續加 `--init_checkpoint <model.pt> --keep_obs_norm`。
- 背景執行，每個 run 一份 log：
  ```bash
  nohup python scripts/train.py --headless --task <任務> \
      > logs/rsl_rl/<name>_train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
  echo $!
  ```
- 用 PID 等待（`while kill -0 <PID>; do sleep 30; done`），不要用 `pgrep -f`。
- 每 100 iter 回報：Mean reward、episode 長度、`time_out` 比例、主要失敗原因、ETA。注意 `Traceback`、`Error`、`CUDA`、`Killed`。

## 驗收

- V4 完整評估：`bash releases/tancho_v4/eval/eval_full.sh <run> <iter> <tag>`（約 15 分鐘：MuJoCo 技能與 1.2 m/s、按鍵中被推 990 組、Isaac 站立標稱與雜訊；結果在 `logs/v4_eval/<tag>/`）。
- MuJoCo 單次：`releases/tancho_v4/evaluate_stand_mujoco.py`。
- 不要只看 reward：也要看姿勢、單一失敗原因是否獨大、驗收指標有沒有變差。
- `train.py` 會把 commit 寫進 run 名稱與 `git_commit.txt`（有未 commit 修改時標 `-dirty`），不會擋訓練。
