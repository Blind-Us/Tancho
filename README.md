# Tancho V4：6 自由度雙輪足機器人

中文 | [English](README.en.md)

Tancho 名稱源自日文的丹頂鶴（タンチョウ），以丹頂鶴修長、在關節處反向彎折的反曲腿為意象，設計成雙輪足機器人：每側由髖關節、反曲的膝關節與輪端構成，共 6 個致動關節。機身上的 Raspberry Pi 4 執行強化學習（RL）策略；策略在 Isaac Lab 以 PPO 訓練，再移植到 MuJoCo 做跨模擬器（sim2sim）驗證。

![Tancho V4](docs/assets/renders/Tancho_wetland.jpg)

---

## 1. 機構設計

整體由中央機身、左右兩組反曲腿部及輪端馬達構成，以 Autodesk Fusion 建立組立模型。配置上依操作頻率與受損風險分區：樹莓派運算模組位於機身頂部，開關、樹莓派電源接線槽與電池抽屜位於機身後側，電路板鎖固區與擴充凹槽位於機身前端，腿部由機身兩側延伸至輪端。

腿部連桿延續丹頂鶴反曲腿的輪廓：由機身側的髖關節向下延伸，在膝部反向彎折，再連接至輪端馬達。髖部至膝部的上段連桿以三角形鏤空移除材料，並保留斜向肋條連接上下兩端。

電池安裝在機身後端的抽屜內，抽屜的固定利用 3D 列印件本身的彈性變形做成卡榫。運算模組由上而下分為三層：最上層為橘色滑蓋，中間為樹莓派，最下層為散熱鰭片；鬆開前端兩顆固定螺絲，模組即可沿導引結構向前滑動，再向上提起。

整體採直連式配線，並在膝部與輪端馬達之間設置一塊小型轉接電路板。輪組由3D列印輪芯與TPU輪胎組成。

<table>
<tr>
<td align="center"><img src="docs/assets/renders/Tancho_overall.png" width="280" alt="全機斜視"><br>全機斜視</td>
<td align="center"><img src="docs/assets/renders/rib_fixed.png" width="280" alt="腿部側面"><br>腿部側面</td>
<td align="center"><img src="docs/assets/renders/detail_switch.png" width="280" alt="後緣開關側"><br>後緣開關側</td>
</tr>
<tr>
<td align="center"><img src="docs/assets/renders/pi_front.png" width="280" alt="電腦模組前側"><br>電腦模組前側</td>
<td align="center"><img src="docs/assets/renders/detail_front_mount.png" width="280" alt="機身前端外觀"><br>機身前端外觀</td>
<td align="center"><img src="docs/assets/renders/wheel_core_tpu.png" width="280" alt="輪芯與TPU輪胎"><br>輪芯與TPU輪胎</td>
</tr>
</table>

- [`CAD/`](CAD/)：V4 CAD。Fusion 360（F3Z）與 STEP 原檔放在 [Release v4.0](https://github.com/Blind-Us/Tancho/releases/tag/v4.0) 附件；完整渲染圖與說明見 [`CAD/README.md`](CAD/README.md)。
- [`Tancho_v3/`](Tancho_v3/)：模擬用的 V3 模型（URDF、MuJoCo XML、meshes），V4 policy 也是在這份模型上訓練與驗證的。MuJoCo 開啟方式見 [`MUJOCO使用說明.md`](Tancho_v3/MUJOCO使用說明.md)。

## 2. 強化學習

依用途二選一，兩者互不依賴：只要部署或驗證現成的 policy 看 2.1；要自己訓練或修改環境看 2.2。

### 2.1 部署現成 policy（不需 GPU）

給要放到實機或在 MuJoCo 驗證的人：下載部署包即可，不需要 clone repo，也不需要 Isaac。

從 GitHub Release v4.0 下載 **[`Tancho_v4_deploy.zip`](https://github.com/Blind-Us/Tancho/releases/download/v4.0/Tancho_v4_deploy.zip)**（約 5 MB），解壓後即可單獨使用：

| 檔案 | 內容 |
|---|---|
| `policy.pt`、`policy.onnx` | V4 策略（34 維輸入、6 維輸出、50 Hz） |
| `DEPLOY.md`、`DEPLOY.en.md`、`config.json` | 部署規格與參數 |
| `hardware/` | 電路圖與電路板圖片 |
| `reference_io.json` | 8 組參考輸入輸出，確認 policy 誤差 < 1e-4 |
| `reference_lift_table.csv` | 收腳、小跳、深蹲的參考動作表 |
| `check_reference_io.py` | 用 `reference_io.json` 檢查 policy |
| `evaluate_stand_mujoco.py`、`robot/` | MuJoCo 自我檢查腳本，與模擬用的 V3 URDF、meshes |
| `README.txt`、`SHA256SUMS` | 簡短說明、包內所有檔案的 SHA256 |

在解壓後的資料夾驗證（需要 Python 3.10–3.12，驗證過 3.11；3.13 以上沒有對應的 torch 2.7.0）：

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.13.0 numpy==1.26.0 onnx==1.22.0
sha256sum -c SHA256SUMS                  # 每個檔案都要 OK
python check_reference_io.py             # 要印出 PASS
python evaluate_stand_mujoco.py --checkpoint policy.pt --output-dir out --duration 20 \
  --presses LT:3,RT:6,LT+RT:9,CHG:12
```

腳本的馬達與按鍵參數預設就是 V4（輪子 Kd 1.0、深蹲 -0.45 / 1.10 rad 0.45 s、放開後站回不跳）。結果在 `out/summary.json`：`pass_no_fall` 要是 `true`。MuJoCo 的輪子會打滑，位移約 0.25 m，所以 `pass_drift`、`pass_all` 是 `false` 屬正常（Isaac 裡約 6.5 cm）。

### 2.2 自行訓練（需 NVIDIA GPU）

給要重新訓練、Play 或修改環境的人：需要 clone 整個 repo。

**前置需求（請自行安裝）**

- NVIDIA GPU 與驅動（驗證過：RTX 5060 Laptop、驅動 580.196.07、CUDA 13.0）
- Ubuntu 24.04
- conda（Miniconda 或 Anaconda）
- git（只有安裝腳本下載 Isaac Lab 時需要）

其餘（Isaac Sim 5.1.0、Isaac Lab、torch 2.7.0、RSL-RL）由安裝腳本自動處理，裝完約佔 30 GB（含 pip 下載快取），請準備至少 40 GB 可用空間；訓練 log 和評估結果另計。

**取得程式碼**

```bash
git clone https://github.com/Blind-Us/Tancho.git
cd Tancho/Tancho_v4_simready
```

**安裝**

安裝腳本會建立 `env_isaaclab` 環境並裝好上述套件，之後再裝本專案的 task 套件。請在一般終端機執行：安裝 Isaac Lab 時會詢問是否接受 NVIDIA Omniverse 授權條款（EULA），要自己輸入 `Yes`。腳本最後會裝 torch 2.7.0+cu128 並用 GPU 跑一次測試；pip 中途印出的版本衝突警告（tensordict、packaging、psutil、torchaudio、stable-baselines3 等）在本專案的訓練與評估流程中可以忽略，只要最後印出 `Tancho V4 Isaac Lab / Isaac Sim environment is ready.`。

```bash
bash scripts/setup_tancho_v4_isaac_lab_env.sh
conda activate env_isaaclab
pip install -e source/tancho_v4_lab
```

環境名稱與安裝位置可以改：`ENV_NAME=my_env INSTALL_ROOT=/path bash scripts/setup_tancho_v4_isaac_lab_env.sh`，之後 `conda activate` 用同一個名稱。

也可以直接交給 AI 代理接手：見 [交給 AI 接手](Tancho_v4_simready/README.zh.md#交給-ai-接手)。

**裝好之後**

接著看 SimReady 訓練工程的說明 [`Tancho_v4_simready/README.zh.md`](Tancho_v4_simready/README.zh.md)：

- [安裝補充](Tancho_v4_simready/README.zh.md#1-安裝)：驗證過的版本，以及安裝腳本做了哪些事。
- [訓練](Tancho_v4_simready/README.zh.md#3-訓練)：訓練前的檢查步驟，以及從頭訓練或從 V4 接續。
- [鍵盤 Play](Tancho_v4_simready/README.zh.md#4-play鍵盤操作)：在 Isaac Sim 裡用鍵盤操作 V4 policy。
- [匯出 policy](Tancho_v4_simready/README.zh.md#5-匯出-policy)：把訓練出的 checkpoint 匯出成 `policy.pt` / `policy.onnx`。
- [評估](Tancho_v4_simready/README.zh.md#6-評估)：訓練完可以跑的 MuJoCo 與 Isaac 測試。

訓練環境裡也附了同一份部署檔：[`Tancho_v4_simready/releases/tancho_v4/`](Tancho_v4_simready/releases/tancho_v4/)。

---

版本沿革（V1–V4）：[`docs/HISTORY.md`](docs/HISTORY.md)
