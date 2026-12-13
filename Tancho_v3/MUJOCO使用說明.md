# Tancho V3 模型 — MuJoCo 開啟方式

模擬用的 V3 模型，V4 policy 也是在這份模型上訓練的。

本資料夾已是可攜式 standalone 模型：

- `Tancho_v3.urdf`：原始 URDF 模型
- `Tancho_v3.xml`：MuJoCo 場景（機器人 + 地面），建議拖入 Viewer
- `Tancho_v3_model.xml`：只有機器人
- `meshes/`：URDF 引用的全部 STL

URDF 內使用 `meshes/檔名.stl` 相對路徑，不依賴 ROS `package://`。

## 使用 GUI 開啟

開啟 MuJoCo Viewer（`python -m mujoco.viewer`），把 `Tancho_v3.xml` 拖曳進視窗。XML 會自動從同資料夾的 `meshes/` 載入 STL。

## 搬移或分享

請整個複製 `Tancho_v3` 資料夾，不要只複製 URDF。URDF 與 `meshes/` 的相對位置必須保持不變，否則模型會缺少外觀。

## 指令開啟指定模型

```bash
pip install -r requirements-sim2sim.txt   # 或 conda activate env_isaaclab
python -m mujoco.viewer --mjcf Tancho_v3/Tancho_v3.xml   # 在 repo 根目錄執行
```

## 跑 policy

要在 MuJoCo 裡跑 V4 policy，見 `Tancho_v4_simready/releases/tancho_v4/DEPLOY.md` 的「自我檢查」。
