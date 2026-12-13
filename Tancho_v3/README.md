# Tancho V3 機器人模型（URDF / MJCF）

這是模擬用的 V3 模型，V4 policy 也是在這份模型上訓練的（V4 CAD 見 [`CAD/README.md`](../CAD/README.md)）。訓練用的副本在 `Tancho_v4_simready/source/tancho_v4_lab/tancho_v4_lab/assets/robots/Tancho_v3/`。MuJoCo 開啟方式見 [`MUJOCO使用說明.md`](MUJOCO使用說明.md)。

## URDF 結構

V4 policy 訓練用的 URDF（`Tancho_v4_simready/.../assets/robots/Tancho_v3/urdf/Tancho_v3.urdf`）與本資料夾的 `Tancho_v3.urdf` 物理內容相同，後者只多了讓 MuJoCo 保留外觀 mesh 的設定。11 個 link、10 個 joint（6 個驅動），總質量 2.6235 kg。

```mermaid
flowchart TD
    R[base_link_root] -- "base_link_rotation_joint（fixed）" --> B[base_link]
    B -- "joint_drawer_R（fixed）" --> D[drawer]
    B -- "joint_pi_case_R（fixed）" --> P[pi_case]
    B -- "imu_joint（fixed）" --> I[imu_link]
    B -- "joint_thigh_L（revolute）" --> TL[thigh_L]
    TL -- "joint_calf_L（revolute）" --> CL[calf_L]
    CL -- "joint_wheel_L（continuous）" --> WL[wheel_L]
    B -- "joint_thigh_R（revolute）" --> TR[thigh_R]
    TR -- "joint_calf_R（revolute）" --> CR[calf_R]
    CR -- "joint_wheel_R（continuous）" --> WR[wheel_R]
```

| Joint | 類型 | 軸 | 範圍 (rad) | 力矩上限 (N·m) | 速度上限 (rad/s) | parent → child |
|---|---|---|---|---|---|---|
| `joint_thigh_L` / `_R` | revolute | z | −1.57 ~ 1.57 | 12.5 | 20 | base_link → thigh |
| `joint_calf_L` / `_R` | revolute | z | 0 ~ 3 | 12.5 | 20 | thigh → calf |
| `joint_wheel_L` / `_R` | continuous | z | 無限制 | 0.45 | 188 | calf → wheel |
| `base_link_rotation_joint` | fixed | — | — | — | — | base_link_root → base_link |
| `joint_drawer_R`、`joint_pi_case_R`、`imu_joint` | fixed | — | — | — | — | base_link → drawer、pi_case、imu_link |

## 檔案

| 檔案 | 內容 |
|---|---|
| `Tancho_v3.urdf` | URDF，`imu_link` 固定在 `base_link` |
| `Tancho_v3.xml` / `Tancho_v3_scene.xml` | MuJoCo 場景（機器人 + 地面） |
| `Tancho_v3_model.xml` | 只有機器人 |
| `meshes/` | URDF 引用的 STL（公尺單位） |
