# Tancho 版本演進

| 版本 | 機構 | 控制 |
|---|---|---|
| V1 | 第一次從 CAD 匯出 URDF | 無 |
| V2 | 修正 mesh、質量、慣量，加入 dummy root link | Isaac Lab + RSL-RL 強化學習訓練流程 |
| V3 | 腿部改版（大腿 15 cm、小腿 10 cm），加入 IMU link | 分階段 RL（站立、行走、地形、抬腳／小跳、深蹲、WASD），另做同環境 LQR 對照 |
| V4 | CAD 見 Release；模擬仍使用 V3 URDF | 修正輪里程、加入超速懲罰，強化定點站立 |

## V1

- 完成基本 3D CAD 模型，第一次匯出 URDF。
- 建立各剛體（link）、關節（joint）與基礎幾何結構。

## V2

- 修正 V1 的 mesh 精度、質量、慣量與幾何中心偏差。
- URDF 頂層加入 dummy root link，修正匯入 Isaac Sim 時的座標軸旋轉與初始穿地。
- 建立 Isaac Lab ManagerBasedRLEnv 環境：動作、觀測、獎勵、終止條件、初始站姿。
- 整合 RSL-RL 訓練與 Play 流程。

## V3

- 腿部機構改版：大腿 15 cm、小腿 10 cm，同步更新 URDF 與 STL。
- 新增 IMU link，位於機身中心下方約 30 mm。
- 加入 MuJoCo 場景，做 Isaac Sim → MuJoCo 的 sim2sim 驗證。
- 分階段訓練：wheel-only → 6-DOF 站立 → 行走 → 粗糙地形。
- 加入參考動作疊加，以手把觸發抬左腳、抬右腳、小跳、深蹲。
- 加入觀測雜訊與延遲的 domain randomization。
- 整合成單一 policy：定點站立、WASD、抬腳、小跳、深蹲。
- 在同一個 MuJoCo 環境實作 LQR 控制器，與 RL 對照。

## V4

- CAD（F3Z / STEP）放在 GitHub Release v4.0。模擬與訓練仍使用 V3 的 URDF 模型。
- 修正訓練環境的輪里程錯誤（輪角度折返 ±π 造成里程跳動）。
- 站立時改為「回到原點、轉回原航向」的追蹤目標，減少原地自轉與漂移。
- 加入超速懲罰，抑制超出命令速度的暴衝。
- 部署介面與 V3 相同，只更換 policy。
