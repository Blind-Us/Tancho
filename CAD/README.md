# Tancho V4 CAD

<p align="center"><img src="Tancho_v4.png" width="480" alt="Tancho V4"></p>

## 渲染圖

repo 裡的圖在 [`docs/assets/renders/`](../docs/assets/renders/)（情境圖已壓縮）；原圖打包成 `Tancho_v4_renders.zip`，放在 [Release v4.0](https://github.com/Blind-Us/Tancho/releases/tag/v4.0)。

<table>
<tr>
<td><img src="../docs/assets/renders/Tancho_wetland.jpg" width="400"></td>
<td><img src="../docs/assets/renders/Tancho_mountain.jpg" width="400"></td>
</tr>
<tr>
<td><img src="../docs/assets/renders/tancho-v3-gravel.png" width="400"></td>
<td><img src="../docs/assets/renders/tancho-v3-pavement.png" width="400"></td>
</tr>
</table>

## CAD 圖

<table>
<tr>
<td colspan="2" align="center"><img src="Tancho_v4.png" width="300" alt="Tancho V4"></td>
</tr>
<tr>
<td><img src="../docs/assets/renders/pi_module_transparent.png" width="400"></td>
<td><img src="../docs/assets/renders/rib_fixed.png" width="400"></td>
</tr>
<tr>
<td><img src="../docs/assets/renders/wheel_core_tpu.png" width="400"></td>
<td><img src="../docs/assets/renders/pi_front.png" width="400"></td>
</tr>
<tr>
<td><img src="../docs/assets/renders/pi_rear.png" width="400"></td>
<td><img src="../docs/assets/renders/pi_close.png" width="400"></td>
</tr>
<tr>
<td><img src="../docs/assets/renders/detail_computer.png" width="400"></td>
<td><img src="../docs/assets/renders/detail_front_mount.png" width="400"></td>
</tr>
<tr>
<td><img src="../docs/assets/renders/detail_switch.png" width="400"></td>
<td><img src="../docs/assets/renders/detail_typec.png" width="400"></td>
</tr>
</table>

## CAD 原檔

CAD 原檔超過 GitHub 單檔 100 MB 的限制，所以不放在 repo 裡，改放在 GitHub Release **v4.0** 的附件：

| 檔案 | 內容 | 大小 |
|---|---|---|
| `Tancho_v4_CAD_F3Z.zip` | Fusion 360 原檔：整機 `Tancho.f3z`、`Tancho simplified.f3d`、`Leg_R.f3d`、`solid wheel.f3d`，以及零件模型（DM-J4310、DM3510、DM-IMU、Raspberry Pi 4、6S 電池、XT60、開關） | 約 204 MB |
| `Tancho_v4_CAD_STP.zip` | 同一批模型的 STEP（`.stp`），可用任何 CAD 軟體開啟 | 約 33 MB |

下載：<https://github.com/Blind-Us/Tancho/releases/tag/v4.0>

SHA256 寫在同一個 Release 的 `SHA256SUMS_CAD`。

模擬用的機器人模型仍是 V3（URDF、MuJoCo XML、meshes），V4 policy 也是在 V3 模型上訓練的，放在 repo 的 `Tancho_v3/` 與 `Tancho_v4_simready/source/tancho_v4_lab/tancho_v4_lab/assets/robots/Tancho_v3/`，不需要另外下載。

零件模型（達妙馬達、IMU、Raspberry Pi 等）是廠商公開提供的檔案，版權屬原廠。
