# AlohaMini 2 Pro · Quest 3 遥操作指南

Quest 3 通过 USB 数据线连接机器人上的树莓派，左右手柄分别控制左右机械臂。已配置的机器人从第 1 步开始。新设备或更换、重新标定过手臂电机的设备，请先完成[首次配置](#首次配置)。

## 1. 启动网关（树莓派）

清空双臂、底盘和升降机构的活动空间，启动时升降轴会回零。如果主从臂遥操作的 Host 正在运行，先在其终端按 `Ctrl+C` 释放串口。

用 USB 数据线把 Quest 接到树莓派。从 PC 通过 SSH 登录树莓派，检查头显连接。

```bash
conda activate lerobot_alohamini
adb devices
```

首次连接时，戴上头显允许 USB 调试，再运行一次 `adb devices`。看到设备序列号旁显示 `device` 后，在同一终端启动网关并保持运行。

```bash
adb reverse tcp:8000 tcp:8000
python -m lerobot.vr_gateway.server --robot-model alohamini2pro \
  --head-camera --left-wrist-camera --right-wrist-camera \
  --host 0.0.0.0 --port 8000
```

这条命令开启头部、左腕和右腕相机。只接了头部相机时，删掉两个腕部参数。只做遥操作且不用相机时，可删掉全部三个相机参数。

## 2. 进入 VR 并操作（Quest）

1. 在 **Quest 浏览器**打开 `http://localhost:8000/`。确认页面显示「机器人已连接」「Legacy · Home 零位已加载」，并能看到已启用相机的实时画面。
2. 双手松开侧握键，点击「进入 VR」。面向希望作为正前方的方向，按住一侧手柄的 **Grip**，缓慢移动一小段，确认同侧机械臂从当前位置跟随。
3. 松开 Grip，该侧机械臂保持当前位置。可把手移回舒适位置，再握住继续。双手都松开后，下一次握持会按当时的头部朝向重新对齐。

| 想做什么 | 手柄操作 |
| --- | --- |
| 移动或转动一侧机械臂 | 按住同侧 Grip（侧握键），平移或转动手柄。双手可独立操作。 |
| 打开或闭合夹爪 | 按同侧 Trigger（食指扳机），按得越深开得越大，松开即闭合。夹爪独立于 Grip。 |
| 平移底盘 | 推左摇杆。上下为前进、后退，左右为横移，回中即停。 |
| 转动底盘 | 左右推右摇杆，回中即停。 |
| 升降 | 按住右手 B 上升、A 下降，松键即停。 |
| 重新对齐前方 | 面向新的操作方向，按左手 Y。 |

**操作底盘或升降前，先松开两侧 Grip。** 任一机械臂跟随时，底盘和升降会锁定。

出现「限位警告」时，缓慢向相反方向移回手柄。若运动异常或松键后仍在运动，立即按下机器人上的**硬件急停**。网页上的「急停」也可停止遥操作。

## 3. 录制演示（可选，PC）

保持树莓派网关运行。要录下三个视角，使用第 1 步的三相机命令。在同一局域网的 **PC 本地终端**进入项目目录，把示例 IP 改为树莓派地址，把任务描述改为本次操作。数据保存在 PC 的 `~/lerobot-data/vr_alohamini`。

```bash
uv run --extra vr --extra dataset python examples/alohamini/record_vr.py \
  --gateway-url ws://192.168.10.106:8000 \
  --dataset.repo_id vr_alohamini \
  --dataset.root ~/lerobot-data/vr_alohamini \
  --dataset.single_task "将方块放入盒中" \
  --dataset.fps 25
```

1. 等 Quest 显示「PC 在线 · 已核对」和保存路径，垂直按下**左摇杆**开始一段录制。
2. 显示「录制中」后执行任务。再按一次左摇杆停止并保存。
3. 等「PC 保存中」变为「Ep N 保存成功」，再录下一段或退出。

录制结束后，可在 PC 查看第一段。

```bash
uv run --extra dataset_viz lerobot-dataset-viz --repo-id vr_alohamini \
  --root ~/lerobot-data/vr_alohamini --episode-index 0 --display-compressed-images
```

## 4. 结束操作

放稳手中物体，松开两侧 Grip 和升降键，让摇杆回中。确认机器人静止后退出 VR。若启用了录制，等最后一段保存成功，在 PC 录制终端按 `Ctrl+C`，最后在树莓派网关终端按 `Ctrl+C`。

要在真机上回放，先结束 VR 网关，再在树莓派启动 `alohamini2pro` 的 Host。在 PC 回放命令中使用录制时的数据集名称、目录和实际机型。[主从臂指南中的回放命令](alohamini.md#7-dataset-replay)

## 首次配置

在 Quest 开启开发者模式。在树莓派装好 ADB 并完成项目环境和**从臂**电机标定，然后在树莓派的项目根目录安装 VR 依赖。[项目安装](install.md) · [从臂电机标定](alohamini.md#step-1--calibrate-follower-arms-pi-side)

```bash
conda activate lerobot_alohamini
python -m pip install -e ".[vr,placo-dep,matplotlib-dep]"
```

**采集本机双臂零位（Folded Home）**。日常使用会复用这次记录。停止网关和 Host，确认双臂扭矩已关闭，再按图摆放双臂。上臂朝后略向上，前臂向前折回，夹爪朝下并闭合。蓝色为左臂，橙色为右臂。

![双臂折叠零位的侧视图和斜视图](media/vr_folded_home.png)

1. 保持图中姿态，在树莓派运行采集命令，按提示输入 `CAPTURE FOLDED HOME`。

   ```bash
   python -m lerobot.vr_gateway.calibration.sync_arm_mapping
   ```

2. 保持双臂静止，运行核对命令。

   ```bash
   python -m lerobot.vr_gateway.calibration.verify_arm_mapping \
     --arm-ik-mode legacy --read-hardware --expect-home \
     --output-dir /tmp/alohamini_home_check
   ```

3. 确认终端显示 `"within_2deg_of_captured_home": true`，并对照 `/tmp/alohamini_home_check/arm_reference.svg` 检查实物的上臂、前臂和手腕方向。两项均符合后，回到第 1 步启动网关。

零位默认保存在 `~/.config/lerobot/alohamini/arm_mapping`。重新采集时，给采集命令加 `--output-dir` 指定一个新目录，并给核对和网关命令都加 `--arm-mapping-dir` 指向该目录。

## 常见问题

| 现象 | 操作 |
| --- | --- |
| `adb devices` 没列出 Quest，或显示 `unauthorized` | 确认使用 USB 数据线，重新插拔，戴上头显接受 USB 调试授权，再运行 `adb devices`。 |
| Quest 打不开页面 | 保持网关终端运行，重新执行 `adb reverse tcp:8000 tcp:8000`，再在头显刷新 `http://localhost:8000/`。 |
| 启动时提示 `Arm mapping missing` 或 `calibration differs` | 核对所选目录是否为这台机器采集的零位。如果电机标定已更改，按「首次配置」重新采集。 |
| 机械臂提示「追踪丢失」或「反馈过期」 | 松开 Grip，等手柄追踪和机器人反馈恢复，再握住 Grip。 |
