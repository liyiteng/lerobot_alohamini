# AlohaMini 2 Pro teleoperation with Quest 3

Connect the Quest 3 to the robot's Raspberry Pi with a USB data cable. Each controller operates the arm on the same side. If the robot is already configured, start with step 1. For a new robot, or after replacing or recalibrating an arm motor, complete [First-time setup](#first-time-setup).

## 1. Start the gateway on the Raspberry Pi

Clear the workspace around the arms, mobile base and lift. The lift moves to its home position when the gateway starts. If the host for leader-arm teleoperation is running, press `Ctrl+C` in its terminal to release the serial ports.

Connect the headset to the Pi. From your PC, open an SSH session to the Pi and check that it detects the headset.

```bash
conda activate lerobot_alohamini
adb devices
```

On the first connection, put on the headset, allow USB debugging and run `adb devices` again. Once the headset serial number shows `device`, start the gateway in the same terminal and leave it running.

```bash
adb reverse tcp:8000 tcp:8000
python -m lerobot.vr_gateway.server --robot-model alohamini2pro \
  --head-camera --left-wrist-camera --right-wrist-camera \
  --host 0.0.0.0 --port 8000
```

Include a camera flag for each camera you want to use. For a head-only view, keep just `--head-camera`. For teleoperation without video, omit all three camera flags.

## 2. Operate the robot from the Quest

1. Open `http://localhost:8000/` in the **Quest browser**. Check for `机器人已连接` (robot connected), `Legacy · Home 零位已加载` (Home loaded) and a live view from each enabled camera.
2. Release both Grip buttons and select **Enter VR** (`进入 VR`). Face the direction you want to use as forward. Hold one Grip button and move that controller a short distance. The arm on the same side should follow from its current position.
3. Release Grip to hold the arm in place. Move your hand back to a comfortable position and grip again to continue. After you release both grips, the next grip sets forward to the direction you are facing.

| Action | Controller input |
| --- | --- |
| Move or rotate an arm | Hold Grip (side button) and move or turn that controller. Each arm follows independently. |
| Open or close a gripper | Squeeze the index trigger to open. Squeeze farther for a wider opening. Release to close. The trigger works independently of Grip. |
| Drive the base | Push the left thumbstick forward, back or sideways. Let it return to center to stop. |
| Turn the base | Push the right thumbstick left or right. Let it return to center to stop. |
| Raise or lower the lift | Hold B on the right controller to raise, or A to lower. Release to stop. |
| Reset the forward direction | Face the new direction and press Y on the left controller. |

**Release both grips before driving the base or moving the lift.** Both are locked while either arm is following a controller.

If a joint limit warning (`限位警告`) appears, slowly move the controller back in the opposite direction. If the robot moves unexpectedly or keeps moving after you release the controls, **press the robot's physical emergency stop immediately**. The gateway page also has an emergency stop button (`急停`).

## 3. Record a demonstration on the PC (optional)

Leave the Pi gateway running. To record all three camera views, start it with all three camera flags in step 1. On a PC on the same network, open a **local terminal** in the project directory. Replace the example IP with the Pi's address and the task description with the action you will demonstrate.

```bash
uv run --extra vr --extra dataset python examples/alohamini/record_vr.py \
  --gateway-url ws://192.168.10.106:8000 \
  --dataset.repo_id vr_alohamini \
  --dataset.root ~/lerobot-data/vr_alohamini \
  --dataset.single_task "Place the block in the box" \
  --dataset.fps 25
```

1. Wait for the headset to show `PC 在线 · 已核对` (PC online, dataset verified) and the save path. Click the **left thumbstick** to start an episode.
2. When `录制中` (recording) appears, perform the task. Click the left thumbstick again to stop and save.
3. Wait for `PC 保存中` (saving on PC) to change to `Ep N 保存成功` (episode N saved) before starting another episode or quitting.

To view the first saved episode on the PC, use the same dataset path you passed to the recorder.

```bash
uv run --extra dataset_viz lerobot-dataset-viz --repo-id vr_alohamini \
  --root ~/lerobot-data/vr_alohamini --episode-index 0 --display-compressed-images
```

## 4. End the session

Set down any object, release both grips and lift buttons, and let the thumbsticks return to center. Once the robot is stationary, exit VR. If you recorded an episode, wait for the save confirmation and press `Ctrl+C` in the PC recorder terminal. Then press `Ctrl+C` in the Pi gateway terminal.

For replay on the physical robot, stop the gateway and start the `alohamini2pro` host on the Pi. Run the replay command on the PC with the recorded dataset name, its local directory and the `alohamini2pro` model. [Dataset replay command](alohamini.md#7-dataset-replay)

## First-time setup

Enable Developer Mode on the Quest. On the Pi, install ADB, set up the project environment and calibrate the **follower arms**. Then install the VR dependencies from the project directory on the Pi. [Project installation](install.md) · [Follower-arm calibration](alohamini.md#step-1--calibrate-follower-arms-pi-side)

```bash
conda activate lerobot_alohamini
python -m pip install -e ".[vr,placo-dep,matplotlib-dep]"
```

**Capture the folded Home position for this robot.** Stop the gateway and the host, and confirm that torque is off on both arms before moving them by hand. Match the pose below. The upper arms point back and slightly up, the forearms fold forward, and the closed grippers point down. Blue marks the left arm and orange marks the right.

![Side and angled views of both arms in the folded Home position](media/vr_folded_home.png)

1. Keep the arms in the illustrated position. On the Pi, run the capture command and type `CAPTURE FOLDED HOME` when prompted.

   ```bash
   python -m lerobot.vr_gateway.calibration.sync_arm_mapping
   ```

2. Keep both arms still and check the captured position.

   ```bash
   python -m lerobot.vr_gateway.calibration.verify_arm_mapping \
     --arm-ik-mode legacy --read-hardware --expect-home \
     --output-dir /tmp/alohamini_home_check
   ```

3. Check that the terminal reports `"within_2deg_of_captured_home": true`. Compare the upper arms, forearms and wrists on the robot with `/tmp/alohamini_home_check/arm_reference.svg`. Once the poses match, return to step 1 to start the gateway.

The gateway reuses the Home mapping in `~/.config/lerobot/alohamini/arm_mapping` on subsequent runs. To capture a new mapping, pass a new directory to the capture command with `--output-dir`. Pass the same directory to both the verification and gateway commands with `--arm-mapping-dir`.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `adb devices` lists no headset or shows `unauthorized` | Reconnect the Quest with a USB data cable, accept the USB debugging prompt in the headset and run `adb devices` again. |
| The Quest browser cannot open the page | Leave the gateway running. In another Pi terminal, run `adb reverse tcp:8000 tcp:8000` again, then reload `http://localhost:8000/` in the headset. |
| Startup reports `Arm mapping missing` or `calibration differs` | Check that the mapping directory belongs to this robot. If the motor calibration has changed, repeat [First-time setup](#first-time-setup). |
| The headset shows `追踪丢失` (tracking lost) or `反馈过期` (stale feedback) | Release Grip. Wait for controller tracking and robot feedback to recover, then grip again. |
