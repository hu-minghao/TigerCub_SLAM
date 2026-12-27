# 合并版单目 VI 可视化命令

**2026-12-26 · Tiger VSLAM · `main` 的 `b2ecabc`**　[返回测试总报告](report.md)

以下命令使用本机的 Qt 程序、左相机与 IMU，关闭 GNSS。先在图形桌面的 Bash 终端运行一次公共设置，再按需选一行。每次运行自动播放，结束时保留窗口，关闭窗口后可在同一终端切换序列。各次输出目录带日期和时间，不会覆盖上一遍。

## 公共设置

```bash
cd "$HOME/orca/workspaces/learn_vslam/Tiger_VSLAM"
VI_DATA=/tmp/tiger-vi-accuracy
WC_DATA=/tmp/tiger-worldcode-20261226.Cmi0EAJL

mono_vi_gui() {
  local name="$1" data="$2"
  shift 2
  TIGER_VSLAM_BIN="$PWD/build/extras/tiger_vslam" \
    ./scripts/run_vislam_accuracy.sh --monocular --gui "$@" \
      "$data" "$PWD/results/$name-mono-vi-gui-$(date +%Y%m%d-%H%M%S-%N)"
}
```

脚本将 `--loop-model auto` 解析为普通 VI 的重力对齐 4DoF 回环。EuRoC 和 TUM VI 原序列使用固定外参及时差、异步历史图和结束后的多视图联合优化。如只想查看在线估计，可在对应行末加 `--online-only`。全局快门原序列保留默认传感器设置。鱼眼描述的是投影模型，不要求逐行校正。

## EuRoC 针孔单目

```bash
mono_vi_gui mh01 "$HOME/data/euroc/MH_01_easy/mav0"
mono_vi_gui mh04 "$HOME/data/MH_04_difficult/mav0"
mono_vi_gui v201 "$VI_DATA/V2_01_easy/mav0"
```

## TUM VI 原始鱼眼单目

```bash
mono_vi_gui room1 "$VI_DATA/room1/mav0"
mono_vi_gui room3 "$VI_DATA/room3-7ed5b27/mav0"
mono_vi_gui corridor4 "$PWD/data/adapters/tumvi_corridor4/mav0"
```

Room3 目录名中的 `7ed5b27` 标识准备这份数据时的版本。实际执行的程序由上面的 `TIGER_VSLAM_BIN` 指定。

## KITTI 00 单目 VIO

```bash
mono_vi_gui kitti00 "$PWD/results/datasets/kitti00-vio/mav0" --kitti00-vio --fixed-imu-offset
```

使用带 OXTS 惯性测量的适配目录。`--fixed-imu-offset` 将时差固定为 +55 ms，与报告中的固定标定组一致。去掉该选项后，初始化可在运动充分时微调时差，默认滑窗仍固定标定。滑窗持续估计时差还需要启用 `online_calibration`。

`--kitti00-vio` 保留局部 BA 与 10 Hz 视觉惯性滑窗，用连续 IMU 区间内的运动检查单目尺度。脚本关闭多视图历史图和回环，拒绝 `--history-mode async` 和 `--loop-model 4dof`。独立尝试终局优化时，原始 OXTS 断档导致求解失败，详见[断档记录](../mono-vio-7ed5b27/method.md)。本组只用相机与 IMU，加 `--gvins` 会引入 GNSS 观测，属于另一组实验。

## WorldCode 实机滚动快门

```bash
mono_vi_gui isuit "$WC_DATA/isuit-v3/mav0" --worldcode --imu-offset-s -0.0171 --image-rate-hz 20 --track-outliers
```

ISuit-V3 的这份输入已经写入行延迟、时差和掩码。上述参数沿用本次专项实测的 −17.1 ms 假设和 20 Hz 选帧。换设备后要重新核对标定。用 `--no-track-outliers` 替换最后一个选项可检查关闭前置筛选时的表现。录包无同步位置真值。

## 合成滚动快门与移动前景

```bash
mono_vi_gui room1-readout "$WC_DATA/room1-stress/readout/mav0" --online-only --rolling-shutter --track-outliers
mono_vi_gui room1-moving "$WC_DATA/room1-stress/moving/mav0" --online-only --rolling-shutter --track-outliers
mono_vi_gui room1-crowd "$WC_DATA/room1-three/crowd/mav0" --online-only --rolling-shutter --track-outliers
mono_vi_gui room3-moving "$WC_DATA/room3-holdout/moving/mav0" --online-only --rolling-shutter --track-outliers
mono_vi_gui room3-crowd "$WC_DATA/room3-holdout/crowd/mav0" --online-only --rolling-shutter --track-outliers
```

`readout` 仅模拟逐行旋转畸变，`moving` 和 `crowd` 分别加入一个和四个前景。Room1、Room3 的行延迟分别为 60、35 µs，已写入各自的标定文件。保留 TUM VI 的标定与噪声配置，按[专项实验](../worldcode-merge/foreground.md)关闭终局求解。

## 版本和输入检查

- 本机 13 组命令均已核对图像、IMU、相机标定文件及 Qt 程序的 `--check-config` 输出。该检查不打开窗口，未重新计时。前面报告的无界面性能不等同于开启 GUI 后的速度。
- `/tmp` 下是当前机器准备的输入。清理临时目录或换机后，需要更新 `VI_DATA`、`WC_DATA` 或按[实机与受控实验说明](../worldcode-merge/method.md)重新准备。
- 如果切换过分支，先用 `git rev-parse --short HEAD` 核对版本，再用 `cmake --build build --target tiger_vslam -j2` 更新 Qt 程序。仅编译 `build-headless` 不会更新可视化程序。
- 只想核对某条命令时，在该行末尾加 `--check-config`。若希望完成后自动关闭窗口，加 `--exit-on-finish`。
