# 卷帘快门（Rolling Shutter）动态去畸变

TigerCub SLAM 参考 `sfm_pipeline_calibq_0828/rs` 的观测域 RS 建模，在输入读取层加入
逐行卷帘校正：每帧按 IMU 积分得到相机系角速度，把每个像素按其行曝光时刻旋转到
主点行（光学中心行）的全球快门参考系，再进行后续 KLT 跟踪、双目匹配与建图。

## 1. 模型

CMOS 自上而下读出，第 `v` 行相对主点行 `c_y` 晚曝光：

```
Δt(v) = τ · (v − c_y)
b_obs(v) = exp(−[θ(v)]×) b_ref
b_ref    = exp(+[θ(v)]×) b_obs
θ(v)     = ∫_{t_center}^{t_center + τ(v−c_y)} ω(s) ds
```

- `τ`：每图像行读出时间（秒）。ISuit-V3 1920×1536 全分辨率物理值 19.02 µs/行
  （整幅 29.2 ms）；960×768 图像每行对应 2 个传感器行，因此 `τ = 38.04 µs/行`。
- `ω(s)`：相机系角速度。由 IMU 陀螺经 `R_cam_imu` 旋转得到
  （`R_cam_imu = R_body_from_cam^T · R_body_from_imu`），逐样本梯形积分成累积旋转向量
  `C(t) = ∫ω ds`，行与中心行之间的旋转增量 `θ(v) = C(t_row) − C(t_center)`。
- `t_center = frame_timestamp + time_offset`：`time_offset` 是帧时间戳到光学中心
  曝光时刻的偏移（SenseHub v1.2 量级约 −17 ms，可用元数据或 `--rs-time-offset-ms` 指定）。
- 相机模型使用现有 KB4/鱼眼 `CameraModel::unproject/project`，不改变相机内参。

## 2. 实现

- `include/tiger_vslam/rolling_shutter.h`、`src/io/rolling_shutter.cpp`：
  `RollingShutterModel`，读取 `imu0/data.csv`（EuRoC 风格，IMU 系 gyro），
  构造时计算左右相机系角速度与累积旋转；`CorrectImage(side, timestamp, raw, out)`
  逐帧把原始图重映射到主点行参考图：
  1. 对目标像素 `p_ref`，`b_ref = unproject(p_ref)`；
  2. 迭代求源像素 `p_obs`：`b_obs = exp(−θ(v_obs)) b_ref`，`p_obs = project(b_obs)`；
  3. 在 24 px 粗网格上计算该逆映射并双线性插值成整幅 `map_x/map_y`，
     `cv::remap` 生成校正图；
  4. 角速度很小（预估位移 < 0.01 px）时跳过重映射，保持原图。
- `StereoSequence::Read` 中，在 `NormalizeSensorImage` 之后对左右图调用
  `CorrectImage`；原始模式直接返回校正图，矫正针孔模式在原始域校正后再做立体矫正。
  因此 KLT、三角化、PnP、局部/全局 BA、回环与界面看到的是同一套主点行像素域。
- `StereoRigCalibration`/`rolling_shutter` 段和 mav0 元数据：
  - mav0 模式：`cam0/sensor.yaml`、`cam1/sensor.yaml` 的 `row_delay:`（秒/图像行）、
    `time_offset:`（秒）；`imu0/data.csv`（纳秒时间戳 + IMU 系 gyro/acc，SI 单位）与
    `imu0/sensor.yaml`（`T_BS` = `T_body_from_imu`）。
  - 文件夹模式：`stereo.yaml` 可选 `rolling_shutter:` 段（`row_delay_s`、
    `time_offset_s`、`imu_csv`、`T_body_from_imu`、`gyro_bias`）。
- 配置开关（`StereoConfig::rolling_shutter`，默认 `false`；CLI）：
  - `--rolling-shutter`：按设置显式启用 RS 校正，要求标定/IMU 元数据（`row_delay`、
    `time_offset`、`imu0/` 或 `stereo.yaml` 的 `rolling_shutter` 段）存在，缺失时报错；
  - `--no-rolling-shutter`：关闭（默认）；
  - `--rs-row-delay-us`：覆盖每图像行时间（µs）；
  - `--rs-time-offset-ms`：覆盖帧时间戳到光学中心的偏移（ms）。
- 运行时输出 `rs_summary.json` 并打印一行摘要（row delay、时间偏移、IMU 样本数、
  覆盖帧数、各帧最大像素位移的中位/P90/最大值）。

## 3. 启用方式

`scripts/prepare_worldcode_stereo.py` 会自动解析 `datacore_record/*_imu.record`
（兼容 fpv 的 `tars.imu_msgs.Imu` 与手指 `GripperImuData` 两种 record 结构），并写出
上面的 mav0/folder 元数据：

```bash
python3 scripts/prepare_worldcode_stereo.py \
  --worldcode <worldcode_dir> \
  --out <out_dir> --pair fpv --scale 0.5 --keep-frames \
  --rs-time-offset-ms -16.0   # 可选；默认 -17.1
# 默认 --rs-row-delay-fullres-us 19.02；脚本按 --scale 换算到图像行

./build/extras/tiger_vslam --euroc-dir <out_dir>/mav0 \
  --image-mode raw --anchor-tracking --stereo-cycle \
  --rolling-shutter --output <run_dir>
```

不加 `--rolling-shutter` 时与旧行为完全一致。

## 4. 本数据 A/B 实测

数据：`worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14`，960×768 双目鱼眼，
`--rolling-shutter` 使用 `τ_db = 38.04 µs/行`（全分辨率 19.02 µs）、
`time_offset` 分别为 fpv −16.0 ms / 左手 −12.25 ms / 右手 −13.25 ms；
真值评测与发版评测同口径（30 Hz 网格、SE(3) Umeyama 不估尺度、2 s RPE delta=60 帧）。

| 部位 | 指标 | 关闭 RS | 开启 RS | 变化 |
| --- | --- | --- | --- | --- |
| FPV（889 帧全跑完） | 2 s RPE 平移 RMSE / 中位 | 0.387 / 0.299 cm | 0.331 / 0.245 cm | −14.5% / −18% |
| | 2 s RPE 旋转 RMSE | 0.362° | 0.375° | +3.6% |
| | ATE RMSE | 0.395 cm | 0.367 cm | −7% |
| 右手（870 帧全跑完） | 2 s RPE 平移 RMSE / 中位 | 2.473 / 1.344 cm | 1.389 / 0.930 cm | −44% / −31% |
| | 2 s RPE 旋转 RMSE | 1.336° | 1.513° | +13% |
| | ATE RMSE | 3.088 cm | 1.815 cm | −41% |
| 左手（3 次平均，均约 290 帧跟丢） | 跟踪帧数 | 292 | 299 | +2% |
| | 2 s RPE 平移 RMSE / 中位 | 2.76 / 0.93 cm | 2.56 / 0.80 cm | −7% / −14% |
| | 2 s RPE 旋转 RMSE | 1.74° | 1.90° | +9% |
| | ATE RMSE | 2.52 cm | 2.20 cm | −13% |

- 右手相机角速度最大约 4.4 rad/s，RS 最大像素位移可达约 11 px，校正后轨迹精度提升最明显；
- FPV 运动较慢（角速度中位 0.11 rad/s，最大位移约 1.2 px），增益较小；
- 左手仍在白桌面段跟丢（跟丢帧数 292 → 299，无实质变化）；
- 平移 RPE 与 ATE 均改善；零时刻偏移口径下旋转 RPE 略有增加（若对轨迹时间戳做
  +10~15 ms 平移对齐，RS 的旋转 RPE 会优于基线），不影响平移/绝对精度结论。

## 5. 已知限制

- 纯旋转 RS 模型（平移导致的帧内视差未建模），与 sfm `rs_correct.py` 同口径；
- 需要 IMU 序列与相机-IMU 外参；缺失时开启 `--rolling-shutter` 会报错，不静默退化；
- 全图 remap 每帧约 1.5–2.5 ms 额外开销（960×768 双图）；
- 粗网格（24 px）双线性插值的逆映射误差在正常视场内 < 0.01 px。
