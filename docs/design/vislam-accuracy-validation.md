# VI 地图点成熟、异步反馈和里程计精度验证

2026-12-20，基于 `6c2560e` 的本地工作区，x86 Release。运行数据在本机 `results/maturity/`。实现细节和验收命令见[在线 VI 说明](online-vislam.md)。

## 复现

MH_01_easy 有 3682 对双目图像，MH_04_difficult 有 2032 对。后者 cam0 比 cam1 多一张，按两路时间戳交集评估，原有 cam0 全覆盖字段仍为 false。所有试验保留全程数据，评估只使用有真值的时刻。SE(3) 对齐不拟合尺度。结果为单次测量，异步线程的完成时刻会影响跨帧点和回环，不能据此推断所有序列的精度下限。

在仓库根目录指定 `dataset` 为序列的 `mav0` 目录，`out` 为新的输出目录。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
common=(--euroc-dir "$dataset" --image-mode rectified --stereo-cycle
        --cross-keyframe-landmarks --ba-window 8 --ba-iterations 4
        --loop-features 500 --async-loop-keyframe-stride 8
        --async-loop-max-queue-wait-ms 0 --profile-frontend
        --record-online-odometry --no-gui)
exe=build-headless/extras/tiger_vslam
"$exe" "${common[@]}" --config config/visual.yaml --stereo-depth-filter --weak-depth-rescue --output "$out/visual"
"$exe" "${common[@]}" --config config/vislam-online-calibration.yaml --output "$out/realtime"
python3 scripts/evaluate_vislam.py "$dataset" "$out/visual" "$out/realtime" --online --require-parity
python3 scripts/evaluate_vislam.py "$dataset" "$out/visual" "$out/realtime" --require-parity
```

VI 采用 15 Hz 联合滑窗调度，窗口最多 8 个关键帧，近期 6 个完整导航状态，允许在线更新时差和外参旋转。历史 BA 按配置关闭，双 BA 路径另由合成序列回归测试覆盖。纯视觉沿用原后端。实时 VI 使用独立 IMU 发布线程，两条序列依次运行。离线 VI 在相同命令上增加 `--offline-imu`，按图像批量推送真实 IMU 包。离线运行不检验墙钟发布频率。

## 相机轨迹

首发和最终 ATE、1 秒平移 RPE 单位均为 cm。旋转 RPE 单位为度。两项 RPE 都取首发轨迹。最终地图使用回环和后续观测，单独列出。

| 序列 | 模式 | 首发 ATE | 1 秒平移 RPE | 1 秒旋转 RPE | 最终 ATE |
|---|---|---:|---:|---:|---:|
| MH01 | 纯视觉 | 2.779 | 1.140 | 0.0960 | 1.845 |
| MH01 | 实时 VI | 4.592 | 1.080 | 0.0545 | 2.855 |
| MH01 | 离线 VI | 4.787 | 1.069 | 0.0550 | 2.854 |
| MH04 | 纯视觉 | 41.016 | 4.133 | 0.2514 | 14.376 |
| MH04 | 实时 VI | 19.684 | 3.592 | 0.1289 | 9.477 |
| MH04 | 离线 VI | 30.232 | 3.169 | 0.1137 | 7.216 |

## 机体里程计

将首发机体轨迹与物理包预测对齐到相同 IMU 时间。两列共同时间 ATE 的差值直接用于验收。全包 ATE 单独覆盖相机间的运动。三列 ATE 单位为 cm。预测时长指物理包相对最近有效 VI 校正的时间差，区别于回调耗时。提权次数允许同一点多次提高信息倍率。

| 序列 | 模式 | 共同真值数 | VI 机体 | 同时刻 IMU | 全包 IMU | 包数 | 实发均频 Hz | 预测时长 P95 ms | 提权次数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MH01 | 实时 | 3638 | 4.57761 | 4.59063 | 4.59092 | 36669 | 200.00 | 155.06 | 0 |
| MH01 | 离线 | 3638 | 4.73961 | 4.73951 | 4.74115 | 36670 | — | — | 0 |
| MH04 | 实时 | 1973 | 分段 | 分段 | 分段 | 20170 | 199.95 | 164.82 | 156 |
| MH04 | 离线 | 1976 | 30.26387 | 30.28179 | 30.28404 | 20170 | — | — | 139 |

MH_04 实时回放在帧 1972、1973 未通过平移门限，帧 1974 未通过内点门限。连续三次拒绝后导航窗口重建。真实包时间戳没有缺失，里程计分为两段。第一段有 1943 个共同真值时刻，VI 和 IMU 的 ATE 分别为 19.006 和 19.015 cm。第二段仅有 30 个共同真值时刻，分别为 1.719 和 2.298 cm。两段各自对齐，不能合并为单段 ATE。

## 修改前后及验收

原版本的离线记录在本机 `results/weak-depth-final/`。MH_01 的首发相机 ATE 从 6.798 降至 4.787 cm，但最终地图从 2.727 变为 2.854 cm，全包 IMU 从 4.579 变为 4.741 cm。MH_04 旧版本两次首发为 18.407 和 17.083 cm，最终为 6.458 和 5.925 cm，全包 IMU 为 13.702 和 12.366 cm。当前离线版本这三项均退化。改动涉及首发坐标对齐、建点可见时机、几何可观性和点权重，异步建点与回环输入也不完全相同，不能将差值归因于某个单独修改。

- MH_01 实时 VI 的短时平移和旋转 RPE 均优于纯视觉。首发和最终地图的 ATE 均未达到纯视觉水平。该序列没有触发弱点提权，无法依赖调高弱点倍率解决长程误差。实时 IMU 在共同时间点比 VI 高约 0.13 mm，离线版本仅低约 0.001 mm。
- MH_04 的相机首发和最终 ATE 均低于纯视觉。实时回放存在分段，离线 IMU 的共同时间 ATE 比 VI 高约 0.18 mm。全程连续性和高频精度要求没有同时满足。
- 首发和最终阶段分别执行 `--require-parity`，两个序列的实时及离线版本均返回 1。完整结果保存在本机 `results/maturity/*-gate.json`。这里的严格检查独立于原有功能测试，12 项相关 CTest 通过。
- 另一次并行负载下的 MH_04 实时回放平均发布 158.50 Hz，预测时长 P95 达 394.99 ms。独立回放时的约 200 Hz 不代表高负载下的频率保证。预测时长包含等待最新视觉状态提交的时间。
