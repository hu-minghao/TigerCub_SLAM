# MH_01_easy 轨迹精度对比（VINS-Mono / VINS-Fusion / OV / Tiger）

- 真值：EuRoC `state_groundtruth_estimate0/data.csv`（body/IMU 坐标系）
- 统一评价：SE(3) Umeyama 对齐，不做尺度校正；时间关联 `t_max_diff=0.05s`
- 主对比区间：`1403636625.0 ~ 1403636762.7`（OV 覆盖区间，避免 VINS 开头 40s 与 OV 缺失段不对等）
- VINS-Mono：monocular + IMU，使用官方 clean 版 `VINS-Mono-Opencv4`，配置 `euroc_config.yaml`
- VINS-Fusion：stereo + IMU，使用官方 clean 版 `VINS-Fusion`，配置 `euroc_stereo_imu_config.yaml`
- 回环版本：VINS-Mono 使用 `pose_graph`，VINS-Fusion 使用 `loop_fusion`
- 指标：ATE（绝对轨迹误差）与 RPE（1m 间隔平移误差）

## 共同区间指标

| 轨迹 | ATE RMSE (m) | ATE mean (m) | ATE median (m) | ATE max (m) | RPE(1m) RMSE (m) |
|---|---:|---:|---:|---:|---:|
| VINS-Mono 无回环 | 0.1626 | 0.1436 | 0.1174 | 0.3190 | 0.0449 |
| VINS-Mono 带回环 | **0.0824** | **0.0750** | **0.0780** | **0.1521** | **0.0409** |
| VINS-Fusion 无回环 | 0.1920 | 0.1617 | 0.1417 | 0.4822 | 0.0463 |
| VINS-Fusion 带回环 | **0.1481** | **0.1258** | **0.1182** | **0.2793** | 0.0472 |
| OV raw VIO | 0.0631 | 0.0600 | 0.0582 | 0.1158 | 0.0306 |
| OV + loop_fusion 位姿图 | 0.0713 | 0.0665 | 0.0634 | 0.1503 | 0.0398 |
| Tiger | **0.0303** | **0.0289** | **0.0284** | **0.0611** | **0.0190** |

## 全序列指标（VINS/Tiger 可覆盖完整 MH01）

| 轨迹 | 全序列 ATE RMSE (m) |
|---|---:|
| VINS-Mono 无回环 | 0.1918 |
| VINS-Mono 带回环 | 0.0805 |
| VINS-Fusion 无回环 | 0.2528 |
| VINS-Fusion 带回环 | 0.1610 |
| Tiger | 0.0300 |

## 结论

- 轨迹精度排序：Tiger（0.030m） > OV raw VIO（0.063m） ≈ OV 位姿图（0.071m） ≈ VINS-Mono 带回环（0.082m） > VINS-Fusion 带回环（0.148m） > VINS-Mono 无回环（0.163m） > VINS-Fusion 无回环（0.192m）。
- 回环对 VINS-Mono 提升明显：ATE RMSE 从 0.1626m 降到 0.0824m。
- 回环对 VINS-Fusion 也有提升：0.1920m -> 0.1481m；但其 loop_fusion 的 RPE(1m) 未改善（0.0463 -> 0.0472m）。
- OV 与 Tiger 整体仍优于两套 VINS 配置；Tiger 继续保持最高精度。

## 测试文件与复现说明

- 原始 CSV 与 TUM 轨迹：`/home/huminghao/vslam/vins_eval/`
  - VINS-Mono 无回环：`vins_mono_clean_noloop/vins_result_no_loop.csv`
  - VINS-Mono 带回环：`vins_mono_clean_loop/vins_result_loop.csv`
  - VINS-Fusion 无回环：`vins_fusion_clean_noloop/vio.csv`
  - VINS-Fusion 带回环：`vins_fusion_clean_loop/vio_loop.csv`
  - 转换后的 TUM：`vins_eval/tum/`
- 工作区与配置：`vins_eval/ws_mono_clean`、`vins_eval/ws_fusion_clean`、`vins_eval/fusion_config/euroc/`
- 运行脚本：`vins_eval/run_mono_clean.sh`、`vins_eval/run_fusion_clean.sh`
- 评价命令示例：

```bash
evo_ape tum /home/huminghao/vslam/traj_eval/gt.tum \
  /home/huminghao/vslam/vins_eval/tum/vins_mono_clean_loop.tum \
  -a --t_max_diff 0.05 \
  --t_start 1403636625 --t_end 1403636762.7

evo_rpe tum /home/huminghao/vslam/traj_eval/gt.tum \
  /home/huminghao/vslam/vins_eval/tum/vins_mono_clean_loop.tum \
  -a -r trans_part --t_max_diff 0.05 \
  --t_start 1403636625 --t_end 1403636762.7 \
  --delta 1 --delta_unit m
```

## 开启外参优化后测试（estimate_extrinsic=1）

配置：`VINS-Mono` 与 `VINS-Fusion` 均改为 `estimate_extrinsic: 1`（在给定标定初值附近联合优化 IMU-Camera 外参），其余条件与关闭外参优化时一致。外参优化结果保存在各运行目录的 `extrinsic_parameter.csv`。

共同区间 `1403636625.0 ~ 1403636762.7`（SE(3) 对齐、不校正尺度）：

| 轨迹 | ATE RMSE (m) | ATE mean (m) | ATE median (m) | ATE max (m) | RPE(1m) RMSE (m) |
|---|---:|---:|---:|---:|---:|
| VINS-Mono 无回环 + 外参优化 | 0.1391 | 0.1173 | 0.0890 | 0.3321 | 0.0424 |
| VINS-Mono 带回环 + 外参优化 | **0.0749** | **0.0690** | **0.0663** | **0.1358** | **0.0370** |
| VINS-Fusion 无回环 + 外参优化 | **0.0587** | **0.0528** | **0.0469** | **0.1186** | **0.0251** |
| VINS-Fusion 带回环 + 外参优化 | 0.0637 | 0.0567 | 0.0557 | 0.1357 | 0.0268 |

全序列 ATE RMSE：
- VINS-Mono 无回环 + 外参优化：`0.1854 m`
- VINS-Mono 带回环 + 外参优化：`0.0732 m`
- VINS-Fusion 无回环 + 外参优化：`0.0612 m`
- VINS-Fusion 带回环 + 外参优化：`0.0625 m`

外参优化带来的变化（共同区间 ATE RMSE，关闭→开启）：
- VINS-Mono 无回环：`0.1626 → 0.1391 m`
- VINS-Mono 带回环：`0.0824 → 0.0749 m`
- VINS-Fusion 无回环：`0.1920 → 0.0587 m`（提升最明显）
- VINS-Fusion 带回环：`0.1481 → 0.0637 m`
- 开启外参优化后，VINS-Fusion 无回环（0.0587m）略优于 OV raw VIO（0.0631m）和 OV 位姿图（0.0713m）；Tiger（0.0303m）仍为最高精度。VINS-Fusion 开启外参优化时无回环略优于带 loop_fusion（0.0587 vs 0.0637m）。

## 关闭外参优化模式下的 VINS 三维点云

在 `estimate_extrinsic: 0` 模式重新运行并录制 `/vins_estimator/keyframe_point`、`/vins_estimator/point_cloud`、`/vins_estimator/margin_cloud`（VINS-Fusion 额外录制 `/loop_fusion/point_cloud_loop_rect`）。按 feature_id 去重得到地图点；过滤距对应 VINS 轨迹大于 30m 的离群点作为主文件，原始未过滤点云以 `_raw` 保留。目录：`/home/huminghao/vslam/vins_eval/maps/`

| 点云文件 | 点数（过滤后） | 说明 |
|---|---:|---|
| `vins_mono_off_noloop.pcd` / `.ply` | 8662 | VINS-Mono 关闭外参优化，无回环，`/vins_estimator/keyframe_point` |
| `vins_mono_off_loop.pcd` / `.ply` | 8661 | VINS-Mono 关闭外参优化，带回环；VINS-Mono 位姿图不发布回环修正后的点云 topic，仍取 estimator 关键帧点云 |
| `vins_fusion_off_noloop.pcd` / `.ply` | 7823 | VINS-Fusion 关闭外参优化，无回环 |
| `vins_fusion_off_loop.pcd` / `.ply` | 7823 | VINS-Fusion 关闭外参优化，带回环；使用 `/loop_fusion/point_cloud_loop_rect` 回环修正后的点云按 feature_id 配对去重 |
| `*_raw.pcd` / `.ply` | 原始终点 | 未按 30m 距离过滤的备份 |

元数据：[maps.json](/home/huminghao/vslam/vins_eval/maps/maps.json)

注意：VINS-Mono/VINS-Fusion 的原始特征深度存在少量远距离离群点（原始范围 VINS-Mono 可达上百米、VINS-Fusion 可达约 96m），主文件已过滤距对应轨迹超过 30m 的点；若需完全原始地图请看 `_raw` 文件。
