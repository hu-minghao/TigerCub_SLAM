# iSuit 主双目旋转偏差的在线恢复

[离线交互报告](../benchmarks/isuit-stereo-recovery.html) · [标定与定位实测](../benchmarks/isuit-stereo-recovery.md) · [完整的持续标定流程](isuit-rolling-rig.md) · [主目独立建图](../../scripts/rig_holdout.py) · [恢复算法](../../scripts/rig_stereo.py)

**`--stereo-recovery` 是默认关闭的试验选项。** 适用于主目和副目同步、视野有充分重叠、平移标定可信、怀疑副目相对主目有明显旋转偏差的情况。它可以在主双目还无法启动里程计时工作。拟合器读取图像和原始 IMU，不读取定位轨迹、注入量或动捕真值。它也不知道注入前的标定值。

每个合格窗口仍联合估计主目到 IMU、副目到主目、上视到主目的三个六自由度变换。恢复模式只允许发布 `1.rotation` 或只监测 `none`。主目、上视、两条基线的长度和方向保持原值。要评估其他分量，请使用[普通滚动策略](isuit-rolling-rig.md#选择允许变更的分量)。本模式不适用于相机已经松动且相对位姿在一个统计周期内持续变化的设备。

## 接入方式

从 Tiger 工程根目录运行。`SENTINEL` 为包含 `calib_sentinel/` 的目录，数值求解验证过的版本为 `40ed9e9`。`CALIB` 指向正在评估的设备 YAML。`HISTORY` 下只放早于目标录制的同设备有序 WorldCode，`NEXT` 是下一段。每个手腕、输入标定和策略使用独立的状态文件。时差参数仅针对这台 F61 的时钟配置。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled
mkdir -p "$OUT"
python3 scripts/rig_calibration.py --online --stereo-recovery \
  --sentinel-root "$SENTINEL" --pair right-hand --offset-ms -13.25 \
  --calib-yaml "$CALIB" --window-frames 75 --update-components none \
  --state "$OUT/right-observe.json" --step "$HISTORY"/worldcode_*
python3 scripts/rig_status.py --state "$OUT/right-observe.json" --json
```

`rig_status.py` 区分当前统计和上次发布的依据。`current fits` 给出当前版本之后重新积累的轴和中值，刚发布时可能为空。`last acceptance` 给出上次发布时各验证窗中最小的极线降幅、最小的独立投影降幅，以及有多少窗口使用了额外的有符号深度检查。`last publication` 是实际写入的局部旋转向量。`--json` 的 `recovery` 字段包含生效的每轴门槛、逐路标改善门槛和监测通过次数。

如需评估更保守的写入策略，可在下发监测和发布命令时都增加 `--min-rotation-deg 0.50`，并为每个配置指定独立的新状态路径。该量约束两个估计器在同一局部轴上都支持的修正幅度。运行中无法知道真正的注入角。以 F61 右手正 X 轴的 14 段为例，0.50° 的门槛会保留 0.60° 注入产生的候选，但阻止 0.55° 注入的更新。左手 0.50° 注入仍可通过。各手腕、轴向、设备须分别验证。下文主试验使用恢复模式的默认有效最小分量 0.35°。

只监测时，达标事件为 `monitor_pass`，当前版本不改变。要允许发布，另建状态并使用 `--update-components 1.rotation`。左手使用 `--pair left-hand --offset-ms -12.25` 和另一份状态。若已有同策略状态，续跑时会从文件恢复窗长、阈值和更新权限。

```bash
python3 scripts/rig_calibration.py --online --stereo-recovery \
  --sentinel-root "$SENTINEL" --pair right-hand --offset-ms -13.25 \
  --calib-yaml "$CALIB" --window-frames 75 --update-components 1.rotation \
  --state "$OUT/right-recovery.json" --step "$HISTORY"/worldcode_*

python3 scripts/prepare_worldcode.py --worldcode "$NEXT" --out "$OUT/next" \
  --trinocular --pair right-hand --scale 0.5 --calib-yaml "$CALIB" \
  --rs-time-offset-ms -13.25 --sentinel-root "$SENTINEL" \
  --online-rig-state "$OUT/right-recovery.json" --temporary-frames --keep-frames
```

**生效时间**取决于地图边界。标定器从更新后的下一窗开始以新版本统计。Tiger 在下一段新建地图时读取已验收的版本。`rig_applied.json` 记录进入这段定位时的实际几何和版本。正在运行的地图不切换外参，已经丢失的轨迹不会自动补回。仅用 `--rig-state` 可读取冻结状态而不继续标定。原始 YAML 不会被覆盖。

实时接入使用 `rolling_policy("1.rotation", window_frames=75, stereo_recovery=True)` 创建配置，再按 [LiveRig 接口](isuit-rolling-rig.md#实时接入和重启)送入同步图像和 IMU。后台线程的追踪或拟合积压会导致丢窗并中断连胜。离线按采集顺序重放的第几窗达标，不能直接解释为实时运行时延。

## 为什么另设恢复路径

普通滚动策略的旋转单步上限为 0.8°，相对输入的累计上限为 1°。即使拟合方向正确，大改动也会被拒绝。初始副目重投影过滤还会用当前外参筛点，偏差越大，保留下来的观测越可能偏向错误几何。固定当前几何重新优化可能失败。直接把上限调高无法解决这些问题。

新选项先通过同名点的极线约束独立求旋转初值，再用完整三目惯性拟合和分轴统计确定候选。验证时直接比较冻结几何在新窗口上的两种角误差。当前外参即使无法完成一次固定几何 VI 优化，也必须能在相同观测上实际计分。失败、缺测、地图尺度不可靠都不记为胜出。

## 从匹配点到候选

1. **观测和运动。** 保留原有的相机同步、IMU 覆盖、转动及多轴激励、加速度变化、图像空间覆盖和长轨迹检查。窗口不重叠。默认每窗 60 帧，15 Hz 下约 4 秒。75 帧约 5 秒。每个合格窗口最多投一票。轨迹 ID 和帧号在对应关系建立时确定，不使用当前副目姿态筛点。
2. **初始旋转。** 对同一时刻、同一主目路标的左右单位视线配对。用主目到 IMU 的旋转将角速度变换到主目坐标系，补偿两次行曝光之间的角位移和 IMU 杆臂。初值阶段忽略短时间内的线速度，后续 VI 求解显式建模速度和曝光时间。剔除接近极点的匹配，至少保留 120 次观测、40 个路标和 12 帧。
3. **稳健极线求解。** `R` 将副目射线 `b` 转到主目，`a` 为补偿后的主目视线，`t` 为补偿后的基线。对单位法向 `n = normalize(a × t)`，残差为 `nᵀ R b`，即视线到极平面夹角的正弦。先用加权视线对齐起步，随后在 SO(3) 上迭代，Cauchy 角尺度从 2° 递减到 0.16°。每条轨迹的初始总权重为 1。拒绝正规矩阵条件数大于 80、迭代不收敛、路标角误差中位数超过 0.25° 或 P90 超过 1° 的窗口。该约束对基线绝对长度没有直接观测能力。
4. **完整拟合。** 以极线旋转初始化副目，在此基础上做 18 维三目和 IMU 优化，最多 32 次迭代。方向、长度和主目 IMU 外参仍然参与拟合。Schur 补剔除局部变量后，沿用可观性、协方差和先验影响检查。将初始旋转与增量按顺序相乘，再相对当前版本取 SO(3) 对数。不能把不同起点的旋转向量直接相加。
5. **逐轴筛选。** 在副目本地坐标系的旋转向量上判定。联合拟合和极线拟合各自的分量中值都须达到 `max(0.35°, --min-rotation-deg)`。两中值相差不超过 0.25°，各组至少 75% 的结果与联合中值同号，极线分量 MAD 不超过 0.16°。两种拟合共享像素，一致性仅作为否决条件。0.35° 的门槛用于抑制稳定的伴随偏差，真实设备的公差仍需单独评估。可将 `--min-rotation-deg` 提高到 6° 以内。
6. **跨窗统计。** 将未通过的轴置零，再计算联合估计的几何中位数。每个历史截面独立重算轴选择，轴掩码切换会反映到中值漂移。保留最近 24 个有效拟合，最多追溯 600 秒，另保留重建稳定性所需样本。最少 12 窗，沿用[稳健离散度、删块影响、先验牵引和稳定平台](isuit-rolling-rig.md#中值稳定性和置信度)检验。更新量须大于三倍不确定度指标。未经投影的联合分量中值范数、单次修正角和累计偏离输入旋转都不得超过 6°。超限时拒绝整次提议，不裁剪。

## 后续窗口如何决定是否更新

候选冻结时保存输入版本、拟合观测、选中的轴和具体旋转。当前检查窗只能否决该候选，不能改写它。新窗口继续贡献统计。中值移动超过 0.04°、失稳，或任何选中轴在当窗的两种新估计中有一项更接近当前值，都不能计为胜出。

| 比较 | 必须满足的条件 |
|---|---|
| 同步双目极线角 | 每个路标先取中位数。相对当前值，中位数至少下降 15%，P90 不升，至少 60% 的路标改善。候选中位数 ≤0.35°，P90 ≤1.25° |
| 主目和 IMU 独立建图 | 不使用副目或上视决定深度。主目相对尺度标准差 ≤5%，同一批路标深度在 0.12 m 以上、距离小于 4 m。至少 100 次观测、20 个路标和 5 帧 |
| 预测副目投影 | 全部观测的中位角误差至少下降 5%，每个路标一票的中位角误差至少下降 15%。两种 P90 都不升，至少 60% 路标改善。全部观测的候选中位数 ≤10 mrad，P90 ≤25 mrad |
| 深度 | 独立主目地图的对数深度比，取逐路标中值。绝对误差中位数和有符号中位数的绝对值均不能比当前值恶化超过主目尺度标准差。下述额外判据只适用于有符号项 |

**深度正负抵消。** 大角度偏差会让一部分点看起来偏远、另一部分偏近。旧几何的有符号中位数有时接近零。只有极线和逐路标投影都至少改善 50%、绝对深度误差中位数与 P90 都严格下降、且超过一半路标的绝对深度误差下降时，才评估有符号差值的删块敏感性。按每条轨迹的帧号中位数排序分六组，依次删组，求有符号偏差绝对值之差的最大变化 `I`。相对尺度标准差为 `σ` 时，允许的变化最多为 `hypot(σ, min(σ, I))`，上界为 `√2 σ`。这是一条经验保护条件，不是统计显著性检验。

两类逐路标改善率的较小值作为本窗得分。`--gain-pct` 只能提高各自的最低门槛。默认要求同一冻结值在三个连续窗口中全部通过，不能设置更少。间隙超过 0.5 秒、丢窗或失败会清零。若启用已有的 `--allow-motion-pause`，另有一次弱激励暂停的加强路径，要求多赢一窗、逐路标门槛翻倍。报告中的新路径使用严格连续验证。

候选通常检查到 `3 × wins` 窗为止。如果已经连胜，允许恰好完成当前连胜所需的额外窗口，不能在预算外重启连胜。120 秒验证期限和 600 秒历史期限始终有效。重启时读取状态会重建中值、候选、每窗得分、连胜和实际变换。撤回试验时，用原始 YAML、不加载该状态并新建地图。不要直接改写状态内的 `active`。

## 重现实验

```bash
python3 scripts/rig_rotation_trial.py --calib-yaml "$CALIB" --pair right-hand \
  --camera 1 --axis 1 0 0 --angle-deg 1.0 --out "$OUT/right-x1.yaml"
```

只对副目自身坐标系的 X 轴右乘 +1°，平移保持逐元素不变。`--axis` 接受任意非零三维方向，会归一化。`--camera 2` 可用于上视干扰对照。已有文件不会覆盖。标定拟合和使用标定结果时都传入这一份受扰副本，用全新的状态文件。未注入的原始标定只用于对照。每个角度单独建状态，避免在同一时间线上重复使用同一批像素。

## 单段动捕复验

下例复现副目局部 X 轴 +1° 的一组对照。先执行上面的误差注入命令生成 `right-x1.yaml`。`CALIB` 保持指向未注入的原始标定，`GT_CAMERA` 是 `NEXT` 对应的主目光心 TUM 真值，`BIN` 是 Tiger 的可执行文件。使用全新的输出目录。以下历史输入和测试录制必须属于同设备和同一只手，覆盖的时间区间不得重叠。

```bash
set -e
TRIAL="$OUT/right-x1.yaml"
STATE="$OUT/trial-x1.json"
python3 scripts/rig_calibration.py --online --stereo-recovery \
  --sentinel-root "$SENTINEL" --pair right-hand --offset-ms -13.25 \
  --calib-yaml "$TRIAL" --window-frames 75 --update-components 1.rotation \
  --state "$STATE" --step "$HISTORY"/worldcode_*
python3 scripts/rig_status.py --state "$STATE"

for kind in reference current applied; do
  yaml="$TRIAL"
  options=()
  if [[ "$kind" == reference ]]; then yaml="$CALIB"; fi
  if [[ "$kind" == applied ]]; then options=(--rig-state "$STATE"); fi
  python3 scripts/prepare_worldcode.py --worldcode "$NEXT" --trinocular \
    --pair right-hand --scale 0.5 --rs-time-offset-ms -13.25 \
    --calib-yaml "$yaml" --gt-tum "$GT_CAMERA" --temporary-frames --keep-frames \
    --out "$OUT/$kind/data" "${options[@]}"
  python3 scripts/run_auxiliary_ablation.py "$OUT/$kind/data/mav0" "$OUT/$kind/run" \
    --binary "$BIN" --offset-ms -13.25 --global-iterations 200 --modes combined
done

python3 scripts/evaluate_auxiliary.py "$OUT/reference/data/mav0" \
  "$OUT/reference/run/combined" "$OUT/current/run/combined" "$OUT/applied/run/combined" \
  --labels reference current applied --camera-truth-tum "$GT_CAMERA" \
  > "$OUT/paired.json"
```

这里固定三组的主目到 IMU 变换。第一组用于检查时间覆盖率。`--camera-truth-tum` 把估计的 IMU 位姿转到主目光心，在三个运行的共同时间上直接插值原始动捕，`ate_cm` 单位为厘米。该选项只给完成了定位且无重启的组评分，并要求共同时间覆盖第一组至少 95%。受扰组无法启动、轨迹中断或末端求解失败时，单独保留失败记录并评估可用组。不能把缺失的 ATE 记为零。主试验中在线轨迹完整而末端失败的情况另外保留了在线分数。
