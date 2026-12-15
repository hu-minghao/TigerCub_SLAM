# 光照变化下的跟踪恢复与 G2LF-VIO 调研

## 结论

TigerCub 最值得先验证的是**保留曝光补偿灰度 LK，用几何预测扩大捕获范围，在第一次位姿求解支撑不足时主动回收地图观测**。对进入搜索范围的图块，再用局部增益与偏置模型、归一化相关和稳健残差抵抗光照差异。G2LF-VIO 的设计启发是把候选捕获、亚像素精修、几何验收分开设计。学习式全局搜索适合作为单独的恢复对照。 [G2LF-VIO §II](https://doi.org/10.1109/TII.2026.3750849) · [前次调研和受控实验](illumination-robust-optical-flow.md)

## 为什么光照变化会让 LK 掉点

LK 用局部图块对齐来更新像素位置。在当前初值附近，它把窗口内的强度差近似成图像梯度乘以一个小的位移更新。光照造成的强度差也进入这条方程，其中与图像梯度相关的部分可能被误认为运动。这里有三类独立故障。 [Lucas–Kanade 框架](https://www.ri.cmu.edu/publications/lucas-kanade-20-years-on-a-unifying-framework/) · [Shi–Tomasi](https://publications.ri.cmu.edu/good-features-to-track)

| 故障 | 前端表现 | 对应改法 |
|---|---|---|
| 同一位置的像素值改变 | 正确位置的光度残差仍然很大，估计发生偏移或前后向检查失败 | 线性化和曝光先验，估计共享或局部光度增益和偏置，用稳健损失处理阴影边界与坏像素 |
| 初值在正确匹配的收敛范围之外 | 一加同一几何初值，原来找不到的点就可能复现，单纯替换图块代价仍会失败 | KB4 地图重投影、预测流或受限搜索先给粗位置，再用局部亚像素对齐 |
| 局部缺乏可辨认结构 | 饱和、模糊、噪声或单向边缘使位移信息不足，可能出现自洽误跟 | 有效像素与双方向结构门槛，从其他地图区域、边缘法线或其他传感器获得约束，几何验证后的观测才用于位姿 |

对图块候选，可用 `当前强度 ≈ a × 参考强度 + b`。若相机响应近似线性且曝光可信，则把已知曝光比作为 `a` 的先验，通常先用一组可靠块估计共享增益。只有结构充分且全局补偿剩余残差明显时，再允许局部小幅修正。若每个弱纹理块都可以自由拟合 `a` 和 `b`，同一优化也可能把运动造成的差异吸收到亮度参数中。可在优化里对 `a,b` 加约束，在剔除光度自由度后检查两方向位移约束，拒绝结构不足的块。两帧归一化后梯度再大，也需要检查原始可用像素、清晰度和信噪比。 [增益自适应 KLT 与光度标定](https://arxiv.org/abs/1710.02081) · [局部仿射光度与跟踪](https://www.eng.auburn.edu/~roppeth/courses/7970%202015A%20AdvMobRob%20sp15/literature/jin%20favaro%20soatto%20modified%20KLT.pdf)

前后向一致性可以筛掉部分错位，也可能在重复纹理上正反都收敛到同样的错误对应。候选最好同时满足近邻窗口中唯一或足够突出的匹配峰、足够的有效结构、几何重投影和空间覆盖要求。阻尼可防止病态求解给出过大的迭代步长，无法补充缺失的方向约束。 [G2LF-VIO §II-D、§II-F](https://doi.org/10.1109/TII.2026.3750849)

## G2LF-VIO 的论文和本地实现

1. **找粗位置。** 论文用轻量骨干与带位置编码的注意力，在 1/16 特征网格上做全图相关。对每个参考位置，将概率过低的目标格点去掉，对其余格点加权取期望，再在稀疏角点位置采样粗位移。走廊的门框等重复结构可能留下两个强峰，期望坐标可能落在两峰之间，仍需峰值歧义和几何检查。 [G2LF-VIO §II-B](https://doi.org/10.1109/TII.2026.3750849)
2. **局部精修。** 高层上下文调制低层特征，在 1/8、1/4、1/2 尺度上用多通道 LK。实例归一化在每帧、每个尺度、每个通道的空间维度单独做，缓解通道振幅失衡。依据 Hessian 的迹加阻尼并限制每步位移。它依赖训练得到的特征一致性，实例归一化本身无法消除局部阴影或饱和。论文部署的时序细化迭代为 1/1/2，双目使用较短的细化调度。 [G2LF-VIO §II-C、§II-D、§II-F](https://doi.org/10.1109/TII.2026.3750849)
3. **保留经过验证的轨迹。** 论文把检测打分与粗定位、最终精修的稳定性关联，并做时序和双目几何筛选。对原始 KB4 鱼眼，双目搜索应使用原始相机模型对应的极线曲线或几何校正后的坐标，不能直接将原图 `y` 锁定。 [G2LF-VIO §II-E、§II-F](https://doi.org/10.1109/TII.2026.3750849) · [本仓库鱼眼相机几何](../../src/frontend/raw_stereo_frontend.cpp)
4. **证据范围。** 论文在场景隔离的 TartanAir 中，真实位移大于 50 px 的点，3 px 以内比例从零初值灰度 KLT 的 6.3% 提高到全局粗匹配的 23.6%，完整级联为 41.9%。论文另报告强合成模糊仍会降低正确保留率。该结果支持扩大捕获范围与加入局部精修，对 corridor4 曝光跳变的通过率没有直接证据。 [G2LF-VIO 图 5、表 VIII](https://doi.org/10.1109/TII.2026.3750849)

本地项目包含两条路径。`g2lf/` 是采用 LET-Net2 的架构级原型，`g2lf_paper/` 则用灰度 MobileNetV4、全局相关、CGM 和多通道 LK 进行缩比复现。项目 README 的 hard 单应指标、相对严格 KLT 的坐标差、运行耗时对应各自设置。其真实序列比较把严格 KLT 当代理参考，轨迹寿命还会受 coast、ID 重关联和显示策略影响。ROS 接口过滤 trial/coast 后发布单相机观测，直接接入 TigerCub 原始鱼眼双目仍需适配。局部复现的部分模式使用 10/10/10 迭代，与论文部署的调度不同。 [本地复现说明](/home/huminghao/AI_project/g2lf_vio_repro/README.md) · [全局粗定位](/home/huminghao/AI_project/g2lf_vio_repro/g2lf_paper/global_corr.py) · [多通道 LK](/home/huminghao/AI_project/g2lf_vio_repro/g2lf_paper/lk.py) · [ROS 发布](/home/huminghao/AI_project/g2lf_vio_repro/scripts_paper/ros_g2lf_features.py)

## G2LF 之外值得比较的方法

| 路线 | 文献或官方实现做法 | 对鱼眼走廊的适用条件 |
|---|---|---|
| 采集端主动曝光 | Zhang、Forster 与 Scaramuzza 用可用于定位的图像梯度做曝光目标，利用相机响应函数预测曝光变化对梯度的影响，并在 SVO 中显式处理变化的曝光。论文报告挑战 HDR 环境中的改善。 [ICRA 2017 论文](https://rpg.ifi.uzh.ch/docs/ICRA17_Zhang.pdf) · [官方实现](https://github.com/uzh-rpg/active_camera_exposure_control) | 自有相机可保存每帧实际曝光与模拟/数字增益并同步双目，优先保住有纹理、有几何价值的区域，限制曝光时长以控制模糊。离线 corridor4 的采集已完成，只能利用已有元数据，不能改变已经发生的饱和或欠曝。 |
| 逐帧光度标定与局部仿射 | DSO 显式建模相机响应、暗角、曝光及剩余仿射亮度变化。Omnidirectional DSO 在鱼眼投影下联合优化光度和几何参数。Bergmann 等以增益自适应 KLT 提供对应，用于估计未知曝光、响应函数和暗角。 [DSO 官方页](https://www.vision.in.tum.de/research/vslam/dso) · [Omnidirectional DSO](https://arxiv.org/abs/1808.02775) · [Bergmann 等人的在线光度标定](https://arxiv.org/abs/1710.02081) | 已知元数据且响应近线性时优先用全局补偿。对可见但有局部光度变化的图块，再用 `I当前(W(x)) ≈ a·I参考(x)+b` 的低自由度模型，给 `a` 加曝光或全局估计先验，掩蔽黑位和饱和样本。暗角随成像位置变化，鱼眼周边需要单独验证。自由估计增益与偏置会增加退化可能，尤其是低方差和有效样本过少的区域。 |
| 梯度、ZNCC/ECC 与 Census | Brox 等在光流能量中联合亮度和梯度恒常。图块 ZNCC 对每块减均值并除以标准差，可抵消块内一致的正仿射亮度变化。Evangelidis 与 Psarakis 研究了基于光度不变相关系数的亚像素配准。Census 利用局部像素强度顺序，Hafner 等将其与对单调亮度变化的鲁棒性关联。 [Brox 等人](https://lmbweb.informatik.uni-freiburg.de/Publications/2004/Bro04a/) · [ECC 论文](https://pcv.oss-cn-shanghai.aliyuncs.com/wp-content/upload/2021/06/PAMI_2008.pdf) · [Census 光流分析](https://www.mia.uni-saarland.de/Publications/hafner-ssvm13.pdf) | 单纯梯度差可以消除常量亮度偏置，梯度幅值仍受曝光倍数影响。ZNCC 和 Census 宜作为预测位置附近的粗候选评分，再以掩膜、唯一性、连续亚像素细化及几何验收收尾。低信噪比会反转像素排序，弱纹理标准差过小，反光、跨图块的阴影边界和重复纹理都会使这些代价失效。 |
| 大位移的粗初值与历史观测回收 | VINS-Fusion 使用运动预测初始化短金字塔 LK，跟踪数不足时再用深金字塔重试。LightGlue 在两幅图的局部描述子之间用跨点上下文匹配。匹配结果可以给预测失准的像素提供独立候选。 [VINS-Fusion 官方实现](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/blob/master/vins_estimator/src/featureTracker/feature_tracker.cpp) · [LightGlue 论文](https://openaccess.thecvf.com/content/ICCV2023/papers/Lindenberger_LightGlue_Local_Feature_Matching_at_Light_Speed_ICCV_2023_paper.pdf) · [LightGlue 官方实现](https://github.com/cvg/LightGlue) | 优先复用已有 3D 地图点，用预测位姿和 KB4 模型投影给 LK 初值。支撑低时，从能看见同一地图点的历史关键帧做有限范围匹配，找到候选后再做亚像素细化和 3D–2D 几何检查。跨较大外观差异时，可低频启用学习匹配，但官方权重需配套描述子，夜间或鱼眼上的恢复能力仍需验证。前后向通过只是环路一致，重复走廊中可能稳定地往返于错误位置。 |
| 运动模糊建模 | MBA-VO 估计曝光期间的相机局部轨迹，通过将较清晰的参考图按估计运动重新模糊后再对齐。它展示了把运动模糊当成成像过程处理的路线。 [MBA-VO 论文](https://openaccess.thecvf.com/content/ICCV2021/papers/Liu_MBA-VO_Motion_Blur_Aware_Visual_Odometry_ICCV_2021_paper.pdf) · [官方仓库](https://github.com/ethliup/MBA-VO) | 对实时稀疏跟踪，先量化模糊强度与图块信息量，短时严重模糊时用可信运动先验维持待验证状态，待清晰帧再回收地图点。低照度会促使相机拉长曝光，但一次曝光跳变或光流点骤减本身不足以证明存在运动模糊。只有在可辨认的模糊主导数据上，才值得做完整的曝光期运动建模。 |

优先做相同观测输入的两个独立消融。一组只改初值（上一像素与 KB4 预测投影比较），另一组固定初值只改残差（当前曝光补偿与局部仿射、ZNCC 对照）。在失效后单独记录历史地图点恢复是否成功，避免将新增普通角点、正确回收旧地图点与误匹配混为一谈。短段指标包括通过验证的可重投影 3D–2D 对应、图像分布、位姿接受率及耗时，随后用完整序列和独立场景确认。上述文献支持这些机制，各方法对 TigerCub 的收益仍待测量。

## 对 corridor4 应优先解决的环节

基线在第 630 帧通过左目 LK 的观测为 85 条，到第 642 帧为 29 条，PnP 只剩 14 个内点。前端重定位最佳关键帧只有 3 个对应，距离进入几何验证的 30 个匹配很远。直接换成 LET-Net2 单通道特征图和直接换成 Basalt LSSD，都曾早于灰度基线丢跟。Basalt LSSD 在合成局部亮度变化实验中的正确对应明显增加，但用真实双目全序列配准时没有延长跟踪。换光度代价只能解决仍有足够观测且投影初值合适的那部分问题。 [曝光补偿 LK 实现](../../src/frontend/exposure_temporal_flow.cpp) · [PnP 和重定位调用](../../src/frontend/frame_tracker.cpp) · [重定位门限](../../src/frontend/snapshot_relocalization.cpp) · [受控光流对照](illumination-robust-optical-flow.md)

双目 `local_map_tracking` 当前默认关闭。即使显式开启，`RecentMapTracker::Refine` 也在首次位姿求解或重定位成功后运行。若两条路径都失败，前端会提前返回。现有局部地图投影已经具备根据地图点预测 KB4 像素、用投影初始化 LK 以及对候选作几何筛选的能力。可优先复用预测和候选生成，单独做一次前置、受预算约束的恢复试验。先验证新增候选，再将它们与原有可靠观测合并重新求姿态。不要把投影本身作为测量。 [默认配置](../../include/tiger_vslam/euroc.h) · [前端阶段顺序](../../src/frontend/frame_tracker.cpp) · [带投影初值的候选跟踪](../../src/local_mapping/local_projection.cpp)

### 建议的验证顺序

1. **先单独验证初值。** 固定曝光补偿和灰度 LK，使用同一帧、同一地图快照和相同角点，比较上一帧像素与预测位姿下的 KB4 投影初值。先用已有视觉运动预测。有独立验证过的惯导时，可增加对旋转初值的消融。统计预测点和测得点的距离、每个图像区块的支持和最终内点。
2. **再单独验证光度代价。** 固定初值，比较现有曝光 LK、曝光先验加有界局部仿射亮度拟合、ZNCC 粗搜索加亚像素精修。对黑位、饱和、遮挡及近零方差图块做掩膜或拒绝。已知曝光比对整帧进行光度补偿，对明显变化的局部再建模。不要直接从全部灰度图切换到某一种替代图块代价。
3. **最后验证恢复链。** 支撑快速下降或第一次 PnP 失败时，从近期关键帧中找仍可见的已有地图点，优先在预测位置小范围搜索。搜索范围随预测不确定性小幅增加。局部候选找不到才在有限候选关键帧上尝试学习匹配。精修后按 KB4 重投影验证，必要时结合右目极线、唯一性、空间覆盖和地图点去重。连续弱观测时可保留轨迹预测用于下一帧搜索，预测值不写为已测像素。

短段至少涵盖第 380～455 帧和第 610～670 帧。便于隔离原因的对照使用同一快照和输入观测，端到端验证使用相同配置重复真实回放。记录曝光比、饱和与黑位比例、有效图块比例、最小特征值或条件数、前后向通过数、PnP 内点数、独立回收的地图点数、空间分布及前端 p50/p95。最终比较完整序列通过率和 ATE/RPE。全序列分数只用于完整运行，共同前缀标明观测与优化范围。除此之外，用有曝光跳变、恒定弱光和明显运动模糊的独立片段检验针对性。 [Eigenvalue 选点依据](https://publications.ri.cmu.edu/good-features-to-track) · [主动曝光与可用梯度](https://rpg.ifi.uzh.ch/docs/ICRA17_Zhang.pdf)

### 本地运行记录

```text
results/corridor4-tracking.gIxg1Z/probe.log
results/basalt-lssd-replay.Pu1WS7/report.md
results/letnet-flow.SMbdUS/report.md
```
