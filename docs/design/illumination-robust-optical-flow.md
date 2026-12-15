# 光照变化下的稀疏光流跟踪调研

## 对 TigerCub 的结论

有可信曝光时间、亮度变化主要是整帧乘性变化时，当前曝光补偿是有竞争力的基线。局部光照变化或曝光元数据缺失时，优先试验 **Basalt 风格的均值归一化图块光流**。已知位移实验中，Basalt 图块求解器在非均匀亮度变化下，把 979 个角点中的正确对应从 551 个提高到 905 个，误跟从 59 个降到 1 个。结果来自图块对齐实验，完整 SLAM 的恢复率、ATE 和耗时仍需验证。

corridor4 原始鱼眼双目的诊断回放中，左目 LK 通过数从第 630 帧的 85 个降到第 642 帧的 29 个。失败帧的 PnP 内点为 14 个，近期关键帧中最佳重定位匹配只有 3 个。因此需要分别验证稳健光流能保住多少已有观测，以及跟踪支撑快速下降时，能否从局部地图回收额外的有效观测。第一轮对照使用相同的几何验收门限。 [TigerCub 曝光光流](../../src/frontend/exposure_temporal_flow.cpp) · [鱼眼位姿验收](../../src/frontend/stereo_model_tracking.cpp) · [前端重定位](../../src/frontend/snapshot_relocalization.cpp)

## Basalt 的实现

- 光流论文补充材料明确使用逆组合 KLT、局部缩放平方差 LSSD 和二维刚体变换 SE(2)。对参考块和当前候选块分别除以各自的平均强度，比较归一化后的像素。若当前块约为参考块的固定正倍数，分子和均值同时缩放，倍率会抵消。加性亮度偏移、饱和、运动模糊和接近无纹理的图块仍会影响结果。 [Basalt 论文补充材料 §I](https://www.usenko.net/pdf/usenko2020nfr_supplemental.pdf) · [图块残差和雅可比](https://github.com/VladyslavUsenko/basalt/blob/9656344/include/basalt/optical_flow/patch.h)
- 本地检出的 `9656344` 默认设置为 `frame_to_frame`，上一帧作为参考，使用 51 点采样图案、金字塔最高层 3、每层最多 5 次迭代和平方回查阈值 0.09，即约 0.3 px。`patch` 模式复用轨迹创建帧的模板，可作为漂移对照。参考帧选择、图块旋转、采样和回查都会影响结果。 [默认配置](https://github.com/VladyslavUsenko/basalt/blob/9656344/src/utils/vio_config.cpp) · [逐帧光流实现](https://github.com/VladyslavUsenko/basalt/blob/9656344/include/basalt/optical_flow/frame_to_frame_optical_flow.h)
- Basalt 按网格补角点，在双目匹配后用相机反投影得到的视线作极线检查。本地 EuRoC 数据读取支持曝光字段，上述逐帧光流的 LSSD 代价由两帧图块强度求得。不能从 Basalt 整体的 VIO 结果单独推断光流模块对 TigerCub 的收益。 [补点与极线检查](https://github.com/VladyslavUsenko/basalt/blob/9656344/include/basalt/optical_flow/frame_to_frame_optical_flow.h) · [EuRoC 数据读取](https://github.com/VladyslavUsenko/basalt/blob/9656344/include/basalt/io/dataset_io_euroc.h)

## 其他前端和论文

| 方法 | 一手资料中的做法 | 对 TigerCub 的启发 |
|---|---|---|
| Gain-adaptive KLT | Kim 等人的增益自适应 KLT 在金字塔中联合估计各角点位移和同一帧对共享的亮度增益。Bergmann 等人沿用了这一前端，用 Schur 补计算公共增益，并在 EuRoC 的强曝光变化帧用图 2 展示普通 KLT 与增益自适应 KLT 的差异。在线标定还进一步利用长轨迹估计响应曲线与暗角。 [Kim 等人原论文](https://people.inf.ethz.ch/~pomarc/pubs/KimCVIU10.pdf) · [Zach 等人的推导与实现](https://people.inf.ethz.ch/~pomarc/pubs/cvgpu2008-preprint.pdf) · [Bergmann 等人 §III、图 2](https://cvai.cit.tum.de/_media/spezial/bib/bergmann17calibration.pdf#page=3) | 有曝光元数据时用已知增益做先验。无元数据时，可尝试从多个可靠的局部匹配共同估计一个比例。全局增益主要处理整幅图的曝光跳变，阴影边界等空间不均匀变化仍需要局部模型。 |
| 局部增益和偏置 | Jin、Favaro、Soatto 在局部配准中显式引入乘性和加性亮度变化。SVO 2.0 用 8×8 图块做特征细化，参考块可能来自较早帧，因此使用仿射照明模型。SVO 的 edgelet 在图像中只约束边缘法线方向，纹理足够时仍优先使用角点。 [Jin 等人论文 §2](https://www.eng.auburn.edu/~roppeth/courses/7970%202015A%20AdvMobRob%20sp15/literature/jin%20favaro%20soatto%20modified%20KLT.pdf) · [SVO 2.0 §V、§XI](https://rpg.ifi.uzh.ch/docs/TRO16_forster_SVO.pdf) | 可在预测位置附近最小化 `I当前 ≈ a·I参考 + b` 残差，使用稳健损失、有效像素掩膜以及最小梯度门槛。已有三维点和历史图块可以补充上一帧 LK 的观测。边缘能在走廊中补充约束，需要沿法线建立测量和权重。 |
| DSO 光度模型 | 对相机响应、暗角及曝光时间建模。实现的两帧光度变换同时考虑已知曝光比和估计的仿射参数。Bergmann 等人在 EuRoC 困难序列的 DSO 对照中报告，单靠其原有仿射亮度优化仍难处理剧烈突变，光度校准后精度改善。 [DSO 官方项目](https://www.vision.in.tum.de/research/vslam/dso) · [仿射变换源码](https://github.com/JakobEngel/dso/blob/master/src/util/NumType.h) · [Bergmann 等人 §V、图 8](https://cvai.cit.tum.de/_media/spezial/bib/bergmann17calibration.pdf#page=7) | 在能获得线性响应、逐帧曝光和暗角标定时，可先比对光度校正的灰度数据。针对鱼眼，应单独验证视场边缘，暗角补偿若强行拉高低信噪比像素会放大噪声。 |
| VINS-Mono / OpenVINS / VINS-Fusion | VINS-Mono 的可选 CLAHE 参数为 `clipLimit=3.0` 和 `8×8` 网格。OpenVINS 支持原灰度、全局均衡和 CLAHE，建立金字塔后做 LK 与几何 RANSAC。VINS-Fusion 官方跟踪器在有预测点时先跑带初始流的浅层 LK，成功点不足 10 时重试较深的常规 LK，另有可选的 0.5 px 回查。VINS-Fusion 该文件中的 CLAHE 代码处在注释块。 [VINS-Mono](https://github.com/HKUST-Aerial-Robotics/VINS-Mono/blob/master/feature_tracker/src/feature_tracker.cpp) · [OpenVINS](https://github.com/rpng/open_vins/blob/master/ov_core/src/track/TrackKLT.cpp) · [VINS-Fusion](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/blob/master/vins_estimator/src/featureTracker/feature_tracker.cpp) | CLAHE 是低门槛对照，宜比较正确内点与耗时，尤其注意直方图逐帧变动、局部噪声放大。用预测位姿和已建点投影初始化 LK 能缩小搜索范围，可与任一光度方法叠加。 |
| ZNCC、Census 候选搜索 | ZNCC 对图块减均值再除以标准差，局部正仿射亮度变化时在理想条件下保持相似度。Census 记录中心像素与邻域像素的大小关系，对同一局部保持排序的单调亮度变化具有不变性。原论文将局部变换用于对应搜索。 [Zabih、Woodfill 原论文](https://woodfill.com/Papers/Census94.pdf) · [Illumination-invariant optical flow 原研究](https://www.sciencedirect.com/science/article/pii/S1077314215002672) | ZNCC 可用于局部地图重投影后的图块恢复，低方差块应拒绝。Census/Hamming 适合作为离散候选搜索，随后用连续残差细化到亚像素。两者都需要位移范围和几何验收，以防走廊中的重复结构产生高分误配。 |
| 学习低照度光流 | *Optical Flow in the Dark* 用模拟低照度 RAW 及相关传感器效应训练光流，另采集 VBOF 多曝光数据评估。作者实验表明，在普通光流模型前加通用增强的效果低于直接做低照度训练。SEA-RAFT 是面向通用稠密光流的对照，Spring 等排名不能直接外推到曝光突变的双目鱼眼。 [Optical Flow in the Dark](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zheng_Optical_Flow_in_the_Dark_CVPR_2020_paper.pdf) · [SEA-RAFT 官方论文](https://arxiv.org/abs/2405.14793) | 若做 GPU 对照，可把稠密光流只用作跟踪初值或低频恢复，再用几何和亚像素细化验收。针对低照度训练的证据，与把通用特征图直接送入普通 LK 是不同的实验。 |
| KLTNet（2026 年预印本） | 低分辨率稠密光流提供初值，再用起始、上一帧和当前帧三块联合细化。论文表 V 在 VINS-Mono 内比较了 KLT、SEA-RAFT-Sparse 与 KLTNet，KLTNet 在 UMA-VI 五组光照场景均报告更低的首尾误差。该指标由仅在首尾有真值的序列决定。 [KLTNet §III、§IV、表 V](https://arxiv.org/html/2608.24544v1) | 固定参考块与近期观测共同细化值得参考。这里是作者报告的单目 VIO 结果，仍需在 TigerCub 鱼眼双目上重新验证，而且当前未核验可复用权重或复现代码。 |

## 验证数据建议

除 TUM VI corridor4 的固定丢跟片段外，可以用 EuRoC Vicon difficult 对照剧烈曝光跳变，用 UMA-VI 的低纹理和室内外动态照明两类序列分别确认效果，避免把不同故障混为一谈。UMA-VI 某些序列只适合比较首尾误差和连续运行率。标准化局部方法需要同时记录暗像素、饱和像素、有效高梯度像素及通过鱼眼重投影验证的数目。 [EuRoC 选段来源](https://cvai.cit.tum.de/_media/spezial/bib/bergmann17calibration.pdf#page=7) · [UMA-VI 官方数据说明](https://mapir.isa.uma.es/uma-visual-inertial-dataset/)

## 走廊图像的已知位移对照

使用 corridor4 左目的 8 张真实图像，为每组固定同一批 979 个起始角点。在图像上合成 (+3, −2) 像素平移和亮度变化。正确对应必须通过各方法的前后向检查，且像素终点误差小于 1 px。表中的第二个数是通过前后向检查但终点误差至少 1 px 的数量。

| 亮度变化 | 普通 LK 正确 / 误跟 | 曝光补偿 LK 正确 / 误跟 | CLAHE LK 正确 / 误跟 | 曝光补偿后 CLAHE LK 正确 / 误跟 | Basalt 图块 正确 / 误跟 |
|---|---:|---:|---:|---:|---:|
| 均匀降至 40% | 7 / 0 | 979 / 0 | 92 / 18 | 660 / 105 | 910 / 1 |
| 均匀降至 65% | 124 / 24 | 979 / 0 | 568 / 129 | 888 / 45 | 911 / 1 |
| 均匀升至 140%，亮区会裁剪 | 249 / 62 | 838 / 0 | 843 / 56 | 934 / 5 | 769 / 5 |
| 降至 65% 并叠加横向亮度梯度 | 131 / 46 | 551 / 59 | 534 / 78 | 734 / 39 | 905 / 1 |

所有方法使用同一 C++ 程序中的同一批图像和角点。曝光补偿组输入合成时已知的整帧增益，即使局部增益变化也只用一个全局比例。CLAHE 参数沿用 VINS-Mono 的 3.0 和 8×8，增强过程不参与角点检测。Basalt 直接使用本地源码的 `OpticalFlowPatch` 与图像金字塔，测试程序只调用两帧的平移、旋转对齐和双向检查，回查阈值为 0.3 px。以同样的 0.6 px 再检查，混合场景为 922 个正确、1 个误跟，说明这一组结果并非仅由更严格的回查门限造成。

这组实验控制了位移和光度扰动，未涵盖真实运动模糊、遮挡、视差变化、地图错误及后端时序。它衡量角点对应的正确性，不能用于推断整条轨迹的精度提升。CLAHE 单独使用时，正确点和误跟可能一起增加，单看前后向通过总数容易高估收益。

## 后续试验优先级

1. **保留现有曝光补偿，独立比较 Basalt LSSD。** 先只替换鱼眼左目时间跟踪的图块代价，复用原始角点、观测 ID、同步左右匹配与 KB4 几何。第一轮固定回查门限和初值以隔离光度代价，再分别加入图块旋转与各自的回查设置。另做灰度曝光补偿加 CLAHE 的独立对照。比较有曝光、无曝光以及遮挡和局部阴影场景。
2. **在支撑低时验证从已有地图恢复观测。** 以前一帧位姿预测及 KB4 重投影为中心，小范围做 LSSD 或 ZNCC 候选搜索，并保留鱼眼重投影验证。右目检查失败时，可对比剔除整条观测与仅剥离右目、左目走现有鲁棒几何验收。先查看新增点的覆盖与误跟，再判断是否接受这个回退。
3. **遇到无曝光元数据，再加共享增益估计。** 比较从可靠图块估计整帧增益和 LSSD 独立归一化。持续弱纹理需要额外约束时再比较边缘法线、地图辅助和学习匹配。按硬件测量新增前端 p50 与 p95。

回放先用 corridor4 第 600～670 帧的诊断计数和通过故障段的比例，再跑完整走廊。对照原始时间戳上的前后向通过数、覆盖、PnP 内点、重定位召回、有效位姿覆盖率及 ATE/RPE。至少重复运行，保留不同丢跟帧，完整和共同范围分别评分。

本地实验文件目录

```text
/home/huminghao/orca/workspaces/learn_vslam/Tiger_VSLAM/results/illumination-flow-research.R2qZwf
```
