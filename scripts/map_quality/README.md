# 点云地图质量评估模块

本模块用于在不要求稠密真值地图的前提下，比较两套 SLAM 点云地图的局部质量、离群点和空间一致性。实现仅依赖 Python 3、NumPy 和 SciPy，可直接读取 PCD 和 PLY 点云。

## 快速使用

先使用 CloudCompare 对候选地图做 **SE(3) 刚体 ICP 对齐**，不要启用尺度变换：

```bash
cloudcompare -SILENT -NO_TIMESTAMP \
  -O candidate_map.ply \
  -O reference_map.ply \
  -ICP
```

其中第一个点云会被注册到第二个参考点云，输出 `candidate_map_REGISTERED.bin` 和 `candidate_map_REGISTRATION_MATRIX.txt`，再将结果以 PLY 导出，或直接使用已有的对齐后地图。不要添加 `-ADJUST_SCALE`。

运行评估工具：

```bash
python3 scripts/map_quality/evaluate.py \
  --reference reference_map.ply \
  --candidate candidate_aligned.ply \
  --reference-name OV \
  --candidate-name Tiger \
  --output-json scripts/map_quality/results/mh01_ov_vs_tiger/metrics.json \
  --output-markdown scripts/map_quality/results/mh01_ov_vs_tiger/metrics.md
```

只评估单张地图时省略 `--candidate`（也可直接把地图路径或运行输出目录作为位置参数，如 `python3 scripts/map_quality/evaluate.py map.pcd` 或 `python3 scripts/map_quality/evaluate.py output/stereo_VI`），工具计算该地图的局部质量指标，并**默认打开交互式 MME 三维可视化窗口**（连续 MME 与阈值分类、阈值/k/点大小滑条）。输入目录时会自动查找 `points.pcd/ply` 和 `poses.tum/trajectory.tum/csv` 等点云与轨迹文件，并将轨迹以洋红线叠加到两个三维视图中，同时标出起点（青蓝★）和终点（橙◆）；若轨迹包含四元数姿态，还会在起点绘制姿态坐标轴（红=X / 绿=Y / 蓝=Z）；也可分开传点云和轨迹：`python3 scripts/map_quality/evaluate.py points.pcd poses.tum` 或 `--trajectory path/to/poses.tum`。批处理或服务器环境加 `--no-show` 关闭窗口。工具支持 `.pcd`（ASCII / binary）和 `.ply`（ASCII / binary little endian）。

## MME 三维质量可视化

`visualize_mme.py` 将每个点的局部 MME 映射为颜色并进行三维可视化：低 MME（局部更紧凑、一致）为蓝紫色，高 MME（局部更离散/混乱）为黄色，无效点为灰色。支持导出静态 PNG、交互式 Plotly HTML 和带颜色/标量字段的 PLY（可用 CloudCompare 或 MeshLab 查看）。绘图需要额外安装 `matplotlib`，导出 HTML 还需要 `plotly`：

```bash
python3 scripts/map_quality/visualize_mme.py \
  --input map.ply --mode knn --k 10 \
  --output-png map_mme.png \
  --output-html map_mme_3d.html \
  --output-ply map_mme_colored.ply \
  --title "Map MME (k=10)"
```

默认命令只导出文件，不会自动弹出窗口。需要立即看到界面时：

- 加 `--show` 弹出 matplotlib 三维窗口（单地图时为带阈值滑条的交互窗口，需要图形界面）
- 生成 HTML 后加 `--open-html` 自动用浏览器打开交互式三维视图，或手动 `xdg-open map_mme_3d.html`
- PNG 用图片查看器打开，着色 PLY 用 `cloudcompare map_mme_colored.ply` 或 MeshLab 打开（`pcl_viewer` 主要支持 PCD/VTK）

```bash
python3 scripts/map_quality/visualize_mme.py \
  --input map.ply --mode knn --k 10 \
  --output-html map_mme_3d.html --open-html
```

可用 `--mode radius --radius 0.5 --min-neighbors 5` 改用固定半径邻域；`--percentile-clip 2 98` 控制颜色拉伸范围；`--plotly-js inline` 可生成完全离线的 HTML（默认 `cdn` 文件更小）。导出的 PLY 包含 `x y z red green blue mme` 字段。


## 最简用法（推荐）

只需要给一个 PCD/PLY 文件或运行输出目录，其他参数都在弹出的 matplotlib 窗口中调节：

```bash
python3 scripts/map_quality/compare_mme.py /path/to/map.pcd
python3 scripts/map_quality/compare_mme.py /path/to/run_output_dir
```

传目录时会自动加载点云和轨迹（若存在）；也可以分开传点云和轨迹文件：
```bash
python3 scripts/map_quality/compare_mme.py points.pcd poses.tum
python3 scripts/map_quality/compare_mme.py points.pcd --trajectory poses.tum
```
轨迹以较细的洋红线显示在两个三维视图中，起点为青蓝★，终点为橙◆；轨迹带四元数时会在起点绘制姿态坐标轴（红=X / 绿=Y / 蓝=Z）。

窗口内实时可调（采用局部 blit 重绘与 kNN 缓存，拖动响应流畅）：
- **MME 分布直方图**：实时显示绿（≤阈值）/红（>阈值）分布与阈值线，**支持直接点击或拖动直方图调整阈值**
- **优/差比例进度条**：底部实时显示全量点云优质点与差质点的百分比和点数
- **三个横向滑块**：`MME 阈值`、`邻域 k 值`（5~30，基于预缓存邻居索引毫秒级重算）、`点云大小`
- **视角与过滤快捷按钮 / 键盘快捷键**：
  - `3D等轴 (1)` / `俯视XY (2)` / `正视XZ (3)` / `侧视YZ (4)` / `重置 (R)`
  - `视野:聚焦/全图 (F)`：自动聚焦主体（P01~P99 + 完整轨迹），避免个别远距离噪点撑大视野
  - `左图:仅优/全部 (G)`：切换左侧连续 MME 图是否仅显示 `MME ≤ 阈值` 的点
  - `右图:隐差/全部 (H)`：切换右侧阈值分类图是否隐藏红色差质点
  - `轨迹:显示/隐藏 (T)`：切换轨迹、起止点与起点姿态坐标轴显示
  - `←` / `→`：微调 MME 阈值（步长 0.05）

## 多地图横向质量对比（推荐）

`compare_mme.py` 用于同时比较多个地图的地图质量，生成的交互式仪表盘包含：

- 指标总表：点数、范围、最近邻间距、占用体素、点数/体素、SOR 离群点、MME 均值/中位数/分位数
- 指标说明表：每个指标的定义和好坏方向
- **3D 点云视图（默认 `--view points`）**：保持原始点云显示，按逐点 MME 着色，多地图共用统一色标；**MME 核心指标、结论和阈值统计显示在三维图右侧面板**中
- **阈值质量分类**：传入 `--mme-threshold T` 后，MME ≤ T 的点/区域显示为绿色（质量优于阈值），MME > T 显示为红色（质量差于阈值），右侧面板同时给出每张地图优于/差于阈值的点比例
- **单地图交互窗口**：单地图运行加 `--show` 会弹出一个 matplotlib 窗口，左侧为连续 MME 三维点云及色阶条，右侧为按阈值划分的三维点云，再右侧为竖直的阈值滑条（默认 -4.0，可实时拖动调节，长度与左侧色阶条一致）和简洁中文指标面板；左右两个三维图的旋转/平移/缩放视角操作完全同步；为提升流畅度交互窗口默认最多显示 12000 点（指标仍按全量点云统计，可用 `--interactive-max-points 0` 显示全部点）
- 可选 **XY 投影 MME 热力图**（`--view xy`）、**3D 体素视图**（`--view 3d`）或点云+热力图同屏（`--view both`）；`--view surface` 仍保留为实验性曲面重建选项
- 指标定义和地图间空间一致性表默认折叠，避免页面信息过载

所有地图共用同一个颜色范围，因此颜色可直接横向比较（蓝紫 = 低 MME 局部质量好，黄色 = 高 MME 局部质量差）：

```bash
python3 scripts/map_quality/compare_mme.py \
  --input ov_map.pcd --label OV \
  --input tiger_map_aligned.ply --label Tiger \
  --mode knn --k 10 --voxel-size 0.5 \
  --view points --mme-threshold -4.0 --point-size 2 \
  --output-html mme_compare.html \
  --output-png mme_compare.png \
  --output-json mme_compare.json \
  --open-html
```

输入地图必须已做 SE(3) 刚体对齐（不做尺度估计）。支持 1 个或多个 `--input`；`--view {xy,3d,both}` 控制视图，默认 `xy`；`--color-range vmin vmax` 可指定共同色标范围；`--show` 可弹出 matplotlib 对比窗口。

## 点数不同的地图横向比较（Density-normalized MapEval）

针对同一场景但点数不同的两张点云，直接用原始点数/原始点距/原始 MME 会产生密度偏差。`evaluate.py` 新增密度归一化 MapEval 风格对比，输出到 JSON 的 `density_normalized` 字段和 Markdown 的 "Density-normalized MapEval comparison" 一节。

算法流程：

1. 两个地图先统一到同一 SE(3) 坐标系，使用固定体素尺寸 `v`（默认 0.5m）分别体素化。
2. 每个占用体素建立高斯分布 `N(μ_v, Σ_v)`；对样本协方差向立方体均匀分布先验 `v²/12·I` 收缩（默认收缩 0.8），避免点数少导致协方差不可靠。
3. **可靠体素过滤**：同图内半径 `2v` 邻域至少有 2 个其他占用体素的体素才参与覆盖/MME/一致性计算；不足的记为孤立体素，作为噪声惩罚。
4. 每个可靠体素只贡献一个等权代表点 `μ_v`，因此同一位置重复增加点数不会提升任何得分：
   - 覆盖率：可靠占用体素数 / 两图可靠占用体素并集大小
   - 跨图支持率：体素在另一地图 `1.5v` 内有占用体素的比例
   - Balanced MME：体素代表点上的 kNN MME（越低局部越一致）
   - 孤立体素比例（越低越干净）
   - 成对指标：容差体素 F1、共享体素高斯 AWD（Wasserstein-2 均值）、SCS、体素 Chamfer/AHD
5. 排序得分：覆盖率 0.35 + 跨图支持率 0.20 + Balanced MME 0.25 + 孤立体素 0.20；各指标按相对优势连续归一化，设置容差防止微小差异误判，得分差超过 0.03 给出 winner；点/体素平均数只展示不计分。

```bash
python3 scripts/map_quality/evaluate.py \
  --reference mapA.pcd --candidate mapB.pcd \
  --reference-name A --candidate-name B \
  --output-json density_eval.json --output-markdown density_eval.md
```

可调参数：`--density-voxel-size`、`--density-match-factor`、`--density-cov-shrinkage`、`--density-mme-k`、`--density-neighbor-radius-factor`、`--density-min-neighbors`。该方法在无稠密真值时给出可复现的相对排序；若有稠密 GT 地图，仍优先用 MapEval 相对 GT 计算 AC/COM/CD/AWD/SCS。

本次 MH_01 结果：[density_normalized.json](results/mh01_ov_vs_tiger/density_normalized.json)、[density_normalized.md](results/mh01_ov_vs_tiger/density_normalized.md)。

### 对比模式可视化

`density_compare.py` 提供点数无关对比的可视化：左右三维体素视图（绿/蓝=双方一致支持，橙=独有可靠覆盖，红=孤立体素/疑似噪声）、两图视角同步、右侧综合得分条/逐项指标更优标记和 Win 结论；支持交互 HTML 和 matplotlib 窗口。

```bash
python3 scripts/map_quality/density_compare.py \
  /path/to/map_a.pcd /path/to/map_b.ply \
  --labels A B --mme-threshold -4.0 \
  --output-html density_compare.html \
  --output-png density_compare.png \
  --output-mme-png mme_threshold_comparison.png \
  --output-json density_compare.json \
  --open-html
```

可视化包含两个页签：
- 密度归一化对比：双方一致支持（蓝/绿）、独有可靠覆盖（橙）、孤立疑似噪声（红）和综合得分/胜出结论
- **MME 与同一阈值对比**：上下两排三维视图，第一排为两图的连续 MME（同一色标），第二排为同一阈值 `--mme-threshold`（默认 -4.0）划分的优/差视图（绿=MME≤阈值，红=MME>阈值），右侧显示逐图 MME 均值/中位数/P05~P95 及优/差比例

加 `--show` 会在**同一个 matplotlib 窗口**中显示全部内容：六个三维视图按 **3 列 × 2 行** 排列（左列密度归一化体素、中列连续 MME、右列同一阈值分类；上排 OV、下排 Tiger），让每个三维视图尽量大；右侧为综合评价/综合得分/MME 指标以及底部横向 MME 色标和阈值滑条。拖动滑条时，中列连续 MME 视图只显示 `MME ≤ 阈值` 的点，右列阈值分类视图和右侧优/差比例实时更新。滑条采用节流 + 局部 blit 重绘（只重绘变化的点云/标题/信息面板，不重绘静态三维坐标框），避免拖动卡顿。所有六个三维视图旋转/平移/缩放同步；`--mme-max-points` 控制 MME 视图显示采样点数（默认 6000，0=全部）。本次结果：[density_normalized.html](results/mh01_ov_vs_tiger/density_normalized.html)、[density_normalized.png](results/mh01_ov_vs_tiger/density_normalized.png)、[mme_threshold_comparison.png](results/mh01_ov_vs_tiger/mme_threshold_comparison.png)。

## 指标说明

| 指标 | 含义 | 方向 |
|---|---|---|
| 自身最近邻距离 | 每个点到同图最近邻的距离，反映采样间距/分辨率 | 越小越密，需结合点数 |
| SOR 离群点比例 | k=10 邻域平均距离超过全局均值 + 3σ 的点占比 | 越低越干净 |
| MME (kNN / 固定半径) | 局部邻域协方差的高斯微分熵均值 `0.5 ln((2πe)^3 det Σ)` | 越低表示局部越紧凑、一致 |
| 地图间单向最近邻距离 | A→B / B→A 的均值、中位数、RMSE、P90、P95 | 反映两图空间一致性 |
| 对称 Chamfer / AHD | 双向最近邻均值之和 / 双向均值较大者 | 越低越一致 |
| 体素 Precision / Recall / F1 | 统一体素网格下的占用体素重合度；Precision 为候选体素被参考覆盖的比例，Recall 为参考体素被候选覆盖的比例 | 越高越一致 |

该工具不执行尺度恢复，输入点云必须已经处在同一米制坐标系中。对于稀疏特征点云，点对点距离和 MME 会受点密度影响，建议同时参考轨迹 ATE/RPE、重投影误差和观测次数；若需要 AC/COM/AWD/SCS 等面向稠密地图的完整指标，可安装 MapEval。

## 本次 MH_01 测评结果

- 详细报告：[results/mh01_ov_vs_tiger/report.md](results/mh01_ov_vs_tiger/report.md)
- 横向对比仪表盘：[results/mh01_ov_vs_tiger/mme_compare.html](results/mh01_ov_vs_tiger/mme_compare.html)
- 3D 体素对比仪表盘：[results/mh01_ov_vs_tiger/mme_compare_3d.html](results/mh01_ov_vs_tiger/mme_compare_3d.html)
- 阈值分类示例（MME=-4.0）：[results/mh01_ov_vs_tiger/mme_compare_threshold.html](results/mh01_ov_vs_tiger/mme_compare_threshold.html)
- 横向对比图：[results/mh01_ov_vs_tiger/mme_compare.png](results/mh01_ov_vs_tiger/mme_compare.png)
- 机器可读结果：[results/mh01_ov_vs_tiger/metrics.json](results/mh01_ov_vs_tiger/metrics.json)、[results/mh01_ov_vs_tiger/mme_compare.json](results/mh01_ov_vs_tiger/mme_compare.json)
- 轨迹精度结果：[results/mh01_ov_vs_tiger/trajectory_metrics.json](results/mh01_ov_vs_tiger/trajectory_metrics.json)

## 参考

- MapEval: Towards Unified, Robust and Efficient SLAM Map Evaluation Framework, IEEE RA-L 2025, https://arxiv.org/abs/2411.17928
- Empir3D: A Framework for Multi-Dimensional Point Cloud Assessment, https://arxiv.org/abs/2306.03660
- Comparing metrics for evaluating 3D map quality in natural environments, Robotics and Autonomous Systems 2024, https://doi.org/10.1016/j.robot.2023.104617
