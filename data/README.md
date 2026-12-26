# 数据与词典

以下命令在仓库根目录运行，示例解压路径为 `results/datasets`。只想检验一次安装时，可以先运行[快速开始中的 EuRoC 双目演示](../README.md#2-跑出第一条轨迹)。

Ubuntu 上可以用 `sudo apt install -y unzip` 安装 ZIP 解压工具。

## EuRoC MH_01_easy

从 ETH Research Collection 的 **Machine Hall Datasets** 中取出 `MH_01_easy/MH_01_easy.zip`。TigerVSLAM 直接读解压后的 `mav0` 目录。 [EuRoC 官方下载页面](https://projects.asl.ethz.ch/datasets/euroc-mav/)

```bash
mkdir -p results/datasets/MH_01_easy
unzip /path/to/MH_01_easy.zip -d results/datasets/MH_01_easy
MH01="$PWD/results/datasets/MH_01_easy/mav0"
ls "$MH01"/cam{0,1}/data.csv
```

### EuRoC Qt 演示短序列

`data/demo/euroc_mh01/mav0` 随仓库提供，约 84 MiB，来自 Burri 等人的 EuRoC MAV 数据集 MH_01_easy。这里从配对帧下标 1040 开始截取了约 6 秒，保留 120 对原图、两侧的原始纳秒时间戳和标定，以及这一时段附近的参考位姿。ETH 将原始数据标为受版权保护、允许非商业使用，本短序列也按该条件提供。 [ETH 数据集与权利声明](https://doi.org/10.3929/ethz-b-000690084)

如需从解压后的原始序列重新提取，可选一个新目录。

```bash
MH01="$PWD/results/datasets/MH_01_easy/mav0"
python3 scripts/prepare_euroc_demo.py "$MH01" --output results/datasets/mh01_demo/mav0
```

可用 `--start` 和 `--frames` 提取另一段。使用 Docker 时，从宿主机挂载数据目录。

## KITTI 00

下载 **odometry data set (grayscale)**，解压 `dataset/sequences/00`。仓库的适配器提供时间戳索引、标定和参考轨迹。用软链接接入两侧 PNG，图像文件名须与各自的 `data.csv` 一致。 [KITTI Odometry 官方下载页面](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

```bash
mkdir -p results/datasets/kitti
unzip /path/to/data_odometry_gray.zip 'dataset/sequences/00/*' -d results/datasets/kitti
kitti00="$PWD/results/datasets/kitti/dataset/sequences/00"
test -f "$kitti00/image_0/000000.png" && test -f "$kitti00/image_1/000000.png" \
  && ln -sfnT "$kitti00/image_0" data/adapters/kitti00/mav0/cam0/data \
  && ln -sfnT "$kitti00/image_1" data/adapters/kitti00/mav0/cam1/data
```

### KITTI 00 单目 VIO

只需要 Odometry 00 的矫正左图。上面的双目索引和 ROS 图像包均不含 IMU。按 [KITTI 里程计开发包](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_odometry.zip) 的序列映射，00 对应 [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) 的 `2011_10_03_drive_0027`。使用 `_extract.zip` 原始 OXTS 测量和同日标定，`_sync.zip` 的低频数据不适用。

在工程根目录运行。准备和评测脚本依赖 NumPy、SciPy、PyYAML 和 OpenCV。以下两步每台机器只需执行一次。两条命令都要求目标目录尚不存在，已经准备好的目录可以直接复用。

```bash
# 仅从 KITTI 官方存储按范围获取 OXTS、左目时间戳、ZIP 目录和标定，合计约 36 MB
python3 scripts/fetch_kitti00_imu.py results/datasets/kitti00-raw

# 本机矫正左图在 $HOME/data/00/image。标准解压目录可换成 "$kitti00/image_0"
python3 scripts/prepare_kitti_vio.py \
  results/datasets/kitti00-raw/oxts.zip results/datasets/kitti00-raw/calib.zip \
  results/datasets/kitti00-vio/mav0 --images "$HOME/data/00/image"
```

如果已经有原始包，可跳过下载，直接传入 `2011_10_03_drive_0027_extract.zip` 和 `2011_10_03_calib.zip`。省略 `--images` 时使用仓库纯视觉适配目录的 `cam0/data`。图像只创建符号链接。加 `--no-reference` 可跳过真值读取和导出，此时仍能运行 VIO。

适配器逐帧核验 Odometry 相对时间，在原始左目序列中唯一匹配到下标 5 至 4545，使用原始纳秒时间。按 [KITTI Raw 开发包](https://s3.eu-central-1.amazonaws.com/avg-kitti/devkit_raw_data.zip) 的定义提取机体系 `wx wy wz` 和 `ax ay az`。不使用经纬度、姿态、速度、右图或点云作为估计输入。按时间重排后，8 条内容相同的重复包被合并，保留 45,692 条 IMU 测量。时间相同但测量不一致时直接报错。

机体原点取 IMU，车头方向为 x 轴，左侧为 y 轴，上方为 z 轴。矫正左目外参按 `T_CB = R_rect_00 · T_C0_V · T_V_B` 计算。相机 `T_BS` 写入其逆，评测参考转换为 `T_WB = T_WC · T_CB`，包括杆臂平移。IMU 白噪声和随机游走使用工程初值，记录在生成的 `imu0/sensor.yaml`。时间偏移的符号为 `t_imu = t_cam0 + time_offset`。

`kitti.json` 记录对齐起点、重复包和 11 段超过 20 ms 的 IMU 间隔。其中 9 段超过 1.5 秒。断流期间保留图像跟踪，禁用跨缺口预积分，高频里程计会中断，恢复后从新的有效状态继续。运行和评价命令见[数据集命令](../docs/getting-started/dataset-commands.md#kitti-00)。

### KITTI 00 双目 VIO

单目和双目共享同一份 OXTS、参考轨迹和左图。已有上面的单目目录时，下面的命令会先核验时间戳、标定及 IMU 文件，再新增 `cam1`，保留已有的 `gnss0` 和 `cam0`。

```bash
python3 scripts/prepare_kitti_vio.py \
  results/datasets/kitti00-raw/oxts.zip results/datasets/kitti00-raw/calib.zip \
  results/datasets/kitti00-vio/mav0 --add-right --right-images "$HOME/data/00/image_1"
```

新建目录时也可在单目准备命令末尾加 `--stereo --right-images "$HOME/data/00/image_1"`。使用 KITTI Odometry 00 的矫正灰度图。左右图需分别来自独立目录，并共用 4,541 个曝光时间戳。双目的右目位姿由矫正投影矩阵给出的水平基线和左目外参计算，基线约 0.53717 m。原始 OXTS 的轴向、时间偏移与单目保持一致。

### KITTI 00 可选 GNSS

在已准备好的单目或双目 VIO 目录下另建 `gnss0`。这一步只需执行一次，脚本拒绝覆盖已有目录。

```bash
python3 scripts/prepare_kitti_gnss.py results/datasets/kitti00-raw/oxts.zip \
  results/datasets/kitti00-vio/mav0/gnss0
```

只提取 OXTS 导航单元报告的经纬高与质量字段。默认按 5 Hz 时间格取第一条原始样本，保留无效标志。共 2,294 个时刻，其中 8 个无效。位置已经在导航单元原点，杆臂为零。时间换算为 `t_image = t_OXTS - 0.055 s`。**OXTS 位置来自 GNSS/INS 组合解，与 KITTI 参考轨迹同源，不能用这组数据评定独立接收机的定位精度。** 纯 VIO 模式不读取这份位置文件。

新建目录时同时生成 `receiver.csv`，供界面查看卫星数、接收机报告的位置精度、导航状态和位置模式。文件与 `data.csv` 按接收机时间戳一一对应。缺少该文件仍能正常融合和显示原始 GNSS 轨迹，界面改为显示用于融合的三个方向的标准差。

已有 `gnss0` 且缺少 `receiver.csv` 时可单独补充。脚本会先核对重新提取的位置记录与现有 `data.csv` 完全一致，只新增质量文件。若原来指定了 `--rate`，补充时使用相同频率。

```bash
python3 scripts/prepare_kitti_gnss.py --receiver-only \
  results/datasets/kitti00-raw/oxts.zip results/datasets/kitti00-vio/mav0/gnss0
```

本地底图可放入 `gnss0/map.geojson`。默认 GUI 也支持按当前可见区域在线加载。详见[底图及坐标说明](../docs/design/gnss-visual-inertial.md#地图与传感器显示)。

## TUM VI corridor4

从 **Euroc/DSO 512x512** 下载 `dataset-corridor4_512_16.tar`。仓库的适配器提供时间戳、曝光、标定、IMU、参考轨迹和真值覆盖区间。正式评估时按 `state_groundtruth_estimate0/coverage.csv` 使用分段真值。 [TUM VI 官方下载及数据许可](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset)

```bash
mkdir -p results/datasets/tumvi
tar -xf /path/to/dataset-corridor4_512_16.tar -C results/datasets/tumvi
corridor4="$PWD/results/datasets/tumvi/dataset-corridor4_512_16/mav0"
test -f "$corridor4/cam0/data/1520621175986840704.png" \
  && test -f "$corridor4/cam1/data/1520621175986840704.png" \
  && ln -sfnT "$corridor4/cam0/data" data/adapters/tumvi_corridor4/mav0/cam0/data \
  && ln -sfnT "$corridor4/cam1/data" data/adapters/tumvi_corridor4/mav0/cam1/data
```

## TARS worldcode（ISuit-V3 鱼眼）

worldcode 目录包含 `datacore_data/` 下的多路鱼眼 mp4 与逐帧索引，以及
`datacore_record/` 下的 IMU record。用适配脚本解码、按时间戳配对左右帧、解析 IMU，
并把官方标定和动捕真值转换成 Tiger VSLAM 的 `mav0`（IMU 机体系）：

```bash
python3 scripts/prepare_worldcode.py \
  --worldcode /path/worldcode_ISuit-V3-01350F61_2026-10-28-15-23-14_0_vlta_reorg_sample_1-0 \
  --out results/datasets/isuit_v3_01350f61_fpv_960 --pair fpv --scale 0.5 \
  --gt-tum /path/camera_center_gt/fpv/2026-10-28-15-23-14/mipi-fpv-left-camera.tum.txt
```

`--pair` 支持 `fpv`、`left-hand`、`right-hand`，`--monocular` 只解码左目。
手腕相机默认启用 `config/fisheye_masks/ISuit-V3` 有效区域 mask。完整说明、单目
鱼眼/双目鱼眼/VISLAM 命令与实测见
[worldcode 数据指南](../docs/getting-started/worldcode.md)，mask 见
[fisheye-mask.md](../docs/fisheye-mask.md)。

## 回环词典

`vocabulary/orb_vocab.fbow` 与 FBoW 上游的 `vocabularies/orb_mur.fbow` 的 SHA-256 一致。词典的训练来源和单独再分发条款仍待确认。 [FBoW 上游词典目录](https://github.com/rmsalinas/fbow/tree/master/vocabularies)

```bash
(cd data/vocabulary && sha256sum -c SHA256SUMS)
```

## 随仓库分发的素材

`adapters/` 中的 KITTI 00 和 TUM VI corridor4 元数据来自上述数据集。仓库的两段演示视频和动图分别录制自 EuRoC MH_01 与 TUM VI corridor4 的 Qt 运行界面。素材和派生元数据的发布授权需按其来源分别确认。`assets/tigercub-logo.png` 和 `data/` 下三张截图的来源与授权记录仍待补充。
