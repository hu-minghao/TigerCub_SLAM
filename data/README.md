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
