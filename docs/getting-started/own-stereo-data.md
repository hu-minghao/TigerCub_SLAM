# 运行自己的双目数据

准备同步的双目图像、与图像对应的双目标定，以及采集时间。以下命令从 TigerVSLAM 仓库根目录执行。

## 1. 准备图像和时间戳

两台相机应刚性固定，左、右各一台，尽量同步曝光。每一对图像应来自同一采集时刻。先完成左右配对，再给每对图像使用相同的文件名。两侧图像的宽高必须相同，并与标定文件一致。建议先使用 8 位灰度 PNG 或常见的 8 位彩色 PNG。读取彩色图像时程序会转为灰度，也支持 16 位单通道输入。

```text
my_stereo/
├── left/
│   ├── 000000.png
│   └── 000001.png
├── right/
│   ├── 000000.png
│   └── 000001.png
├── stereo.csv
└── stereo.yaml
```

优先保存实际采集时间。`stereo.csv` 每行是一对图像，第一列是非负整数纳秒，按时间严格递增。第二列仅写同时存在于左右目录的文件名，每个文件名只出现一次。

```csv
timestamp_ns,filename
1000000000,000000.png
1050000000,000001.png
```

只有固定帧率且每对图像等间隔时，可用 `--fps 20` 代替 `--timestamps`。把 20 换成实际的每秒帧数，左右目录应包含完全相同的图像文件名。程序按文件名字典序读取，因此序号要补齐前导零。两种时间参数选用一种。

## 2. 准备双目标定

`stereo.yaml` 使用 `version: 1`。`cam0` 对应左目，`cam1` 对应右目。各填其原始尺寸 `[width, height]`、内参 `[fx, fy, cx, cy]`（像素）及畸变参数。外参是 4×4 刚体变换，`T_body_from_cam0` 和 `T_body_from_cam1` 分别把左右相机坐标转换到同一个机体坐标系，平移用米，两相机中心之间的基线应大于零。

下方数值只演示格式。它假设以左相机光学坐标系为机体坐标系，右相机在左相机 X 轴正方向 0.12 米处，且两台相机方向一致。使用时换成实测的内参、畸变和外参。若标定工具给出的是左目到右目的变换 `T_cam1_from_cam0`，以左目为机体时填入其逆变换作为 `T_body_from_cam1`。

```yaml
version: 1
image_mode: auto
cam0:
  model: radtan
  resolution: [640, 480]
  intrinsics: [460.0, 460.0, 319.5, 239.5]
  distortion: [0.0, 0.0, 0.0, 0.0]
cam1:
  model: radtan
  resolution: [640, 480]
  intrinsics: [460.0, 460.0, 319.5, 239.5]
  distortion: [0.0, 0.0, 0.0, 0.0]
T_body_from_cam0:
  - [1, 0, 0, 0]
  - [0, 1, 0, 0]
  - [0, 0, 1, 0]
  - [0, 0, 0, 1]
T_body_from_cam1:
  - [1, 0, 0, 0.12]
  - [0, 1, 0, 0]
  - [0, 0, 1, 0]
  - [0, 0, 0, 1]
```

| 图像 | 模型和运行设置 |
| --- | --- |
| 原始针孔双目 | 填 `model: radtan` 和 `[k1, k2, p1, p2]`。`image_mode: auto` 会选择 `rectified`，由程序根据标定完成立体矫正。[针孔标定示例](../../config/mh01_stereo.yaml) |
| 已经立体矫正的双目 | 使用矫正后的虚拟针孔相机内外参，填 `model: pinhole`、`distortion: []`，尺寸取实际导出的图像大小。 |
| 原始鱼眼双目 | 填 `model: equidistant` 或 `kb4`，以及四个鱼眼畸变参数 `[k1, k2, k3, k4]`。`image_mode: auto` 会选择 `raw`，直接处理原始鱼眼图像。[鱼眼标定示例](../../config/corridor4_stereo.yaml) |

图像经过裁剪、缩放或立体矫正时，要使用同一处理后分辨率对应的标定。图像文件夹模式可以直接使用 YAML 中的 `image_mode`；如果同时传 `--image-mode`，其值必须与 YAML 解析出的模式一致。

## 3. 运行并查看结果

先用桌面版处理前 120 对图像，检查左侧的追踪和双目匹配、中间的三维轨迹。输出目录中的 `trajectory.tum` 和 `trajectory.csv` 是轨迹，`run.log` 是运行日志。移除 `--max-frames 120` 可处理全序列。

```bash
DATA=/path/to/my_stereo
./build/extras/tiger_vslam \
  --calibration "$DATA/stereo.yaml" \
  --left-dir "$DATA/left" --right-dir "$DATA/right" \
  --timestamps "$DATA/stereo.csv" \
  --stereo-cycle --max-frames 120 --output results/my_stereo_gui \
  --gui --autoplay
```

无界面版可直接输出整段轨迹。下面的命令沿用真实采集时间，每隔 20 帧在终端记录一次位姿。

```bash
DATA=/path/to/my_stereo
./build-headless/extras/tiger_vslam \
  --calibration "$DATA/stereo.yaml" \
  --left-dir "$DATA/left" --right-dir "$DATA/right" \
  --timestamps "$DATA/stereo.csv" \
  --stereo-cycle --output results/my_stereo --no-gui --pose-every 20
```

常规双目建图需要 FBoW 回环词典。按以上方式从仓库根目录运行时会读取默认词典。从其他工作目录启动时，用 `--loop-vocabulary /absolute/path/orb_vocab.fbow` 指定词典路径。图像文件夹模式所需输入是双目图像、相机标定和时间基准。

## 4. 接入双目视觉惯性估计

使用真实配对时间戳和带 `use_imu: true` 的后端配置。把 `--imu-root` 指向包含 `imu0/` 的目录。双目文件夹模式下，`--fps` 生成的相对时间不适用于 VI。使用 `--euroc-dir` 时程序直接读取该目录中的 `imu0/`。

- `imu0/data.csv` 每行依次填写纳秒时间戳、三轴角速度（rad/s）、三轴加速度计读数（m/s²）。时间严格递增，表头以 `#` 开始。时间对应关系为 `t_imu = t_camera + time_offset`，配置文件中时差以秒计。
- `imu0/sensor.yaml` 使用[标定文件格式](../../data/adapters/tumvi_corridor4/mav0/imu0/sensor.yaml)，填写陀螺仪、加速度计白噪声密度及偏置随机游走。机体坐标系与 IMU 重合，`T_BS` 为单位阵。双目标定中的两个 `T_body_from_camN` 要将相机光学坐标变换到该 IMU 坐标系。
- 若两组三轴的原始读数尚未对齐，可在同一文件顶层给出 `R_IMUtoGYRO` 和 `R_IMUtoACC`。矩阵方向为公共 IMU 系到各敏感元件系，缺省为单位阵。相机平移外参参考加速度计测量位置。已由驱动转好的数据应保持单位阵。详见[坐标约定、离线估计和验证](../research/vio-handbook-integration.md#4-加速度计与陀螺仪的轴系)。
- 原始鱼眼选择 `image_mode: auto` 和 `model: kb4` 或 `equidistant`。参见[双目鱼眼标定示例](../../config/corridor4_stereo.yaml)。脚本中的后端配置允许在线调整时差和外参旋转，固定外参平移。请核对其中的噪声倍率。

```bash
DATA=/path/to/my_stereo
./build/extras/tiger_vslam \
  --calibration "$DATA/stereo.yaml" --left-dir "$DATA/left" --right-dir "$DATA/right" \
  --timestamps "$DATA/stereo.csv" --imu-root "$DATA" \
  --config config/vislam-online-calibration.yaml --stereo-cycle \
  --ba-window 8 --ba-iterations 4 --record-online-odometry \
  --output results/my_stereo_vi --gui --autoplay
```

检查 `vislam.csv` 中的 `initialized`、`fused` 以及 `imu_odometry.csv` 中的包间隔和 `inertial_only`。相机与 IMU 时间范围完全不相交时会报错。局部缺包仍按[在线 VI 的恢复逻辑](../design/online-vislam.md)处理。
