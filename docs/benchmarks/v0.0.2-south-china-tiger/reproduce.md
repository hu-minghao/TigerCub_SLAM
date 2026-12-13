# 评估记录

评估于北京时间 2026-12-12 按下述顺序串行运行。构建配置为 Release，关闭 GUI 并开启前端阶段记录。每种组合运行一次。硬件信息见 [hardware.txt](hardware.txt)。

- 构建基点 `8803543d97899a5f49fa0c9112d53aa789c00822`，同时包含本版本合入的工作区算法改动
- 被测二进制 SHA-256 `5cfb6586f272123838070a7672031530f88e0fa23a05577f359505ba2cf947a4`
- 原始日志、逐帧轨迹、进程计时、评价脚本和命令快照的本机路径

```text
/home/huminghao/orca/workspaces/learn_vslam/Tiger_VSLAM/results/full-mono-stereo.15NdJu
```

运行前设置 `MH01` 和 `TUM` 为各自的 `mav0` 目录。KITTI 00 使用仓库适配器。corridor4 的两侧相机目录使用同一批原始图像、时间戳与标定，评估副本省略了 `exposure.csv`。

```bash
BIN=./build/extras/tiger_vslam
KITTI=data/adapters/kitti00/mav0
FLAGS=(--no-gui --pose-every 0 --profile-frontend)
mkdir -p results/south-china-tiger

/usr/bin/time -v "$BIN" --euroc-dir "$MH01" --image-mode rectified --stereo-cycle "${FLAGS[@]}" --output results/south-china-tiger/mh01_stereo
/usr/bin/time -v "$BIN" --euroc-dir "$MH01" --image-mode rectified --monocular "${FLAGS[@]}" --output results/south-china-tiger/mh01_mono
/usr/bin/time -v "$BIN" --euroc-dir "$KITTI" --image-mode rectified --stereo-cycle "${FLAGS[@]}" --output results/south-china-tiger/kitti00_stereo
/usr/bin/time -v "$BIN" --euroc-dir "$KITTI" --image-mode rectified --monocular "${FLAGS[@]}" --output results/south-china-tiger/kitti00_mono
/usr/bin/time -v "$BIN" --euroc-dir "$TUM" --image-mode raw --anchor-tracking --stereo-cycle "${FLAGS[@]}" --output results/south-china-tiger/corridor4_stereo
/usr/bin/time -v "$BIN" --euroc-dir "$TUM" --image-mode raw --monocular "${FLAGS[@]}" --output results/south-china-tiger/corridor4_mono
```
