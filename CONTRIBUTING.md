# 参与 TigerVSLAM

欢迎提交 Issue 讨论算法、数据适配或工程实现。报告问题时，请附上以下信息，便于复现。

- TigerVSLAM 的版本或 Git 提交号，操作系统、编译器和 CMake 构建选项。
- 完整运行命令、输入类型和相机模型。使用公开数据时注明数据集和序列，使用自有数据时可以提供可分享的最小样本。
- 预期结果、实际行为和相关的 `run.log` 或 `run.json`。提交前请移除日志中的本地私密路径和数据。

提交 Pull Request 时，说明改动和验证结果。按快速开始安装依赖，再准备 Python 3、NumPy、SciPy、Matplotlib、OpenCV Python 和 PyYAML 后，可运行无界面测试。[快速开始](README.md#快速开始)

```bash
cmake -S . -B build-test -DCMAKE_PREFIX_PATH="$PWD/_deps/fbow" \
  -DBUILD_TESTING=ON -DVSLAM_ENABLE_QT_GUI=OFF \
  -DVSLAM_ENABLE_LEGACY=OFF -DVSLAM_ENABLE_ROS=OFF
cmake --build build-test -j2
(cd build-test && ctest --output-on-failure)
```

修改公共 C++ 接口或安装规则时，也请验证独立的 CMake 示例。[最小 C++ 接入示例](examples/minimal_stereo/README.md)
