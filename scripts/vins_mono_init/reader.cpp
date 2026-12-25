#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <opencv2/core.hpp>
#include <stdexcept>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/rolling_shutter.h"
#include "tiger_vslam/stereo_model_context.h"
#include "wire.h"
using namespace keyframe;
static void send_bytes(const void* p, size_t n) {
  if (fwrite(p, 1, n, stdout) != n) std::_Exit(0);
}
static void send_image(const cv::Mat& a) {
  if (a.type() != CV_8UC1) throw std::runtime_error("not grayscale");
  if (a.isContinuous())
    send_bytes(a.data, a.total());
  else
    for (int r = 0; r < a.rows; ++r) send_bytes(a.ptr(r), a.cols);
}
int main(int argc, char** argv) try {
  if (argc != 6) return 2;
  std::signal(SIGPIPE, SIG_IGN);
  std::cout.rdbuf(std::cerr.rdbuf());
  cv::setNumThreads(1);
  const std::string path = argv[1];
  const auto input = StereoSequence(path, StereoImageMode::kRawModel, true)
                         .WithImageRateLimit(std::stod(argv[3]));
  StereoConfig cfg;
  cfg.monocular = true;
  cfg.image_mode = StereoImageMode::kRawModel;
  cfg.rolling_shutter = true;
  cfg.camera_imu_offset_s = std::stod(argv[2]);
  cfg.rolling_shutter_time_offset_s = cfg.camera_imu_offset_s;
  auto spec = ReadRollingShutterSpec(input, path, cfg);
  const bool correct = std::stoi(argv[4]);
  auto seq =
      correct ? input.WithRollingShutter(std::make_shared<RollingShutterModel>(
                    spec, *input.physicalModel(), *input.model(),
                    LoadFrontendGyro(input, path, spec)))
              : input;
  const auto c = seq.model()->rig().left().calibration();
  if (c.projection != CameraProjection::kKannalaBrandt4 ||
      c.intrinsics.size() != 4 || c.distortion.size() != 4)
    throw std::runtime_error("expected KB4");
  Rig r{};
  r.width = c.width;
  r.height = c.height;
  r.frames = int(seq.timestamps().size());
  r.corrected = correct;
  const auto noise = ImuData(path).noise();
  r.gyro = noise.gyro;
  r.accel = noise.acceleration;
  r.gyro_walk = noise.gyro_walk;
  r.accel_walk = noise.acceleration_walk;
  std::copy_n(c.intrinsics.begin(), 4, r.K);
  std::copy_n(c.distortion.begin(), 4, r.D);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 4; ++j) r.Tbc[4 * i + j] = seq.body_from_camera()(i, j);
  r.td = cfg.camera_imu_offset_s;
  r.readout = spec.left_row_delay_s * r.height;
  {
    std::ofstream out(argv[5]);
    for (auto t : seq.timestamps()) out << t << '\n';
    if (!out) return 3;
  }
  send_bytes(&r, sizeof r);
  for (int i = 0; i < r.frames; ++i) {
    Frame f{seq.timestamps()[i],
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count()};
    const auto a = seq.Read(i);
    send_bytes(&f, sizeof f);
    send_image(a.left);
    if (a.left_mask.empty())
      send_image(cv::Mat(a.left.size(), CV_8U, cv::Scalar(255)));
    else
      send_image(a.left_mask);
    if (fflush(stdout)) return 0;
  }
} catch (const std::exception& e) {
  std::cerr << "VINS input error: " << e.what() << '\n';
  return 1;
}
