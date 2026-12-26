// Compare a controlled 8-bit readout rendering with its clean TUM VI source.
// No VIO poses, loop closures, online calibration or truth poses are needed.
#include <exception>
#include <iostream>
#include <stdexcept>

#include <opencv2/core.hpp>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/rolling_shutter.h"

namespace {
double Error(const cv::Mat& source, const cv::Mat& ref, int border) {
  if (source.size() != cv::Size(512, 512) || source.size() != ref.size() ||
      source.type() != CV_8UC1 || ref.type() != CV_8UC1)
    throw std::runtime_error("Expected 512x512 grayscale input");
  const cv::Rect area(border, border, ref.cols - 2 * border, ref.rows - 2 * border);
  return cv::norm(source(area), ref(area), cv::NORM_L1) / area.area();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: readout_residual CLEAN_MAV0 READOUT_MAV0\n";
    return 1;
  }
  try {
    cv::setNumThreads(1);
    using namespace keyframe;
    StereoSequence truth(argv[1], StereoImageMode::kRawModel);
    StereoSequence input(argv[2], StereoImageMode::kRawModel);
    const auto& times = input.timestamps();
    if (times != truth.timestamps() || times.size() != 2821)
      throw std::runtime_error("Expected matching Room1 timelines");
    const auto spec = ReadRollingShutterSpec(input, argv[2], StereoConfig{});
    RollingShutterModel model(spec, *input.physicalModel(), *input.model(),
                              LoadFrontendGyro(input, argv[2], spec));
    std::cout << "timestamp_ns,side,covered,mae_before,mae_after,inner_before,inner_after\n";
    std::cout.precision(12);
    for (size_t i = 0; i < times.size(); ++i) {
      const auto clean = truth.Read(i);
      auto source = input.Read(i);
      const bool covered = model.Covered(times[i]);
      for (int side : {0, 1}) {
        const auto& ref = side ? clean.right : clean.left;
        auto& image = side ? source.right : source.left;
        const double before = Error(image, ref, 0);
        const double inner = Error(image, ref, 20);
        if (covered)
          model.Correct(side, times[i], image, side ? source.right_mask : source.left_mask);
        std::cout << times[i] << ',' << side << ',' << covered << ','
                  << before << ',' << Error(image, ref, 0) << ','
                  << inner << ',' << Error(image, ref, 20) << '\n';
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
  return std::cout.good() ? 0 : 3;
}
