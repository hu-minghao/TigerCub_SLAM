#pragma once

#include <map>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/rolling_shutter.h"

namespace keyframe {
struct AuxiliaryInput {
  CameraCalibration camera;
  Eigen::Matrix4d body_from_camera;
  std::map<int64_t, std::filesystem::path> images;
  cv::Mat mask;
  RollingShutterSpec timing;
};
AuxiliaryInput ReadAuxiliaryInput(const std::filesystem::path& root, int id,
                                  const StereoConfig& config);
}  // namespace keyframe
