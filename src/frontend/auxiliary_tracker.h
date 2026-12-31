#pragma once

#include "tiger_vslam/euroc.h"

namespace keyframe {
class GyroRotation;
class AuxiliaryTracker {
 public:
  AuxiliaryTracker(const StereoSequence& reference, const StereoConfig& config,
                   const std::filesystem::path& dataset,
                   const std::filesystem::path& output,
                   const std::shared_ptr<const GyroRotation>& gyro);
  ~AuxiliaryTracker();
  // Called exactly once, in timestamp order, after primary tracking.
  void Observe(const StereoImages& images, StereoFrame& frame);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace keyframe
