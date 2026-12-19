#ifndef TIGER_VSLAM_DEPTH_LOSS_H_
#define TIGER_VSLAM_DEPTH_LOSS_H_

#include <ceres/loss_function.h>

namespace keyframe {
// Ceres owns the returned loss. Scale the whole robust objective so that
// neither the Huber transition nor the sensor's chi-square gate is relaxed.
inline ceres::LossFunction* DepthWeightedHuber(double delta, float information) {
  auto* loss = new ceres::HuberLoss(delta);
  if (information == 1.f) return loss;
  return new ceres::ScaledLoss(loss, information, ceres::TAKE_OWNERSHIP);
}
}  // namespace keyframe
#endif
