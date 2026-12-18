#include "tiger_vslam/stereo_keyframe.h"
#include "tiger_vslam/landmark_range.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
StereoKeyframeInserter::StereoKeyframeInserter(
    Camera camera, std::shared_ptr<const StereoModelContext> raw_context)
    : camera_(camera),
      raw_context_(std::move(raw_context)),
      near_depth_(35 * (raw_context_ ? raw_context_->rig().baseline()
                                     : camera.baseline)) {
  if (raw_context_) return;
  if (!std::isfinite(camera_.fx) || camera_.fx <= 0 ||
      !std::isfinite(camera_.baseline) || camera_.baseline <= 0 ||
      !std::isfinite(near_depth_))
    throw std::invalid_argument("Invalid stereo camera for keyframe insertion");
}

bool StereoKeyframeInserter::ShouldInsert(size_t tracked_near,
                                          size_t added_near) {
  return tracked_near < 100 && added_near > 70;
}

size_t StereoKeyframeInserter::CountNear(
    const std::vector<Observation>& observations, size_t begin) const {
  if (begin > observations.size())
    throw std::out_of_range("Near-count suffix begins past observations");
  size_t count = 0;
  for (size_t index = begin; index < observations.size(); ++index) {
    const Observation& observation = observations[index];
    if (raw_context_) {
      Vector3 point;
      if (observation.right >= 0 && observation.right_y >= 0 &&
          raw_context_->rig().Triangulate(
              {observation.pixel.x, observation.pixel.y},
              {observation.right, observation.right_y}, kMinLandmarkRange,
              kMaxLandmarkRange, point) &&
          point.norm() < near_depth_ - 1e-6)
        ++count;
      continue;
    }
    if (observation.right < 0 || !std::isfinite(observation.right) ||
        !std::isfinite(observation.pixel.x))
      continue;
    const double disparity = observation.pixel.x - observation.right;
    if (!std::isfinite(disparity) || disparity <= 0) continue;
    const double depth = camera_.fx * camera_.baseline / disparity;
    if (std::isfinite(depth) && depth > 0 && depth < near_depth_) ++count;
  }
  return count;
}

}  // namespace keyframe
