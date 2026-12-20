#ifndef TIGER_VSLAM_VI_TRANSLATION_RECOVERY_H_
#define TIGER_VSLAM_VI_TRANSLATION_RECOVERY_H_

#include "tiger_vslam/euroc.h"

namespace keyframe {
// Sparse, distant landmarks can admit a large PnP translation with a small
// rotation error. Test a second hypothesis against the measured pixels before
// seeding stereo points. The normal VI acceptance gates still apply.
template <class Inlier>
bool RecoverViTranslation(StereoFrame& frame, const CameraPose& prediction,
                          double scale, Inlier inlier) {
  const auto count = frame.observations.size();
  if (frame.status == "relocalized" || count < 12 || count >= 60 ||
      scale * (frame.pose.Center() - prediction.Center()).norm() <= .1 ||
      Eigen::AngleAxisd(frame.pose.rotation * prediction.rotation.transpose())
              .angle() >= .05)
    return false;
  std::vector<Observation> consistent;
  consistent.reserve(count);
  for (const auto& obs : frame.observations)
    if (inlier(prediction, obs)) consistent.push_back(obs);
  if (consistent.size() < 12 || 3 * consistent.size() < 2 * count) return false;
  frame.pose = prediction;
  frame.observations = std::move(consistent);
  return true;
}
}  // namespace keyframe
#endif
