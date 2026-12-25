#ifndef TIGER_VSLAM_VI_STEREO_TRACKS_H_
#define TIGER_VSLAM_VI_STEREO_TRACKS_H_

#include <unordered_set>
#include "tiger_vslam/euroc.h"

namespace keyframe {
// Candidate tracks have no depth. Their exposure vote and round-trip
// threshold are independent of the IMU-seeded map observations.
TemporalFlowResult RawCandidateFlow(const cv::Mat& previous, const cv::Mat& current,
                                    const std::vector<MonoCandidate>& candidates,
                                    TemporalPyramids& pair,
                                    FeatureParallelExecutor* parallel);

enum class ViStereoSearch { kFull, kLocal, kReuse };
inline ViStereoSearch ViAnchorSearch(const Observation& before,
                                     const Observation& after) {
  if (before.point < 0 || before.point != after.point ||
      !(before.right >= 0 && before.right_y >= 0) ||
      before.right != after.right || before.right_y != after.right_y)
    return ViStereoSearch::kFull;
  if (before.pixel == after.pixel) return ViStereoSearch::kReuse;
  const auto shift = after.pixel - before.pixel;
  return shift.dot(shift) <= 1.f ? ViStereoSearch::kLocal : ViStereoSearch::kFull;
}

// A right-camera cycle failure invalidates disparity. Keep a surviving
// bidirectional left LK measurement only with independent VI support.
// The projected pixel is a gate, never a new image measurement.
template <class Project>
void RetainViLeftRays(const std::vector<Observation>& before,
                      std::vector<Observation>& tracked, Project project) {
  std::unordered_set<int> retained;
  for (const auto& o : tracked) retained.insert(o.point);
  for (auto o : before) {
    if (o.point < 0 || !retained.insert(o.point).second) continue;
    const auto prediction = project(o.point);
    if (!prediction || !(cv::norm(o.pixel - *prediction) <= 1.5)) continue;
    o.right = o.right_y = -1.f;
    o.binding.reset();
    tracked.push_back(o);
  }
}
}  // namespace keyframe
#endif
