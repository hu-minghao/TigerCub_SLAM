#ifndef TIGER_VSLAM_VISLAM_HISTORY_TRACKING_H_
#define TIGER_VSLAM_VISLAM_HISTORY_TRACKING_H_

#include <unordered_map>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {
class ViewProjection;

struct HistoryTracking {
  const char* mode = "bootstrap";
  size_t inliers = 0, pair_inliers = 0;
};

// Conditional support only. Two-view depths never seed the loop graph,
// scale feedback, BA anchors or archive on this basis alone.
using TrackingPairs = std::unordered_map<int, Vector3>;
TrackingPairs RecentPairs(const ViewProjection& camera,
                          const std::vector<StereoFrame>& views,
                          const std::vector<Landmark>& points,
                          const std::vector<int>& ids,
                          const std::vector<size_t>& support);

// Pose error in the incremental camera-from-world coordinates used by
// conditional tracking. Velocity is expressed in the gravity frame.
struct HistoryPrior {
  Eigen::Matrix<double, 6, 6> information;
  Eigen::Matrix<double, 3, 6> velocity_gain;
};
HistoryPrior HistoryMotionPrior(const Preintegration& delta,
                                const Matrix3& world_from_body,
                                const CameraPose& body_from_camera);
State TrackMetric(const ViewProjection& camera, const State& prediction,
                  const Preintegration& delta, const CameraPose& body_from_camera,
                  const std::unordered_map<int, Vector3>& points,
                  const StereoFrame& frame, const State& fallback,
                  HistoryTracking* tracking = nullptr,
                  const TrackingPairs* pairs = nullptr,
                  double max_inertial_s = 1.5);
}  // namespace keyframe::inertial
#endif
