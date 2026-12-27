#ifndef TIGER_VSLAM_VISLAM_TRACKING_H_
#define TIGER_VSLAM_VISLAM_TRACKING_H_

#include <string_view>

#include "tiger_vslam/vislam_window.h"

namespace keyframe {
class LocalMapSnapshot;
namespace inertial {
// The visual bridge and the VI history can have different origins. Keep
// their relationship at the last publication, even when IMU replay stops.
class VisualFallback {
 public:
  CameraPose Publish(int64_t timestamp, const CameraPose& camera_from_visual,
                     const std::optional<CameraPose>& camera_from_metric,
                     double increment_scale = 1.);
  std::optional<CameraPose> Origin(int64_t timestamp,
                                   const CameraPose& camera_from_map) const;
  CameraPose Recenter(int64_t timestamp, const CameraPose& camera_from_map,
                      const CameraPose& body_from_camera,
                      const CameraPose& retained) const;

 private:
  int64_t published_ns_ = 0;
  CameraPose published_;
  std::optional<CameraPose> visual_from_metric_;
};

constexpr int64_t kMaxRejectedNs = 200000000;
// Include sub-microsecond rounding of the two sensor timestamps.
constexpr int64_t kRestartVelocityNs = 250001000;
// Keep a single pixel per current landmark after a map merge. The limit
// includes the temporal observations already present in the frame.
size_t AppendHistoryTracks(StereoFrame& frame, const LocalMapSnapshot& map,
                           const std::vector<Observation>& matches, size_t limit,
                           const cv::Mat& allowed_mask = {});
bool CoversMetricRestart(int64_t accepted, int64_t local, int64_t now,
                         bool restarting, std::string_view gate);
bool WeakVisualRejection(size_t observations, std::string_view gate,
                         std::string_view failure);
// A disposable short-window trial. Leave the committed QR factor untouched
// unless the original measurements pass all gates after relinearization.
VislamWindow RetryFromAccepted(const VislamWindow& committed,
                               const BiasMatrix& covariance);
bool CanCoastAfterRejection(int rejected, int64_t since_anchor_ns,
                            const State& anchor, const Preintegration& delta,
                            int64_t max_age_ns = kMaxRejectedNs);

// This temporary prior is used only to initialize the image pose. The VI
// graph always receives the original pixels and exactly one motion edge.
std::optional<LinearFactor<6>> TrackingPrior(const State& last,
                                           const Preintegration& edge,
                                           const Vector3& gravity);
// Squared Mahalanobis norm in the IMU prediction's tangent coordinates.
double TrackingInnovation(const LinearFactor<6>& prior, const State& state);
struct TrackingFit {
  size_t anchors = 0;
  bool used = false;
};
TrackingFit RefineTrackingPose(
    const LinearFactor<6>& prior, const WindowGeometry& geometry,
    const CameraPose& local_from_map, const LocalMapSnapshot& map,
    const std::unordered_set<int>& anchors, StereoFrame& frame);
}  // namespace inertial
}  // namespace keyframe
#endif
