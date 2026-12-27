#ifndef TIGER_VSLAM_METRIC_LOOP_H_
#define TIGER_VSLAM_METRIC_LOOP_H_

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/loop_event.h"
#include "tiger_vslam/stereo_pose_graph.h"
#include "tiger_vslam/vi_map.h"

namespace keyframe {
namespace inertial {
class ViewProjection;
}

// Alternative depths for one pixel in the same physical camera. The
// selected depth seeds PnP once, never as a second observation.
struct MetricLoopPoints {
  Vector3 local;
  std::optional<Vector3> metric;
  Vector3 Select(const inertial::ViewProjection& camera, const Observation& o) const;
};

struct MetricLoopFit {
  CameraPose target_from_host;
  int inliers = 0;
  double median_px = 0;
  double translation_sigma_m = 0;
  double rotation_sigma_rad = 0;
};

// A revision of the uncorrected odometry trajectory at a history knot.
// Always left-compose against the immutable first estimate, once.
struct MetricRefit {
  int64_t timestamp;
  CameraPose refined_from_published;
};
std::optional<CameraPose> RefitMetricNode(const std::vector<MetricRefit>& refits,
                                         int64_t timestamp, const CameraPose& published);

// Standard deviations (metres, radians) for a chronological VI graph edge.
std::pair<double, double> MetricOdometryNoise(double dt, const CameraPose& motion);

// The same scale-fixed camera measurement feeds either metric pose graph.
// XYZ in the host camera and the associated pixels in the target camera.
std::optional<MetricLoopFit> FitMetricLoop(
    const inertial::ViewProjection& camera, const CameraPose& initial,
    const std::vector<Landmark>& points, const std::vector<Observation>& matches);

// A vehicle supplies travel in the uncorrected odometry frame since the
// preceding publication. A zero distance holds a pending correction.
void AdvanceMetricCorrection(const CameraPose& target, const Vector3& center,
                             double dt, CameraPose& applied,
                             std::optional<double> travel_m = {});

struct MetricLoopStats {
  size_t submitted = 0, processed = 0, dropped = 0;
  size_t verified = 0, accepted = 0, published = 0;
  uint64_t epoch = 0;
};

// A gravity-frame pose graph separated from local map ownership. Neither
// optimizing nor retrieving a loop takes a lock on the active VI window.
class MetricLoopSession {
 public:
  using PointLookup = std::function<MetricLoopPoints(int)>;
  MetricLoopSession(const StereoSequence& reader, const StereoConfig& config,
                    const std::filesystem::path& output);
  ~MetricLoopSession();
  // Only a restart anchored to an already published reference can keep
  // its current transform. Vehicle mode can retain the place graph across
  // a window rebuild in the same map. Pending work is always invalidated.
  void Reset(bool retain_origin = false, bool same_map = false);
  void Stop();
  // Populated by Stop after the asynchronous worker has drained. Edges
  // use exposure IDs and map target IMU coordinates into the host IMU.
  const std::vector<StereoPoseGraphEdge>& VerifiedLoops() const;
  void Observe(const StereoFrame& frame, const CameraPose& world_from_body,
               const CameraPose& body_from_camera, const PointLookup& point_in_camera,
               const std::vector<MetricRefit>* refits = nullptr, bool bootstrap = false);
  const CameraPose& Correction() const;
  ViMapUpdate MapUpdate() const;
  const CameraPose& Alternative() const;
  const MetricLoopStats& Statistics() const;
  std::optional<LoopEvent> TakeEvent();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace keyframe
#endif
