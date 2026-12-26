#ifndef TIGER_VSLAM_FRAME_TRACKER_H_
#define TIGER_VSLAM_FRAME_TRACKER_H_

#include <chrono>
#include <deque>
#include <unordered_map>

#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_anchor.h"
#include "tiger_vslam/stereo_local_map.h"
#include "tiger_vslam/stereo_temporal_cycle.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/tracking_result.h"
#include "tiger_vslam/track_ray_outlier.h"

namespace keyframe {
struct TrackingFrameInput {
  int id;
  int64_t timestamp;
  const StereoImages& images;
  const StereoImages& previous;
  StereoLkPyramids* stereo_flow = nullptr;
  // Monocular frame-to-frame tracking reference (previous tracked frame).
};
class OnlineVislam;
struct ViFlow;
struct FrameTrackingCallbacks {
  std::function<void(StereoFrame&)> prepare, canonicalize_recovery;
  bool capture_candidates = false;
  std::optional<std::chrono::steady_clock::time_point> deadline;
  OnlineVislam* vislam = nullptr;
  ViFlow* flow = nullptr;
  // Optional for a compact snapshot. Only keyframe projection needs the
  // historical pixels, and the returned map must have the same version.
  std::function<std::shared_ptr<const LocalMapSnapshot>()> projection_snapshot;
};
enum class FrameTrackingFailure {
  kNone,
  kTrackingAndRecovery,
  kRecoveryStereo
};
struct FrameTrackingOutput {
  TrackingResult tracking;
  FrameDiagnostics diagnostics;
  TemporalCycleStatistics cycle_statistics;
  int local_map_observations = 0;
  FrameTrackingFailure failure = FrameTrackingFailure::kNone;
  std::string error;
};
class FrameTracker {
 public:
  FrameTracker(Camera camera, const StereoConfig& config,
               FeatureParallelExecutor* parallel,
               std::shared_ptr<const StereoModelContext> raw_context,
               std::shared_ptr<const StereoFactorFactory> factory,
               std::shared_ptr<const GyroRotation> gyro = {});
  FrameTrackingOutput Process(const TrackingFrameInput& input,
                              std::shared_ptr<const LocalMapSnapshot> snapshot,
                              const FrameTrackingCallbacks& callbacks,
                              FrontendTelemetry& telemetry);
  SnapshotRequirements Requirements(const TrackingBudget& budget) const;
  void RememberTrackingCaches(const StereoImages& images,
                              const StereoFrame& frame,
                              FrontendTelemetry& telemetry);
  void RememberRelocalizer(const StereoImages& images, const StereoFrame& frame,
                           FrontendTelemetry& telemetry);
  void RememberMapPatches(const cv::Mat& image, const StereoFrame& frame);
  void RecoverMapObservations(StereoFrame& frame, const LocalMapSnapshot& snapshot,
                              const cv::Mat& image, int history_added = 0,
                              double meters_per_unit = 1.,
                              const cv::Mat& mask = {},
                              bool independent_motion = false,
                              TrackingWorkStatistics* work = nullptr) const;
  int RefineReplayMap(const StereoImages& images, StereoFrame& frame,
                      const std::vector<StereoFrame>& history,
                      const std::vector<Landmark>& points);
  StereoFrontend& frontend() { return frontend_; }
  StereoOptimizer& optimizer() { return optimizer_; }
  Relocalizer& relocalizer() { return relocalizer_; }

 private:
  StereoConfig config_;
  std::shared_ptr<const StereoFactorFactory> factory_;
  FeatureParallelExecutor* parallel_;
  StereoFrontend frontend_;
  TemporalPyramids left_pyramids_, right_pyramids_;
  StereoOptimizer optimizer_;
  AnchorPatchTracker anchors_;
  RecentMapTracker local_map_;
  Relocalizer relocalizer_;
  TemporalOrbAppearance temporal_appearance_;
  TrackRayOutlierFilter track_ray_filter_;
  // The images, recovery seeds and ray checks share a calibrated exposure
  // time. Online camera/IMU calibration belongs to the VI estimator.
  std::shared_ptr<const GyroRotation> gyro_;
  // An unobserved frame is never a new optical-flow source.
  struct VisualReference {
    StereoImages images;
    std::vector<Observation> observations;
  };
  std::optional<VisualReference> bridge_reference_;
  struct TemporalView {
    int id;
    int64_t timestamp;
    cv::Mat image, mask, normalized;
    const cv::Mat& Image(bool normalize);
  };
  std::deque<TemporalView> temporal_views_;
  bool RetryTranslation(
      StereoFrame& frame, bool tracked, const CameraPose& prediction,
      double scale, std::vector<Observation> flow, const LocalMapSnapshot& snapshot,
      StereoLkPyramids& images,
      const std::function<void(StereoFrame&)>& stamp);
  std::vector<CrossKeyframeMatch> RecoverTemporal(
      StereoFrame& frame, const StereoImages& images, const CameraPose& seed,
      double search_scale, double meters_per_unit, bool tracked, bool independent,
      const LocalMapSnapshot& snapshot,
      const std::function<void(StereoFrame&)>& stamp, TrackingWorkStatistics& work);
  struct MapPatch {
    cv::Point2f pixel;
    cv::Mat patch;
    int last_seen = -1;
  };
  std::unordered_map<int, MapPatch> map_patches_;
};
}  // namespace keyframe
#endif
