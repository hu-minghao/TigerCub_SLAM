#ifndef TIGER_VSLAM_TRACK_RAY_OUTLIER_H_
#define TIGER_VSLAM_TRACK_RAY_OUTLIER_H_

#include <Eigen/Core>
#include <cstdint>
#include <deque>
#include <unordered_map>

#include "tiger_vslam/euroc.h"

namespace keyframe {
class LocalMapSnapshot;
class StereoModelContext;
class GyroRotation;

struct TrackRayOutlierOptions {
  // Time window over which accepted neighbours predict the current ray.
  double window_s = 0.25;
  // An observation is an outlier when the smallest angular residual over
  // neighbour-pair predictions exceeds this threshold.
  double threshold_deg = 1.0;
  // Accepted samples retained per (track, camera side).
  int history = 8;
  // Most recent accepted samples used as prediction neighbours.
  int max_neighbours = 4;
  // If a frame would reject more than this fraction of the assessable
  // observations, the pose estimate is suspected and the frame is left
  // unfiltered (keeps a bad pose from wiping the frame).
  double max_rejection_fraction = 0.5;
  int bypass_min_assessable = 4;
  // A frame-level guard: the filter is meant for isolated outliers; a frame
  // with a non-trivial fraction of its observations flagged (either side)
  // signals a pose/rotation error, not outliers, and is left unfiltered.
  double max_frame_rejection_fraction = 0.10;
  int min_frame_rejections = 4;
};

struct TrackRayOutlierStatistics {
  uint64_t observations_checked = 0;
  uint64_t observations_rejected = 0;
  uint64_t unassessable = 0;
  uint64_t right_rays_checked = 0;
  uint64_t right_rays_cleared = 0;
  uint64_t frames_bypassed = 0;
  uint64_t camera_fixed = 0;
};

// Temporal world-ray smoothness gate, migrated from sensehub-forge's
// pose.initialise.track_outliers. A static landmark's world-frame ray changes
// smoothly in time (camera rotation cancels; only translation parallax moves
// it), so a kink in a track's ray sequence flags a bad observation: a moving
// object, a KLT slip, or a mismatched stereo correspondence.
//
// Each observation is predicted from pairs of accepted observations of the
// same (track, camera side) within `window_s` using linear interpolation or
// extrapolation of the unit-ray chord, then renormalised. The residual is the
// minimum angle to any prediction, so one bad neighbour cannot condemn a good
// observation. Unlike the batch SFM initialiser, where tracks always have
// plenty of observations, an online tracker creates new tracks every frame:
// observations with fewer than two usable neighbours are kept and only
// recorded (reported as `unassessable`), never treated as outliers.
class TrackRayOutlierFilter {
 public:
  explicit TrackRayOutlierFilter(const TrackRayOutlierOptions& options = {});

  // `frame` must be stamped (bindings carry stable TrackIds). `snapshot`
  // supplies corrected poses for historical frames; `context` is the working
  // camera model context (left/right models and stereo rig rotation).
  // When `gyro` covers the frame timestamps, camera-to-world rotations come
  // from the IMU-integrated orientation instead of the visual poses, so the
  // check is independent of local BA corrections.
  TrackRayOutlierStatistics Filter(StereoFrame& frame,
                                   const LocalMapSnapshot& snapshot,
                                   const StereoModelContext& context,
                                   const GyroRotation* gyro = nullptr);

  // Screen temporal matches against accepted history before PnP. Never
  // publish speculative observations into the history used by Filter().
  TrackRayOutlierStatistics Prefilter(StereoFrame& frame,
                                      const LocalMapSnapshot& snapshot,
                                      const StereoModelContext& context,
                                      const GyroRotation& gyro) const;

  void Reset();

 private:
  struct Sample {
    int frame_id = -1;
    int64_t timestamp_ns = 0;
    // Unit direction in the working left camera frame.
    Eigen::Vector3d bearing = Eigen::Vector3d::Zero();
  };
  enum class Verdict { kAccepted, kRejected, kUnassessable };

  Verdict Evaluate(uint64_t key, const Sample& current,
                   const LocalMapSnapshot& snapshot, int64_t window_ns,
                   const Eigen::Vector3d& current_ray, bool use_gyro,
                   const GyroRotation* gyro);

  TrackRayOutlierOptions options_;
  std::unordered_map<uint64_t, std::deque<Sample>> history_;
  uint64_t session_ = 0;
  int64_t last_timestamp_ns_ = -1;
  bool seeded_ = false;
};
}  // namespace keyframe
#endif  // TIGER_VSLAM_TRACK_RAY_OUTLIER_H_
