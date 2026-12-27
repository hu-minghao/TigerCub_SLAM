#ifndef TIGER_VSLAM_LOCAL_MAP_SNAPSHOT_H_
#define TIGER_VSLAM_LOCAL_MAP_SNAPSHOT_H_

#include <unordered_map>

#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/tracking_budget.h"

namespace keyframe {
struct SnapshotPoint {
  int id = -1;
  Vector3 position = Vector3::Zero();
  int canonical_id = -1;
  float depth_information = 1.f;
  // Evidence from retained measurements at this map revision. Only the
  // canonical slot carries these values. A single view has first == last.
  int first_keyframe = -1, last_keyframe = -1;
  cv::Point2f first_pixel = {}, last_pixel = {};
  // A retained off-axis measurement for a track that returns to its origin.
  int baseline_keyframe = -1;
  cv::Point2f baseline_pixel = {};
};
struct SnapshotRequirements {
  std::vector<int> host_frames, point_ids;
  // The owner may publish only poses and selected observation counts for
  // history when no consumer needs the historical measurements themselves.
  bool copy_history_observations = true;
  bool summarize_keyframes = false;
  int baseline_frame = -1, baseline_partner = -1;
  bool spatial_keyframes = false;
  // Disconnected, geometrically overlapping views need explicit permission.
  bool allow_spatial_revisits = false;
  // The tracker's aggregated cache is best effort. Direct host requests
  // from other callers keep their existing priority.
  bool cache_hosts = false;
};
struct SnapshotStatistics {
  size_t frames_scanned = 0, observations_scanned = 0;
  size_t frames_retained = 0, points_retained = 0;
  size_t observations_retained = 0, observations_dropped = 0;
  bool truncated = false;
  size_t quality_ranked_frames = 0;
  // Candidate probes do not copy observations into the returned snapshot.
  size_t candidate_frames = 0, candidate_observations = 0;
  size_t fixed_frames = 0, baseline_frames = 0, covisible_frames = 0;
  size_t spatial_frames = 0, temporal_frames = 0;
  size_t outside_recent = 0;
  double oldest_outside_s = 0.;
};
// Owns all selected values. Queries are safe on any thread after publication;
// returned pointers remain valid for this snapshot's lifetime.
class LocalMapSnapshot {
 public:
  static std::shared_ptr<const LocalMapSnapshot> Create(
      LocalMapToken token, std::vector<StereoFrame> frames,
      std::vector<SnapshotPoint> points, SnapshotStatistics statistics);
  const LocalMapToken& token() const { return token_; }
  const SnapshotStatistics& statistics() const { return statistics_; }
  const std::vector<StereoFrame>& frames() const { return frames_; }
  const std::vector<SnapshotPoint>& points() const { return points_; }
  const StereoFrame* FindFrame(int id) const;
  size_t FrameObservationCount(int id) const;
  const SnapshotPoint* FindPoint(int id) const;
  Vector3 Point(int id) const;
  int CanonicalPoint(int id) const;

 private:
  friend class LocalMappingBackend;
  LocalMapSnapshot(LocalMapToken token, std::vector<StereoFrame> frames,
                   std::vector<SnapshotPoint> points,
                   SnapshotStatistics statistics, bool validate_measurements,
                   std::vector<size_t> observation_counts = {});
  LocalMapToken token_;
  std::vector<StereoFrame> frames_;
  std::vector<SnapshotPoint> points_;
  std::vector<size_t> observation_counts_;
  std::vector<size_t> dense_point_indices_;
  std::unordered_map<int, size_t> frame_indices_, point_indices_;
  SnapshotStatistics statistics_;
};
// The caller must keep the borrowed owner view and pure canonicalizer stable
// throughout selection. Only dense owner slots named by bounded requests are
// read; no selected-value API assumes dense global IDs.
std::shared_ptr<const LocalMapSnapshot> BuildLocalMapSnapshot(
    LocalMapReadView map, const LocalMapToken& token,
    const SnapshotRequirements& requirements, const TrackingBudget& budget,
    const StereoFactorFactory& factory,
    const std::function<int(int)>& canonicalize = {});
}  // namespace keyframe
#endif
