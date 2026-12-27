#ifndef TIGER_VSLAM_TRACKING_RESULT_H_
#define TIGER_VSLAM_TRACKING_RESULT_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tiger_vslam/local_mapping_types.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
enum class TrackingState { kInitializing, kTracking, kDegraded, kLost };
struct TrackingQuality {
  // The cohort is captured before the latest main pose solve. Local-map
  // additions contribute to final evidence, never to retained cohort support.
  int input_observations = 0, retained_input_observations = 0;
  int final_observations = 0, stereo_observations = 0, occupied_cells = 0;
  double image_coverage = 0;
  std::optional<double> inlier_ratio, normalized_rmse, mahalanobis_p95;
};
struct TrackingWorkStatistics {
  size_t projection_attempts = 0, added_observations = 0, skipped_hosts = 0;
  size_t observations_dropped = 0, quality_ranked_frames = 0;
  size_t snapshot_frames = 0, snapshot_points = 0, snapshot_observations = 0;
  size_t orb_appearance_compared = 0, orb_appearance_rejected = 0;
  size_t orb_corners_redetected = 0;
  size_t orb_anchor_changes = 0, orb_geometry_retained = 0;
  size_t track_ray_checked = 0, track_ray_rejected = 0;
  size_t track_ray_right_cleared = 0, track_ray_bypassed = 0;
  size_t track_prefilter_checked = 0, track_prefilter_rejected = 0;
  size_t track_prefilter_fixed = 0, track_prefilter_bypassed = 0;
  size_t flow_reference = 0, flow_tracked = 0, rotated_flow_added = 0;
  // Track one reference cohort through the stages. A monocular point
  // cannot be assigned a range in metres until VI scale is available.
  size_t range_known = 0, near_reference = 0, near_flow = 0;
  size_t near_after_prefilter = 0, near_tracked = 0;
  size_t temporal_corners = 0, temporal_forward = 0;
  size_t temporal_triangulated = 0, temporal_verified = 0;
  // Untriangulated left tracks, separate from landmark observations.
  size_t candidates_before = 0, candidates_carried = 0, candidates_after = 0;
  size_t history_added = 0, candidates_recovered = 0;
  bool near_dominated = false, background_refit = false;
  bool temporal_combined = false;
  bool truncated = false, soft_time_exceeded = false;
  // Additional checks for explicit raw RS + track_outliers only.
  size_t predicted_flow_rejected = 0, candidate_motion_rejected = 0;
  size_t map_patch_motion_rejected = 0;
  int64_t stereo_reference_age_ns = 0;
  bool stereo_flow_supported = false, stereo_pose_supported = false;
  // Separate pre-PnP patch proposals and measurements verified against
  // a pose fitted without the reobservations. Inliers survive final filters.
  size_t map_patch_attempts = 0, map_patch_matches = 0, map_patch_inliers = 0;
  size_t mature_projected = 0, mature_visible = 0, mature_older_matches = 0;
  size_t mature_candidates = 0, mature_attempts = 0, mature_matches = 0, mature_inliers = 0;
  size_t archive_candidates = 0, archive_attempts = 0;
  size_t archive_matches = 0, archive_inliers = 0;
  size_t anchor_attempts = 0, anchor_aligned = 0, anchor_inliers = 0;
};
struct TrackingResult {
  StereoFrame frame;
  TrackingQuality quality;
  TrackingState state = TrackingState::kLost;
  bool pose_valid = false, relocalized = false;
  std::optional<uint64_t> map_version, geometry_generation;
  std::optional<int64_t> reference_timestamp;
  std::optional<LocalMapToken> source_token;
  TrackingWorkStatistics work;
  std::string reason, calibration_version, noise_version;
  std::vector<CrossKeyframeMatch> temporal_matches = {};
};
// Rejects missing, invalid or stale bindings in a nonempty frame.
std::vector<ObservationGroupId> CaptureTrackingCohort(const StereoFrame& frame);
// Read-only diagnostics: no optimization, map writes or source-pixel mappings.
// RMS and group Mahalanobis norms are dimensionless and use sensor whitening.
TrackingResult DescribeTracking(
    const StereoFrame& frame,
    const std::vector<ObservationGroupId>& input_groups,
    const std::vector<Landmark>& points, const StereoFactorFactory& factory,
    bool success, bool initializing = false,
    const std::string& failure_reason = {});
TrackingResult DescribeTrackingWithPointLookup(
    const StereoFrame& frame,
    const std::vector<ObservationGroupId>& input_groups,
    const std::function<Vector3(int)>& point_lookup,
    const StereoFactorFactory& factory, bool success, bool initializing = false,
    const std::string& failure_reason = {},
    const std::vector<CrossKeyframeMatch>& temporal_matches = {});
}  // namespace keyframe
#endif
