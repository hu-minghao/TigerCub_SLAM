#ifndef TIGER_VSLAM_STEREO_LOCAL_MAP_H_
#define TIGER_VSLAM_STEREO_LOCAL_MAP_H_
#include <map>
#include <unordered_set>

#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/stereo_loop.h"
#include "tiger_vslam/tracking_result.h"
namespace keyframe {
// Reobserve selected recent landmarks lost by temporal tracking. The bound
// snapshot path uses model projections, warped patches and the frontend stereo
// matcher; the dense overload retains legacy archive replay behavior.
class RecentMapTracker {
 public:
  explicit RecentMapTracker(Camera camera)
      : camera_(camera), matcher_(camera) {}
  RecentMapTracker(Camera camera,
                   std::shared_ptr<const StereoModelContext> context,
                   std::shared_ptr<const StereoFactorFactory> factory,
                   TrackingBudget budget,
                   FeatureParallelExecutor* parallel = nullptr);
  SnapshotRequirements Requirements(size_t max_hosts) const;
  // Remeasure an existing flow track in place, preserving its identity.
  // The returned indices refer to the input observations, not point IDs.
  std::vector<size_t> AlignMature(const StereoImages& images, StereoFrame& current,
                                  const LocalMapSnapshot& snapshot,
                                  TrackingWorkStatistics& work) const;
  // Verify lost monocular points against a measured host and an independently
  // tracked pose. Only appends measured left-image pixels, never predictions.
  int MatchMature(const StereoImages& images, StereoFrame& current,
                  const LocalMapSnapshot& snapshot, double meters_per_unit,
                  const std::unordered_set<int>& excluded,
                  TrackingWorkStatistics& work,
                  std::vector<int>* archive_matches = nullptr) const;
  int Refine(const StereoImages& images, StereoFrame& current,
             const LocalMapSnapshot& snapshot, StereoFrontend& frontend,
             const StereoOptimizer& optimizer,
             const std::function<void(StereoFrame&)>& prepare,
             TrackingWorkStatistics* statistics = nullptr,
             const std::unordered_set<int>& excluded_points = {},
             PoseDiagnostics* recovery_pose = nullptr) const;
  int Refine(StereoLkPyramids& stereo_pyramids, StereoFrame& current,
             const LocalMapSnapshot& snapshot, StereoFrontend& frontend,
             const StereoOptimizer& optimizer,
             const std::function<void(StereoFrame&)>& prepare,
             TrackingWorkStatistics* statistics = nullptr,
             const std::unordered_set<int>& excluded_points = {},
             PoseDiagnostics* recovery_pose = nullptr, size_t host_limit = 0) const;
  int Refine(const StereoImages& images, StereoFrame& current,
             const std::vector<StereoFrame>& history,
             const std::vector<Landmark>& points) const;
  void Remember(const cv::Mat& image, const StereoFrame& frame,
                bool retain_keyframes = false, bool spatial_keyframes = false);

 private:
  Camera camera_;
  HistoricalLoopMatcher matcher_;
  std::shared_ptr<const StereoModelContext> context_;
  std::shared_ptr<const StereoFactorFactory> factory_;
  TrackingBudget budget_;
  FeatureParallelExecutor* parallel_ = nullptr;
  struct CachedImage {
    int64_t timestamp;
    cv::Mat image;
    mutable std::vector<cv::Mat> pyramid;
    std::vector<cv::Point> centers = {};
  };
  // Old exposures store only small measured windows. Pose and landmark
  // geometry always come from the current snapshot, never this cache.
  void Archive(int id, CachedImage& host);
  cv::Mat ArchivedPatch(const StereoFrame& host, cv::Point2f& pixel) const;
  std::map<int, CachedImage> images_;
  std::map<int, CachedImage> patches_;
  size_t patch_bytes_ = 0;
  int64_t recovery_cutoff_ = 0;
};
}  // namespace keyframe
#endif
