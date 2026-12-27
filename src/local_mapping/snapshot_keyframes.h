#ifndef TIGER_VSLAM_SNAPSHOT_KEYFRAMES_H_
#define TIGER_VSLAM_SNAPSHOT_KEYFRAMES_H_

#include <unordered_set>

#include "tiger_vslam/local_map_snapshot.h"

namespace keyframe {
// Apply the same eligibility rule when scoring, filling by time or computing
// the chronological comparison. Required tracking hosts are handled separately.
bool VisualHistoryFrame(LocalMapReadView map, const LocalMapToken& token,
                        int id);

// All references are borrowed from one read-only owner revision. An explicit
// point request alone does not make the point a covisibility anchor.
struct SnapshotKeyframeQuery {
  LocalMapReadView map;
  const LocalMapToken& token;
  const StereoObservationGeometry& geometry;
  const TrackingBudget& budget;
  const std::vector<StereoFrame>& fixed;
  const std::unordered_set<int>& fixed_ids;
  const std::vector<uint8_t>* retired;
  const ObservationReadView* index;
  std::function<int(int)> canonical;
  std::function<int(int)> observed_from;
  size_t available_points;
  bool allow_revisits;
};

// Returns optional IDs in selection order. The caller retains ownership of
// frame/point budgets, measurement validation and the chronological fallback.
std::vector<int> RankSnapshotKeyframes(const SnapshotKeyframeQuery& query,
                                       SnapshotStatistics& stats);
}  // namespace keyframe
#endif
