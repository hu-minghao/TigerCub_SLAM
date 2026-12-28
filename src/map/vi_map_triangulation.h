#pragma once

#include <map>

#include "vi_place_map.h"

namespace keyframe::prior {
struct FeatureTrack {
  Vector3 point;
  int local_id = -1;
  std::vector<std::pair<int, int>> rows;
};

// Only appearance correspondences are invariant to a new local BA revision.
// Recheck epipolar geometry, identities, depth and reprojections every time.
using TemporalMatches =
    std::map<std::pair<int64_t, int64_t>, std::vector<cv::DMatch>>;
std::vector<FeatureTrack> TriangulatedTracks(
    const CameraModel& camera, const std::vector<MappingView>& views,
    TemporalMatches& cache);
}  // namespace keyframe::prior
