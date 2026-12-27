#include "tiger_vslam/stereo_local_map.h"

#include <algorithm>
#include <unordered_set>

namespace keyframe {
void RecentMapTracker::Remember(const cv::Mat& image,
                                const StereoFrame& frame, bool retain_keyframes) {
  recovery_cutoff_ = frame.timestamp - 4000000000LL;
  if (!retain_keyframes) {
    for (auto it = images_.begin(); it != images_.end();)
      if (it->second.timestamp < recovery_cutoff_)
        it = images_.erase(it);
      else
        ++it;
  }
  if (frame.keyframe) images_[frame.id] = {frame.timestamp, image.clone(), {}};
  while (images_.size() > static_cast<size_t>(budget_.max_frames))
    images_.erase(images_.begin());
  if (!retain_keyframes) return;
  // Keep the original weak-tracking cache. Spend only the remaining image
  // budget on older keyframes; these need no LK derivatives or pyramids.
  size_t bytes = 0;
  for (auto it = images_.rbegin(); it != images_.rend(); ++it) {
    auto& host = it->second;
    bytes += host.image.total() * host.image.elemSize();
    if (host.timestamp >= recovery_cutoff_) continue;
    if (bytes > (48u << 20)) {
      images_.erase(images_.begin(), it.base());
      break;
    }
    host.pyramid.clear();
  }
}
int RecentMapTracker::Refine(const StereoImages& images, StereoFrame& current,
                             const std::vector<StereoFrame>& history,
                             const std::vector<Landmark>& points) const {
  std::unordered_set<int> present;
  for (const auto& feature : current.observations)
    present.insert(feature.point);
  std::vector<std::pair<int, int>> covisible;
  for (const auto& entry : images_) {
    const int id = entry.first;
    if (id < 0 || id >= static_cast<int>(history.size())) continue;
    const auto& host = history[id];
    const int64_t age = current.timestamp - host.timestamp;
    if (age < 300000000 || age > 4000000000LL) continue;
    int common = 0;
    for (const auto& feature : host.observations)
      common += static_cast<int>(present.count(feature.point));
    if (common >= 20) covisible.emplace_back(common, id);
  }
  std::sort(covisible.rbegin(), covisible.rend());
  StereoFrame merged = current;
  int attempted = 0, previous = -100;
  std::unordered_set<int> added;
  for (const auto& entry : covisible) {
    const int id = entry.second;
    if (std::abs(id - previous) < 5) continue;
    previous = id;
    StereoFrame proposal;
    if (matcher_.Verify(images_.at(id).image, images, history[id], current,
                        points, proposal)) {
      for (const auto& feature : proposal.observations) {
        if (present.count(feature.point)) continue;
        // Preserve existing associations. Ambiguous projections are not fused
        // merely because they happen to be close in the image.
        if (std::any_of(merged.observations.begin(), merged.observations.end(),
                        [&](const Observation& other) {
                          return cv::norm(feature.pixel - other.pixel) < 3;
                        }))
          continue;
        merged.observations.push_back(feature);
        present.insert(feature.point);
        added.insert(feature.point);
        if (added.size() >= 200) break;
      }
    }
    if (++attempted >= 3 || added.size() >= 200) break;
  }
  if (added.size() < 10 || !StereoOptimizer(camera_).Track(merged, points) ||
      (merged.pose.Center() - current.pose.Center()).norm() > .1 ||
      Eigen::AngleAxisd(merged.pose.rotation *
                        current.pose.rotation.transpose())
              .angle() > .03)
    return 0;
  int accepted = 0;
  for (const auto& feature : merged.observations)
    accepted += static_cast<int>(added.count(feature.point));
  if (accepted < 10) return 0;
  current = std::move(merged);
  return accepted;
}
}  // namespace keyframe
