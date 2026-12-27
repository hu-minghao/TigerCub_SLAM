#include "tiger_vslam/stereo_local_map.h"

#include <algorithm>
#include <tuple>
#include <unordered_set>

namespace keyframe {
namespace {
constexpr size_t kHistoryBytes = 48u << 20;
constexpr int kRadius = 12;
constexpr int kSide = 2 * kRadius;

bool PixelOrder(cv::Point a, cv::Point b) {
  return std::tie(a.y, a.x) < std::tie(b.y, b.x);
}

std::vector<cv::Point> MeasuredCenters(const cv::Mat& image,
                                       const StereoFrame& frame) {
  std::vector<cv::Point> centers;
  const size_t n = std::min<size_t>(128, frame.observations.size());
  centers.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const auto p = frame.observations[i * frame.observations.size() / n].pixel;
    if (p.x >= kRadius && p.y >= kRadius && p.x < image.cols - kRadius &&
        p.y < image.rows - kRadius)
      centers.emplace_back(static_cast<int>(p.x), static_cast<int>(p.y));
  }
  std::sort(centers.begin(), centers.end(), PixelOrder);
  centers.erase(std::unique(centers.begin(), centers.end()), centers.end());
  return centers;
}
}  // namespace

void RecentMapTracker::Archive(int id, CachedImage& host) {
  if (host.centers.empty() || host.image.type() != CV_8UC1) return;
  // Copy integer-aligned windows without resampling. During matching the
  // fractional part of the original observation is restored exactly.
  cv::Mat tiles(static_cast<int>(host.centers.size()) * kSide, kSide, CV_8UC1);
  int row = 0;
  for (const auto& p : host.centers) {
    host.image(cv::Rect(p.x - kRadius, p.y - kRadius, kSide, kSide))
        .copyTo(tiles.rowRange(row, row + kSide));
    row += kSide;
  }
  auto& record = patches_[id];
  patch_bytes_ -= record.image.total();
  patch_bytes_ += tiles.total();
  record = {host.timestamp, std::move(tiles), {}, std::move(host.centers)};
}

cv::Mat RecentMapTracker::ArchivedPatch(const StereoFrame& host,
                                        cv::Point2f& pixel) const {
  const auto entry = patches_.find(host.id);
  if (entry == patches_.end() || entry->second.timestamp != host.timestamp)
    return {};
  const auto& record = entry->second;
  const auto& centers = record.centers;
  const cv::Point p(static_cast<int>(pixel.x), static_cast<int>(pixel.y));
  auto it = std::lower_bound(centers.begin(), centers.end(), p, PixelOrder);
  if (it == centers.end() || *it != p) return {};
  pixel -= cv::Point2f(p.x - kRadius, p.y - kRadius);
  const int row = static_cast<int>(it - centers.begin()) * kSide;
  return record.image.rowRange(row, row + kSide);
}

void RecentMapTracker::Remember(const cv::Mat& image, const StereoFrame& frame,
                                bool retain_keyframes, bool spatial_keyframes) {
  recovery_cutoff_ = frame.timestamp - 4000000000LL;
  const bool archive = retain_keyframes && spatial_keyframes;
  if (!archive) {
    patches_.clear();
    patch_bytes_ = 0;
  }
  if (!retain_keyframes) {
    for (auto it = images_.begin(); it != images_.end();)
      if (it->second.timestamp < recovery_cutoff_)
        it = images_.erase(it);
      else
        ++it;
  }
  if (frame.keyframe) {
    auto& host = images_[frame.id];
    host = {frame.timestamp, image.clone(), {}};
    if (archive) host.centers = MeasuredCenters(image, frame);
  }
  const auto evict = [&] {
    auto it = images_.begin();
    if (archive) Archive(it->first, it->second);
    images_.erase(it);
  };
  while (images_.size() > static_cast<size_t>(budget_.max_frames)) evict();
  if (!retain_keyframes) return;
  // Preserve the 4 s recovery cache. With spatial selection, give older
  // measured windows the remaining space after the recent full images.
  size_t bytes = 0;
  for (auto& entry : images_) {
    auto& host = entry.second;
    bytes += host.image.total() * host.image.elemSize();
    if (host.timestamp < recovery_cutoff_) host.pyramid.clear();
  }
  const auto full_limit = archive ? kHistoryBytes / 3 : kHistoryBytes;
  while (bytes > full_limit && !images_.empty() &&
         images_.begin()->second.timestamp < recovery_cutoff_) {
    const auto& oldest = images_.begin()->second.image;
    bytes -= oldest.total() * oldest.elemSize();
    evict();
  }
  while (!patches_.empty() &&
         (bytes + patch_bytes_ > kHistoryBytes || patches_.size() > 512)) {
    patch_bytes_ -= patches_.begin()->second.image.total();
    patches_.erase(patches_.begin());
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
