#include <algorithm>
#include <unordered_set>

#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/feature_parallel.h"
namespace keyframe {
SnapshotRequirements Relocalizer::Requirements(size_t max_entries,
                                               size_t max_observations,
                                               size_t max_points) const {
  SnapshotRequirements result;
  std::unordered_set<int> points;
  const size_t begin = entries_.size() - std::min(max_entries, entries_.size());
  for (size_t i = entries_.size(); i > begin; --i) {
    const auto& entry = entries_[i - 1];
    result.host_frames.push_back(entry.frame_id);
    const size_t count = std::min(max_observations, entry.point_ids.size());
    // The selector uses only the first max_points IDs. Keep one extra ID
    // to preserve its truncation signal and keep collecting all host poses.
    for (size_t j = 0; j < count && result.point_ids.size() <= max_points; ++j)
      if (points.insert(entry.point_ids[j]).second)
        result.point_ids.push_back(entry.point_ids[j]);
  }
  return result;
}
bool Relocalizer::Recover(const cv::Mat& image, StereoFrame& frame,
                          const LocalMapSnapshot& snapshot,
                          const StereoOptimizer& optimizer,
                          const std::function<void(StereoFrame&)>& prepare,
                          size_t max_entries, FeatureParallelExecutor* parallel,
                          const cv::Mat& mask) const {
  if (!max_entries || entries_.empty()) return false;
  std::vector<cv::KeyPoint> features;
  cv::Mat descriptors;
  orb_->detectAndCompute(image, mask, features, descriptors);
  if (descriptors.rows < minimum_matches_) return false;
  struct Candidate {
    size_t entry;
    std::vector<cv::DMatch> matches;
  };
  const size_t count = std::min(max_entries, entries_.size());
  const size_t begin = entries_.size() - count;
  // Matcher state belongs to one worker. Results stay in insertion order
  // even when ties span workers. Run PnP and binding on the owner thread.
  std::vector<Candidate> candidates(count);
  const auto match_hosts = [&](size_t first, size_t end) {
    cv::BFMatcher matcher(cv::NORM_HAMMING);
    for (size_t slot = first; slot < end; ++slot) {
      const size_t i = begin + slot;
      const auto& entry = entries_[i];
      if (entry.descriptors.empty()) continue;
      const size_t cap = std::min(snapshot.FrameObservationCount(entry.frame_id),
                                  entry.point_ids.size());
      if (cap < static_cast<size_t>(minimum_matches_)) continue;
      std::vector<std::vector<cv::DMatch>> pairs;
      matcher.knnMatch(entry.descriptors.rowRange(0, static_cast<int>(cap)),
                       descriptors, pairs, 2);
      Candidate candidate{i, {}};
      std::unordered_set<int> points, pixels;
      for (const auto& pair : pairs) {
        if (pair.size() != 2 || pair[0].distance >= .75f * pair[1].distance ||
            pair[0].distance >= 60)
          continue;
        const auto& match = pair[0];
        const auto* point = snapshot.FindPoint(entry.point_ids[match.queryIdx]);
        if (!point || points.count(point->canonical_id) ||
            pixels.count(match.trainIdx))
          continue;
        points.insert(point->canonical_id);
        pixels.insert(match.trainIdx);
        candidate.matches.push_back(match);
      }
      candidates[slot] = std::move(candidate);
    }
  };
  if (parallel && count > 1)
    parallel->Run(count, match_hosts);
  else
    match_hosts(0, count);
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const auto& a, const auto& b) {
                     return a.matches.size() > b.matches.size();
                   });
  for (size_t rank = 0; rank < std::min<size_t>(10, candidates.size());
       ++rank) {
    const auto& candidate = candidates[rank];
    if (candidate.matches.size() < static_cast<size_t>(minimum_matches_)) break;
    const auto& entry = entries_[candidate.entry];
    StereoFrame proposal = frame;
    proposal.pose = snapshot.FindFrame(entry.frame_id)->pose;
    proposal.observations.clear();
    for (const auto& match : candidate.matches)
      proposal.observations.push_back(
          {snapshot.CanonicalPoint(entry.point_ids[match.queryIdx]),
           features[match.trainIdx].pt, -1});
    if (prepare) prepare(proposal);
    if (optimizer.TrackWithSnapshot(proposal, snapshot) &&
        proposal.observations.size() >= static_cast<size_t>(minimum_matches_) &&
        proposal.observations.size() >= .35 * candidate.matches.size()) {
      frame = std::move(proposal);
      frame.status = "relocalized";
      return true;
    }
  }
  return false;
}
}  // namespace keyframe
