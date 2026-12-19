#include "tiger_vslam/historical_bundle.h"

#include <algorithm>
#include <chrono>
#include <unordered_set>

#include "tiger_vslam/aliases.h"
#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/keyframe_neighborhood.h"
#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/local_mapping_backend.h"

namespace keyframe {
LocalBundleSelection SelectHistoricalBundle(const LocalMappingBackend& backend,
                                            const std::vector<int>& released,
                                            const std::vector<int>& active,
                                            LocalBaBudget budget,
                                            bool loop_aliases) {
  const auto start = std::chrono::steady_clock::now();
  LocalBundleSelection skip;
  skip.statistics.skipped = true;
  if (released.size() < 2 || active.empty()) return skip;
  const auto map = backend.Read();
  std::unordered_set<int> protected_ids(active.begin(), active.end());
  for (int id : active) {
    const auto& f = map.frames.at(id);
    if (!f.keyframe) protected_ids.insert(f.anchor);
  }
  const auto eligible = [&](int id) {
    const auto& f = map.frames.at(id);
    return f.keyframe && !f.local_ba_retired && !f.observations.empty() &&
           !protected_ids.count(id);
  };
  const int center = released.back();
  if (!eligible(center)) return skip;
  const auto& root = map.frames.at(center);
  std::unordered_set<int> reference;
  for (const auto& o : root.observations) reference.insert(o.point);
  std::vector<const StereoFrame*> candidates;
  for (int id : released)
    if (id != center && eligible(id)) candidates.push_back(&map.frames.at(id));
  std::sort(candidates.begin(), candidates.end(),
            [](auto* a, auto* b) { return a->id < b->id; });
  auto ranking = RankKeyframeNeighborhood(
      candidates, kLocalBaCandidateScanLimit,
      LocalBaNeighborhood::kCovisibility,
      [&](int point) -> std::optional<NeighborhoodReference> {
        if (!reference.count(point)) return {};
        return NeighborhoodReference{point, map.points.at(point).position,
                                     root.pose.Center()};
      },
      true);
  auto& keys = ranking.ranked_ids;
  if (keys.empty()) return skip;
  // Anchor on the strongest released neighbour. Shared VI landmarks supply
  // additional fixed boundary constraints without reusing live frame pixels.
  constexpr size_t kMaxHistory = 12;
  if (keys.size() >= kMaxHistory) keys.resize(kMaxHistory - 1);
  keys.push_back(center);
  // Reuse the bounded round-robin collector after spatial ranking.
  budget.neighborhood = LocalBaNeighborhood::kLegacy;
  auto selection = SelectLocalBundle(map.frames, map.points, keys,
                                     static_cast<int>(keys.size()), budget);
  if (!selection.usable || selection.data.fixed_count != 1) return skip;
  auto& data = selection.data;
  data.deterministic = true;
  const auto slots = data.positions.size();
  std::vector<int> count(slots);
  std::vector<bool> stereo(slots), in_center(slots);
  for (const auto& [slot, o] : data.features.back()) in_center[slot] = true;
  for (const auto& row : data.features) {
    size_t shared = 0;
    for (const auto& [slot, o] : row) {
      ++count[slot];
      stereo[slot] = stereo[slot] || o.right >= 0;
      shared += in_center[slot];
    }
    if (shared < 6) return skip;
  }
  const auto aliases = backend.LocalLandmarkAliases();
  const std::unordered_set<int> selected(keys.begin(), keys.end());
  for (size_t slot = 0; slot < slots; ++slot) {
    const int point = selection.point_ids[slot];
    // Unknown support, alias groups, and observations in any active state or
    // external keyframe are read-only, including recently tracked ordinary
    // frames.
    bool fixed = count[slot] < 2 || !stereo[slot] || loop_aliases ||
                 (aliases && aliases->Members(point).size() > 1);
    if (!fixed) {
      const auto observers = backend.BoundedObservers(point, 128);
      fixed = !observers ||
              std::any_of(observers->begin(), observers->end(), [&](int id) {
                return protected_ids.count(id) ||
                       (map.frames.at(id).keyframe && !selected.count(id));
              });
    }
    data.fixed_points.push_back(fixed);
  }
  selection.active_begin = 1;
  auto& stats = selection.statistics;
  stats.active_frames = keys.size() - 1;
  stats.fixed_frames = 1;
  stats.neighborhood = LocalBaNeighborhood::kCovisibility;
  stats.candidate_frames = candidates.size();
  stats.candidate_scans = ranking.scanned_observations;
  stats.candidate_scan_truncated = ranking.scan_truncated;
  stats.historical_observations = data.features.front().size();
  stats.historical_shared_points = std::count_if(
      data.features.front().begin(), data.features.front().end(),
      [&](const auto& feature) { return in_center[feature.first]; });
  stats.selection_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - start)
                           .count();
  return selection;
}

void MergeHistoricalBundle(const LocalBundleSelection& s,
                           const WindowBundleResult& result, int reference,
                           std::vector<StereoFrame>& frames,
                           std::vector<Landmark>& points,
                           BundleSubmitMetrics& m) {
  const auto reject = [&](const char* why) {
    m.merged_frame_ids.clear();
    m.merged_point_ids.clear();
    m.stale_rejected = 1;
    m.rejection_reason = why;
  };
  // Normal tagged BA tolerates appends. For VI even a new ordinary frame
  // may have acquired one of our points, invalidating the ownership proof.
  if (frames.empty() || frames.back().id != reference)
    return reject("historical BA ownership changed");
  if (!result.usable || !result.timing.solver_started)
    return reject("historical BA solve unavailable");
  // Validate the whole candidate before the first write. A lifecycle
  // retirement can revoke eligibility without changing the geometry token.
  for (size_t i = 0; i < s.frame_ids.size(); ++i) {
    const auto& f = frames.at(s.frame_ids[i]);
    const auto& pose = s.data.poses[i];
    if (!f.keyframe || f.local_ba_retired || !pose.rotation.allFinite() ||
        !pose.translation.allFinite() ||
        !(pose.rotation.transpose() * pose.rotation).isIdentity(1e-6) ||
        pose.rotation.determinant() <= 0 ||
        (pose.Center() - f.pose.Center()).norm() > .1 ||
        Eigen::AngleAxisd(pose.rotation * f.pose.rotation.transpose()).angle() >
            .05)
      return reject("historical BA pose rejected");
    if (i < s.active_begin) continue;
    const auto& mask = result.keep_mask.at(i);
    const size_t inliers =
        std::count_if(mask.begin(), mask.end(),
                      [](const auto& entry) { return entry.second != 0; });
    if (inliers < 6 || inliers * 10 < mask.size() * 9)
      return reject("historical BA support rejected");
    m.merged_frame_ids.push_back(f.id);
  }
  for (size_t i = 0; i < s.point_ids.size(); ++i) {
    if (s.data.fixed_points[i]) continue;
    if (s.point_ids[i] < 0 ||
        static_cast<size_t>(s.point_ids[i]) >= points.size() ||
        !s.data.positions[i].allFinite())
      return reject("historical BA point rejected");
    m.merged_point_ids.push_back(s.point_ids[i]);
  }
  // Keep original pixels, bindings and ordinary poses. Only the relative
  // bookkeeping for children of a changed historical anchor needs updating.
  for (size_t i = s.active_begin; i < s.frame_ids.size(); ++i) {
    auto& f = frames.at(s.frame_ids[i]);
    const auto& pose = s.data.poses[i];
    if (f.pose.rotation == pose.rotation &&
        f.pose.translation == pose.translation)
      continue;
    f.pose = pose;
    m.geometry_changed = true;
    for (size_t j = f.id + 1; j < frames.size() && !frames[j].keyframe; ++j)
      if (frames[j].anchor == f.id)
        frames[j].from_anchor = Compose(frames[j].pose, Inverse(pose));
  }
  for (size_t i = 0; i < s.point_ids.size(); ++i) {
    if (s.data.fixed_points[i]) continue;
    auto& p = points.at(s.point_ids[i]).position;
    m.geometry_changed |= p != s.data.positions[i];
    p = s.data.positions[i];
  }
  m.applied_previous = true;
}
}  // namespace keyframe
