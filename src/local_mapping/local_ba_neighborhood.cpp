#include "tiger_vslam/local_ba_neighborhood.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/keyframe_neighborhood.h"

namespace keyframe {
namespace {

// Every read consumes one scan, including invalid and duplicate observations.
// Slots are chronological; newest-first round robin shares the hard cap fairly.
template <class Visitor>
size_t Scan(const std::vector<StereoFrame>& frames, const std::vector<int>& ids,
            size_t limit, Visitor visit, bool* truncated = nullptr) {
  std::vector<size_t> cursors(ids.size());
  size_t scans = 0;
  bool remaining = true;
  while (remaining && scans < limit) {
    remaining = false;
    for (size_t rev = ids.size(); rev > 0 && scans < limit;) {
      const size_t i = --rev;
      const auto& observations = frames[ids[i]].observations;
      if (cursors[i] >= observations.size()) continue;
      remaining = true;
      const size_t ordinal = cursors[i]++;
      ++scans;
      visit(i, ordinal, observations[ordinal]);
    }
  }
  if (truncated) {
    *truncated = false;
    for (size_t i = 0; i < ids.size(); ++i)
      *truncated |= cursors[i] < frames[ids[i]].observations.size();
  }
  return scans;
}
bool ValidPoint(const Observation& observation,
                const std::vector<Landmark>& points) {
  return observation.point >= 0 &&
         static_cast<size_t>(observation.point) < points.size() &&
         points[observation.point].position.allFinite();
}
}  // namespace

const char* LocalBaNeighborhoodName(LocalBaNeighborhood mode) {
  switch (mode) {
    case LocalBaNeighborhood::kLegacy:
      return "legacy";
    case LocalBaNeighborhood::kTemporal:
      return "temporal";
    case LocalBaNeighborhood::kCovisibility:
      return "covisibility";
  }
  throw std::invalid_argument("Invalid --ba-neighborhood mode");
}
LocalBaNeighborhood ParseLocalBaNeighborhood(const std::string& value) {
  for (auto mode :
       {LocalBaNeighborhood::kLegacy, LocalBaNeighborhood::kTemporal,
        LocalBaNeighborhood::kCovisibility})
    if (value == LocalBaNeighborhoodName(mode)) return mode;
  throw std::invalid_argument("Invalid --ba-neighborhood: " + value);
}

LocalBundleSelection SelectNeighborhoodBundle(
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const std::vector<int>& keys, int window, const LocalBaBudget& budget) {
  const auto started = std::chrono::steady_clock::now();
  if (budget.neighborhood == LocalBaNeighborhood::kLegacy)
    return SelectLocalBundle(frames, points, keys, window, budget);
  if (window < 2 || budget.fixed_frames < 0 || budget.max_points < 30 ||
      budget.max_observations < 60 ||
      (budget.neighborhood != LocalBaNeighborhood::kTemporal &&
       budget.neighborhood != LocalBaNeighborhood::kCovisibility))
    throw std::invalid_argument("Invalid neighborhood local BA budget");
  LocalBundleSelection selection;
  auto& stats = selection.statistics;
  stats.neighborhood = budget.neighborhood;
  const size_t active_count =
      std::min(keys.size(), static_cast<size_t>(window));
  const size_t first = keys.size() - active_count;
  const size_t candidate_count =
      budget.fixed_frames == 0 ? 0
                               : std::min(first, kLocalBaCandidateFrameLimit);
  std::vector<int> active(keys.begin() + first, keys.end());
  std::vector<int> candidates(keys.begin() + first - candidate_count,
                              keys.begin() + first);
  for (const auto* ids : {&active, &candidates})
    for (int id : *ids)
      if (id < 0 || static_cast<size_t>(id) >= frames.size())
        throw std::invalid_argument("Invalid local BA frame slot");
  stats.active_frames = active_count;
  stats.candidate_frames = candidate_count;
  // Candidate slots include historical slots later reread for residuals.
  stats.scanned_frames = active_count + candidate_count;
  const size_t total_limit = static_cast<size_t>(budget.max_observations);
  const size_t active_limit =
      candidate_count ? total_limit * 3 / 4 : total_limit;
  std::vector<std::vector<std::pair<int, Observation>>> active_features(
      active_count);
  std::vector<std::vector<size_t>> active_ordinals(active_count);
  std::vector<std::unordered_set<int>> seen(active_count);
  std::unordered_map<int, int> slots;
  stats.active_scans =
      Scan(frames, active, active_limit,
           [&](size_t i, size_t ordinal, const Observation& observation) {
             if (!ValidPoint(observation, points) ||
                 !seen[i].insert(observation.point).second)
               return;
             auto it = slots.find(observation.point);
             if (it == slots.end()) {
               if (slots.size() >= static_cast<size_t>(budget.max_points))
                 return;
               it = slots.emplace(observation.point, selection.point_ids.size())
                        .first;
               selection.point_ids.push_back(observation.point);
               selection.data.positions.push_back(
                   points[observation.point].position);
               selection.data.depth_information.push_back(
                   points[observation.point].depth_information);
             }
             active_features[i].emplace_back(it->second, observation);
             active_ordinals[i].push_back(ordinal);
             ++stats.observations;
           });
  const size_t history_limit = total_limit - stats.active_scans;
  // Only observations actually retained on a free activity frame establish
  // connectivity; the earliest activity frame is the fixed gauge anchor.
  std::unordered_map<int, size_t> latest_free;
  for (size_t i = 1; i < active_features.size(); ++i)
    for (const auto& feature : active_features[i])
      latest_free[feature.second.point] = i;
  std::vector<const StereoFrame*> historical_candidates;
  historical_candidates.reserve(candidate_count);
  for (int id : candidates)
    if (!frames[id].local_ba_retired)
      historical_candidates.push_back(&frames[id]);
  auto ranking = RankKeyframeNeighborhood(
      historical_candidates, kLocalBaCandidateScanLimit, budget.neighborhood,
      [&](int point) -> std::optional<NeighborhoodReference> {
        const auto free = latest_free.find(point);
        if (free == latest_free.end()) return {};
        // Membership in latest_free already proves that this is a valid point.
        return NeighborhoodReference{
            point, points[point].position,
            frames[active[free->second]].pose.Center()};
      },
      true);
  stats.candidate_scans = ranking.scanned_observations;
  stats.candidate_scan_truncated = ranking.scan_truncated;
  auto& ranked = ranking.ranked_ids;
  if (ranked.size() > static_cast<size_t>(budget.fixed_frames))
    ranked.resize(budget.fixed_frames);
  const std::unordered_set<int> selected(ranked.begin(), ranked.end());
  std::vector<int> historical;
  for (int id : candidates)
    if (selected.count(id)) historical.push_back(id);
  std::vector<std::vector<std::pair<int, Observation>>> history_features(
      historical.size());
  std::vector<std::vector<size_t>> history_ordinals(historical.size());
  seen.clear();
  seen.resize(historical.size());
  std::unordered_set<int> shared_points;
  stats.historical_scans =
      Scan(frames, historical, history_limit,
           [&](size_t i, size_t ordinal, const Observation& observation) {
             if (!ValidPoint(observation, points) ||
                 !seen[i].insert(observation.point).second ||
                 latest_free.find(observation.point) == latest_free.end())
               return;
             history_features[i].emplace_back(slots.at(observation.point),
                                              observation);
             history_ordinals[i].push_back(ordinal);
             shared_points.insert(observation.point);
             ++stats.historical_observations;
           });
  const auto append = [&](int id,
                          std::vector<std::pair<int, Observation>>& features,
                          std::vector<size_t>& ordinals) {
    selection.frame_ids.push_back(id);
    selection.data.poses.push_back(frames[id].pose);
    selection.data.features.push_back(std::move(features));
    selection.observation_indices.push_back(std::move(ordinals));
  };
  for (size_t i = 0; i < historical.size(); ++i)
    if (!history_features[i].empty())
      append(historical[i], history_features[i], history_ordinals[i]);
  selection.active_begin = selection.frame_ids.size();
  stats.fixed_frames = selection.active_begin;
  stats.no_historical_constraint = selection.active_begin == 0;
  for (size_t i = 0; i < active.size(); ++i)
    append(active[i], active_features[i], active_ordinals[i]);
  selection.data.fixed_count = static_cast<int>(selection.active_begin) + 1;
  stats.observations += stats.historical_observations;
  stats.historical_shared_points = shared_points.size();
  stats.scanned_observations = stats.active_scans + stats.historical_scans;
  stats.points = selection.point_ids.size();
  size_t used = 0;
  bool fixed_used = false, free_used = false;
  for (size_t i = 0; i < selection.data.features.size(); ++i)
    if (!selection.data.features[i].empty()) {
      ++used;
      fixed_used |= static_cast<int>(i) < selection.data.fixed_count;
      free_used |= static_cast<int>(i) >= selection.data.fixed_count;
    }
  selection.usable = stats.points >= 30 && stats.observations >= 60 &&
                     used >= 2 && fixed_used && free_used;
  stats.skipped = !selection.usable;
  stats.selection_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
  return selection;
}
}  // namespace keyframe
