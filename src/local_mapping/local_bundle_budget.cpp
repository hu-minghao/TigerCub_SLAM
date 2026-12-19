#include "tiger_vslam/local_bundle_budget.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/stereo_joint.h"
namespace keyframe {
LocalBundleSelection SelectLocalBundle(const std::vector<StereoFrame>& frames,
                                       const std::vector<Landmark>& points,
                                       const std::vector<int>& keys, int window,
                                       const LocalBaBudget& budget,
                                       bool dense) {
  const auto started = std::chrono::steady_clock::now();
  if (budget.neighborhood != LocalBaNeighborhood::kLegacy &&
      budget.neighborhood != LocalBaNeighborhood::kTemporal &&
      budget.neighborhood != LocalBaNeighborhood::kCovisibility)
    throw std::invalid_argument("Invalid local BA neighborhood");
  if (window < 2 || budget.fixed_frames < 0 || budget.max_points < 30 ||
      budget.max_observations < 60)
    throw std::invalid_argument("Invalid local BA budget");
  if (budget.neighborhood != LocalBaNeighborhood::kLegacy) {
    if (dense)
      throw std::invalid_argument(
          "Neighborhood local BA requires sparse factors");
    return SelectNeighborhoodBundle(frames, points, keys, window, budget);
  }
  LocalBundleSelection s;
  const size_t active = std::min(keys.size(), static_cast<size_t>(window));
  const size_t first = keys.size() - active;
  const size_t fixed =
      std::min(first, static_cast<size_t>(budget.fixed_frames));
  const size_t begin = first - fixed;
  s.active_begin = fixed;
  s.statistics.active_frames = active;
  s.statistics.fixed_frames = fixed;
  s.frame_ids.insert(s.frame_ids.end(), keys.begin() + begin, keys.end());
  std::unordered_set<int> active_ids(keys.begin() + first, keys.end());
  size_t ordinary_scanned = 0;
  if (dense) {
    std::vector<int> ordinary;
    size_t scanned = 0;
    for (size_t i = frames.size();
         i > 0 && scanned < static_cast<size_t>(budget.max_observations) &&
         ordinary.size() < active;) {
      --i;
      ++scanned;
      const auto& f = frames[i];
      if (!f.keyframe && active_ids.count(f.anchor))
        ordinary.push_back(static_cast<int>(i));
    }
    std::reverse(ordinary.begin(), ordinary.end());
    ordinary_scanned = scanned;
    s.statistics.ordinary_frames = ordinary.size();
    s.frame_ids.insert(s.frame_ids.end(), ordinary.begin(), ordinary.end());
  }
  s.statistics.scanned_frames = s.frame_ids.size() + ordinary_scanned;
  s.data.poses.reserve(s.frame_ids.size());
  s.data.features.resize(s.frame_ids.size());
  s.observation_indices.resize(s.frame_ids.size());
  for (int id : s.frame_ids) {
    if (id < 0 || static_cast<size_t>(id) >= frames.size())
      throw std::invalid_argument("Invalid local BA frame slot");
    s.data.poses.push_back(frames[id].pose);
  }
  s.data.fixed_count = static_cast<int>(fixed) + 1;
  std::unordered_map<int, int> slots;
  std::vector<std::unordered_set<int>> seen(s.frame_ids.size());
  size_t scan = 0;
  // Round robin prevents a single prolific frame consuming the entire window.
  const auto collect = [&](size_t from, size_t to, bool introduce) {
    std::vector<size_t> cursors(to - from);
    bool remaining = true;
    while (remaining && scan < static_cast<size_t>(budget.max_observations)) {
      remaining = false;
      for (size_t rev = to;
           rev > from && scan < static_cast<size_t>(budget.max_observations);) {
        const size_t i = --rev;
        const auto& obs = frames[s.frame_ids[i]].observations;
        auto& cursor = cursors[i - from];
        if (cursor >= obs.size()) continue;
        remaining = true;
        ++scan;
        const size_t observation_index = cursor++;
        const auto& o = obs[observation_index];
        if (o.point < 0 || static_cast<size_t>(o.point) >= points.size() ||
            !points[o.point].position.allFinite() ||
            !seen[i].insert(o.point).second)
          continue;
        auto it = slots.find(o.point);
        if (it == slots.end()) {
          if (!introduce ||
              slots.size() >= static_cast<size_t>(budget.max_points))
            continue;
          it = slots.emplace(o.point, static_cast<int>(s.point_ids.size()))
                   .first;
          s.point_ids.push_back(o.point);
          s.data.positions.push_back(points[o.point].position);
          s.data.depth_information.push_back(points[o.point].depth_information);
        }
        s.data.features[i].emplace_back(it->second, o);
        s.observation_indices[i].push_back(observation_index);
        ++s.statistics.observations;
      }
    }
  };
  collect(fixed, s.frame_ids.size(), true);
  collect(0, fixed, false);
  bool any_stereo = false;
  for (const auto& row : s.data.features)
    for (const auto& feature : row)
      if (feature.second.right >= 0) any_stereo = true;
  s.data.deterministic = !any_stereo;
  if (!any_stereo && s.data.fixed_count < 2) s.data.fixed_count = 2;
  s.statistics.scanned_observations = scan;
  s.statistics.points = s.point_ids.size();
  size_t used = 0;
  bool free_used = false, fixed_used = false;
  for (size_t i = 0; i < s.data.features.size(); ++i)
    if (!s.data.features[i].empty()) {
      ++used;
      free_used |= static_cast<int>(i) >= s.data.fixed_count;
      fixed_used |= static_cast<int>(i) < s.data.fixed_count;
    }
  s.usable = s.point_ids.size() >= 30 && s.statistics.observations >= 60 &&
             used >= 2 && free_used && fixed_used;
  s.statistics.skipped = !s.usable;
  s.statistics.selection_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
  return s;
}
bool MergeLocalBundle(const LocalBundleSelection& s,
                      const WindowBundleResult& result,
                      std::vector<StereoFrame>& frames,
                      std::vector<Landmark>& points) {
  if (!result.usable) throw std::runtime_error(result.error);
  bool changed = false;
  for (size_t i = s.active_begin; i < s.frame_ids.size(); ++i) {
    auto& f = frames.at(s.frame_ids[i]);
    const auto& pose = s.data.poses[i];
    changed |= f.pose.rotation != pose.rotation ||
               f.pose.translation != pose.translation;
    f.pose = pose;
    if (i >= result.keep_mask.size()) continue;
    const auto& mask = result.keep_mask[i];
    const auto before = f.observations.size();
    std::unordered_set<size_t> rejected;
    for (size_t j = 0; j < s.data.features[i].size(); ++j) {
      const auto it = mask.find(s.data.features[i][j].second.point);
      if (it != mask.end() && !it->second)
        rejected.insert(s.observation_indices[i][j]);
    }
    size_t index = 0;
    f.observations.erase(
        std::remove_if(
            f.observations.begin(), f.observations.end(),
            [&](const Observation&) { return rejected.count(index++) != 0; }),
        f.observations.end());
    changed |= before != f.observations.size();
  }
  for (size_t i = 0; i < s.point_ids.size(); ++i) {
    auto& p = points.at(s.point_ids[i]).position;
    changed |= p != s.data.positions[i];
    p = s.data.positions[i];
  }
  // Compatibility anchor bookkeeping is an owner write, not part of job
  // construction.
  for (auto& f : frames) {
    if (f.keyframe) continue;
    if (std::find(s.frame_ids.begin() + s.active_begin, s.frame_ids.end(),
                  f.anchor) == s.frame_ids.end())
      continue;
    const auto relative = Compose(f.pose, Inverse(frames.at(f.anchor).pose));
    changed |= f.from_anchor.rotation != relative.rotation ||
               f.from_anchor.translation != relative.translation;
    f.from_anchor = relative;
  }
  return changed;
}
bool OptimizeLocalBundle(const StereoFactorFactory& factory,
                         const JointStereoOptimizer* dense,
                         std::vector<StereoFrame>& frames,
                         std::vector<Landmark>& points,
                         const std::vector<int>& keys, int window,
                         int iterations, const LocalBaBudget& budget,
                         const std::function<void()>& checkpoint,
                         BundleTiming* timing, LocalBaStatistics* statistics) {
  auto s =
      SelectLocalBundle(frames, points, keys, window, budget, dense != nullptr);
  s.statistics.iterations = iterations;
  if (statistics) *statistics = s.statistics;
  if (timing) *timing = {};
  if (!s.usable || iterations <= 0) return false;
  WindowBundleResult result;
  if (dense) {
    std::vector<StereoFrame> compact(s.frame_ids.size());
    std::vector<Landmark> compact_points;
    for (size_t i = 0; i < s.data.positions.size(); ++i)
      compact_points.push_back({s.data.positions[i], s.data.depth_information.at(i)});
    for (size_t i = 0; i < compact.size(); ++i) {
      compact[i].id = static_cast<int>(i);
      compact[i].pose = s.data.poses[i];
      for (const auto& [slot, o] : s.data.features[i]) {
        auto copy = o;
        copy.point = slot;
        compact[i].observations.push_back(copy);
      }
    }
    dense->Optimize(compact, compact_points, static_cast<int>(s.active_begin),
                    iterations, checkpoint);
    result.usable = true;
    result.keep_mask.resize(compact.size());
    for (size_t i = 0; i < compact.size(); ++i) {
      s.data.poses[i] = compact[i].pose;
      std::unordered_set<int> kept;
      for (const auto& o : compact[i].observations) kept.insert(o.point);
      for (const auto& [slot, o] : s.data.features[i])
        result.keep_mask[i][o.point] = kept.count(slot) ? 1 : 0;
    }
    for (size_t i = 0; i < compact_points.size(); ++i)
      s.data.positions[i] = compact_points[i].position;
  } else
    result = SolveWindowBundle(factory, s.data, iterations, checkpoint);
  if (timing) *timing = result.timing;
  return MergeLocalBundle(s, result, frames, points);
}
bool StereoOptimizer::BundleLocal(std::vector<StereoFrame>& frames,
                                  std::vector<Landmark>& points,
                                  const std::vector<int>& keys, int window,
                                  int iterations, const LocalBaBudget& budget,
                                  const JointStereoOptimizer* dense,
                                  const std::function<void()>& checkpoint,
                                  BundleTiming* timing,
                                  LocalBaStatistics* statistics) const {
  return OptimizeLocalBundle(*factory_, dense, frames, points, keys, window,
                             iterations, budget, checkpoint, timing,
                             statistics);
}
}  // namespace keyframe
