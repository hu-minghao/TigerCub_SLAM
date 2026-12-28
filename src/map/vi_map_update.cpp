#include <algorithm>
#include <cmath>
#include <deque>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/stereo_pose_graph.h"
#include "vi_place_map.h"

namespace keyframe::prior {
namespace {
struct Constraint {
  const Anchor* anchor;
  CameraPose local;  // motion source, either the final map or continuous VI
  CameraPose initial;
  CameraPose final;
};

// Consensus in xyz and yaw; compare at the camera, not the world origin.
// A place may be visited again at a different height or looking backwards.
std::vector<int> Consensus(const std::vector<Constraint>& data) {
  std::vector<int> best;
  for (size_t i = 0; i < data.size(); i += 1 + data.size() / 80) {
    std::vector<int> inliers;
    for (size_t j = 0; j < data.size(); ++j) {
      const auto& c = data[j];
      const auto predicted = Compose(data[i].initial, c.local);
      const auto& observed = c.anchor->fix.map_from_camera;
      const double span =
          (c.local.translation - data[i].local.translation).norm();
      const double gate = .16 + std::min(.59, .025 * span);
      if ((predicted.translation - observed.translation).norm() < gate &&
          Eigen::AngleAxisd(predicted.rotation.transpose() * observed.rotation)
                  .angle() < .09)
        inliers.push_back(j);
    }
    if (inliers.size() > best.size()) best = std::move(inliers);
  }
  return best;
}

double Difference(const CameraPose& a, const CameraPose& b) {
  return (a.translation - b.translation).squaredNorm() +
         .5 * (a.rotation - b.rotation).squaredNorm();
}

struct Association {
  uint32_t old, fresh;
  int support;
};

// Repeated descriptor agreement from separate new exposures is necessary
// before changing any landmark ID. A coincident 3-D position is insufficient.
std::vector<Association> Links(const PlaceMap& base, const PlaceMap& fresh,
                               const std::function<void()>& checkpoint) {
  std::unordered_map<uint64_t, int> votes;
  for (const auto& v : fresh.places) {
    if (checkpoint) checkpoint();
    std::vector<std::pair<double, int>> candidates;
    for (int i = 0; i < static_cast<int>(base.places.size()); ++i) {
      const double d =
          Difference(base.places[i].map_from_camera, v.map_from_camera);
      if (d < 1.6) candidates.emplace_back(d, i);
    }
    const size_t limit = std::min<size_t>(3, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + limit,
                      candidates.end());
    std::unordered_set<uint64_t> seen;
    for (size_t j = 0; j < limit; ++j) {
      const auto& old = base.places[candidates[j].second];
      for (const auto& m : Match(v.descriptors, old.descriptors)) {
        const auto a = old.ids[m.trainIdx], b = v.ids[m.queryIdx];
        const double depth =
            (fresh.points[b] - v.map_from_camera.translation).norm();
        const double gate = .025 + std::min(.125, .017 * depth);
        if ((base.points[a] - fresh.points[b]).norm() > gate) continue;
        const uint64_t id = (static_cast<uint64_t>(a) << 32) | b;
        if (seen.insert(id).second) ++votes[id];
      }
    }
  }
  std::vector<Association> links;
  for (const auto& [key, n] : votes)
    if (n >= 2) links.push_back({uint32_t(key >> 32), uint32_t(key), n});
  std::sort(links.begin(), links.end(), [](const auto& a, const auto& b) {
    if (a.support != b.support) return a.support > b.support;
    if (a.fresh != b.fresh) return a.fresh < b.fresh;
    return a.old < b.old;
  });
  return links;
}

// Retire only comparable views after the one-to-one landmark assignment.
// A single descriptor match may propose a link, never erase a prior view.
// Sparse views cannot meet an 18-point floor even on exact replay. Require
// identical coverage and nearly identical viewpoint for those instead.
std::vector<bool> ReplacedViews(const PlaceMap& base, const PlaceMap& fresh,
                                const std::vector<int>& destination,
                                const std::function<void()>& checkpoint) {
  std::vector<std::tuple<double, size_t, size_t>> candidates;
  std::vector<int> row(base.points.size(), -1);
  const int metric = base.signature ? cv::NORM_L2SQR : cv::NORM_HAMMING;
  const double limit =
      base.signature ? kXfeatDistanceSquaredLimit : kOrbHammingLimit;
  for (size_t i = 0; i < fresh.places.size(); ++i) {
    if (checkpoint) checkpoint();
    const auto& v = fresh.places[i];
    for (size_t k = 0; k < v.ids.size(); ++k) {
      const int id = destination[v.ids[k]];
      if (id >= 0) row[id] = static_cast<int>(k);
    }
    for (size_t j = 0; j < base.places.size(); ++j) {
      const auto& old = base.places[j];
      const size_t n = old.ids.size();
      if (old.revision == 1 || 4 * v.ids.size() < 3 * n) continue;
      const double d = Difference(old.map_from_camera, v.map_from_camera);
      if (d >= (n < 18 ? .0025 : .075)) continue;
      const size_t required = n < 18 ? n : std::max<size_t>(18, (n + 4) / 5);
      size_t support = 0;
      for (size_t k = 0; k < n && support < required; ++k) {
        const int r = row[old.ids[k]];
        if (r >= 0 && cv::norm(old.descriptors.row(k), v.descriptors.row(r),
                               metric) < limit)
          ++support;
      }
      if (support == required) candidates.emplace_back(d, j, i);
    }
    for (const auto id : v.ids)
      if (destination[id] >= 0) row[destination[id]] = -1;
  }
  // A new camera centre may not displace several old baselines.
  std::sort(candidates.begin(), candidates.end());
  std::vector<bool> used(fresh.places.size()), replace(base.places.size());
  for (const auto& [d, old, current] : candidates) {
    if (used[current] || replace[old]) continue;
    used[current] = replace[old] = true;
  }
  return replace;
}

// Compact points orphaned by a retired view. The original map and all of
// its descriptor matrices remain immutable throughout the transaction.
bool Compact(PlaceMap& map) {
  std::vector<uint32_t> count(map.points.size()), remap(map.points.size());
  for (const auto& v : map.places)
    for (auto id : v.ids) ++count.at(id);
  size_t next = 0, rows = 0;
  for (size_t i = 0; i < count.size(); ++i)
    if (count[i] >= 2) {
      remap[i] = next;
      map.points[next++] = map.points[i];
    }
  map.points.resize(next);
  for (auto& v : map.places) {
    bool filter = false;
    for (auto id : v.ids)
      if (count[id] < 2) filter = true;
    if (filter) {
      cv::Mat keep;
      size_t n = 0;
      for (size_t i = 0; i < v.ids.size(); ++i) {
        if (count[v.ids[i]] < 2) continue;
        if (!v.pixels.empty()) v.pixels[n] = v.pixels[i];
        v.ids[n++] = v.ids[i];
        keep.push_back(v.descriptors.row(i));
      }
      v.ids.resize(n);
      if (!v.pixels.empty()) v.pixels.resize(n);
      v.descriptors = keep;
    }
    for (auto& id : v.ids) id = remap[id];
    rows += v.ids.size();
  }
  auto& all = map.places;
  all.erase(std::remove_if(all.begin(), all.end(),
                           [](const auto& p) { return p.ids.empty(); }),
            all.end());
  return rows <= kMaxRows && all.size() <= kMaxPlaces;
}
}  // namespace

bool MotionAudit::accepted() const {
  return pairs >= 2 && worst_block_error <= .20 && worst_baseline_ratio <= 1. &&
         std::abs(map_metres - odom_metres) <=
             .20 + .12 * std::max(map_metres, odom_metres);
}

MotionAudit AuditMotion(const std::vector<StereoFrame>& frames,
                        const std::vector<MotionSample>& odometry) {
  // Compare the same camera centre at the same exposures, including the
  // unexplored part before first lock. A rigid change of gauge is harmless.
  // This veto is deliberately coarse. These are correlated trajectories,
  // never two sets of independent metric constraints.
  MotionAudit result;
  size_t next = 0;
  std::optional<Vector3> previous;
  Vector3 last_odom = Vector3::Zero();
  // Path lengths can agree even if early expansion cancels late
  // compression, or if a flat road tilts. Compare displacement chords
  // over a sliding arc in the gravity frame. Independent yaw and origins
  // cancel. Keep only one checkpoint per 5 cm even during long stops.
  struct Checkpoint {
    double arc;
    Vector3 odom, map;
  };
  std::deque<Checkpoint> history;
  double arc = 0.;
  double local = 0., global = 0.;
  const auto check_block = [&] {
    const double error =
        std::abs(local - global) / (.25 + std::max(local, global));
    result.worst_block_error = std::max(result.worst_block_error, error);
    local = global = 0.;
  };
  for (const auto& f : frames) {
    if (f.status == "placeholder") continue;
    while (next < odometry.size() && odometry[next].stamp < f.timestamp) ++next;
    if (next == odometry.size()) break;
    if (odometry[next].stamp != f.timestamp) continue;
    const auto& p = odometry[next++].centre;
    const Vector3 centre = f.pose.Center();
    if (!p.allFinite() || !centre.allFinite()) return {};
    if (previous) {
      const double vi = (p - last_odom).norm(),
                   ba = (centre - *previous).norm();
      result.map_metres += ba;
      result.odom_metres += vi;
      arc += std::max(vi, ba);
      ++result.pairs;
      local += vi;
      global += ba;
      if (std::max(local, global) >= 5.) check_block();
    }
    // Keep at least the preceding sample for a single large discontinuity.
    while (history.size() > 1 && arc - history.front().arc > 20.)
      history.pop_front();
    if (!history.empty()) {
      const auto& start = history.front();
      const Vector3 v = p - start.odom, m = centre - start.map;
      const double error =
          std::hypot(v.head<2>().norm() - m.head<2>().norm(), v.z() - m.z());
      const double limit = .25 + .05 * (arc - start.arc);
      result.worst_baseline_metres =
          std::max(result.worst_baseline_metres, error);
      result.worst_baseline_ratio =
          std::max(result.worst_baseline_ratio, error / limit);
    }
    if (history.empty() || arc - history.back().arc >= .05)
      history.push_back({arc, p, centre});
    last_odom = p;
    previous = centre;
  }
  if (std::max(local, global) >= 1.) check_block();
  return result;
}

void VerificationQuality::Record(const CameraPose& expected,
                                 const std::optional<Fix>& observed,
                                 bool ambiguous) {
  ++tested;
  if (ambiguous) {
    ++conflicts;
    return;
  }
  if (!observed) return;
  const auto& pose = observed->map_from_camera;
  const double d = (pose.translation - expected.translation).norm();
  const double angle =
      Eigen::AngleAxisd(pose.rotation.transpose() * expected.rotation).angle();
  if (d < .15 && angle < .07) ++consistent;
  if (d > .50 || angle > .16) ++conflicts;
}

namespace {
// Local map drift around a long circuit need not be rigid. If we transfer
// motion from VI, require dense support, agreement of consecutive relative
// poses and metric path length, including on the return leg. Never bridge
// a reset, a scale jump or an unobserved section with this fallback.
bool CanTransfer(const std::vector<Constraint>& data,
                 const std::vector<int>& consensus) {
  if (consensus.size() < 12 || 10 * consensus.size() < 9 * data.size())
    return false;
  double final_length = 0., odom_length = 0.;
  const Constraint* previous = nullptr;
  for (const int i : consensus) {
    const auto& c = data[i];
    if ((c.local.rotation * c.final.rotation.transpose())(2, 2) <
        std::cos(.055))
      return false;
    if (previous) {
      if (c.anchor->stamp - previous->anchor->stamp > 2200000000LL)
        return false;
      const auto expected =
          Compose(GravityAlignment(previous->local, previous->final), c.final);
      const double step =
          (c.local.translation - previous->local.translation).norm();
      if ((expected.translation - c.local.translation).norm() >
              .10 + std::min(.20, .07 * step) ||
          Eigen::AngleAxisd(expected.rotation.transpose() * c.local.rotation)
                  .angle() > .055)
        return false;
      final_length +=
          (c.final.translation - previous->final.translation).norm();
      odom_length += step;
    }
    previous = &c;
  }
  return odom_length > 1. &&
         std::abs(final_length - odom_length) < .1 + .04 * odom_length;
}

bool PreferOdometry(const std::vector<Constraint>& data) {
  // Compare the two unfitted predictions of the same next camera centre.
  // An acceptable graph residual alone can hide a small scale bias in a
  // visual trajectory when the motion edges are much stiffer than the fixes.
  std::vector<double> visual, inertial;
  for (size_t i = 1; i < data.size(); ++i) {
    const auto& previous = *data[i - 1].anchor;
    const auto& current = *data[i].anchor;
    if (current.stamp - previous.stamp > 2200000000LL) continue;
    const auto error = [&](const CameraPose& a, const CameraPose& b) {
      const auto mo = GravityAlignment(previous.fix.map_from_camera, a);
      return (mo.Transform(b.translation) -
              current.fix.map_from_camera.translation)
          .norm();
    };
    visual.push_back(error(data[i - 1].final, data[i].final));
    inertial.push_back(
        error(previous.odom_from_camera, current.odom_from_camera));
  }
  if (visual.size() < 11) return false;
  const auto median = [](std::vector<double>& d) {
    const auto centre = d.begin() + d.size() / 2;
    std::nth_element(d.begin(), centre, d.end());
    return *centre;
  };
  return median(inertial) + .005 < .8 * median(visual);
}

std::optional<ViMapSolution> Solve(const std::vector<Constraint>& constraints,
                                   bool transfer,
                                   const std::function<void()>& checkpoint) {
  const auto consensus = Consensus(constraints);
  if (consensus.size() < 4 || 10 * consensus.size() < 7 * constraints.size() ||
      (transfer && !CanTransfer(constraints, consensus)))
    return {};
  const auto& first = constraints[consensus.front()];
  double span = 0.;
  std::unordered_set<int> references;
  for (int i : consensus) {
    const auto& c = constraints[i];
    const double local = (c.local.translation - first.local.translation).norm();
    const double prior = (c.anchor->fix.map_from_camera.translation -
                          first.anchor->fix.map_from_camera.translation)
                             .norm();
    span = std::max(span, local);
    if (std::abs(prior - local) > .17 + .04 * local) return {};
    references.insert(c.anchor->fix.reference);
  }
  // A stationary lock is usable online but does not justify a map update.
  if (span < .20 || references.size() < 2 ||
      constraints[consensus.back()].anchor->stamp - first.anchor->stamp <
          700000000)
    return {};

  // Node zero fixes the old metric gravity frame. All motion edges come
  // from the same trajectory. Never count VI and local BA as independent.
  std::vector<CameraPose> initial(1);
  std::vector<StereoPoseGraphEdge> edges;
  const Constraint* previous = nullptr;
  for (int i : consensus) {
    const auto& c = constraints[i];
    const int node = static_cast<int>(initial.size());
    initial.push_back(Inverse(Compose(first.initial, c.local)));
    const auto& fix = c.anchor->fix;
    const double uncertainty = std::max(fix.position_sigma, .005);
    edges.push_back({0, node, fix.map_from_camera, .018 + uncertainty,
                     .012 + uncertainty * .1, true});
    if (previous) {
      const auto motion = Compose(Inverse(previous->local), c.local);
      const double dt = (c.anchor->stamp - previous->anchor->stamp) * 1e-9;
      const double weight = std::sqrt(dt + motion.translation.norm());
      edges.push_back(
          {node - 1, node, motion, .004 * weight, .0015 * weight, false});
    }
    previous = &c;
  }
  const auto solution = OptimizeMetricPoseGraph(
      initial, edges, LoopModel::kGravity4DoF, 20, checkpoint);
  if (!solution.usable || solution.final_cost > solution.initial_cost + 1.e-7)
    return {};
  ViMapSolution result;
  size_t supported = 0;
  for (size_t i = 0; i < consensus.size(); ++i) {
    const auto& c = constraints[consensus[i]];
    const auto solved = Inverse(solution.poses[i + 1]);
    const auto& measured = c.anchor->fix.map_from_camera;
    if ((solved.translation - measured.translation).norm() < .12 &&
        std::abs(Yaw(solved.rotation * measured.rotation.transpose())) < .055)
      ++supported;
    result.knots.push_back(
        {c.anchor->stamp, GravityAlignment(solved, c.final)});
  }
  if (supported * 5 < result.knots.size() * 4) return {};
  return result;
}
}  // namespace

std::optional<ViMapSolution> Register(const std::vector<StereoFrame>& frames,
                                      const std::vector<Anchor>& anchors,
                                      const std::function<void()>& checkpoint,
                                      bool* used_odom) {
  if (used_odom) *used_odom = false;
  if (anchors.size() < 4) return {};
  std::unordered_map<int64_t, const StereoFrame*> lookup;
  for (const auto& f : frames) lookup[f.timestamp] = &f;
  std::vector<Constraint> constraints;
  for (const auto& a : anchors) {
    // Overlapping recovery windows share odometry and map points. Their
    // online estimates alone must not authorize extending the reference.
    if (a.fix.MultiExposure() || !a.fix.ConstrainsPosition()) continue;
    const auto it = lookup.find(a.stamp);
    if (it == lookup.end() || it->second->status == "placeholder" ||
        (!constraints.empty() && constraints.back().anchor->stamp >= a.stamp))
      return {};
    const auto local = Inverse(it->second->pose);
    constraints.push_back(
        {&a, local, GravityAlignment(a.fix.map_from_camera, local), local});
  }
  if (constraints.size() < 4) return {};
  const bool prefer_odom = PreferOdometry(constraints);
  for (const bool odom : {prefer_odom, !prefer_odom}) {
    if (odom && constraints.size() < 12) continue;
    for (auto& c : constraints) {
      c.local = odom ? c.anchor->odom_from_camera : c.final;
      c.initial = GravityAlignment(c.anchor->fix.map_from_camera, c.local);
    }
    if (auto solution = Solve(constraints, odom, checkpoint)) {
      if (used_odom) *used_odom = odom;
      return solution;
    }
  }
  return {};
}

std::optional<PlaceMap> Merge(const PlaceMap& base, const PlaceMap& fresh,
                              const std::function<void()>& checkpoint) {
  if (base.signature != fresh.signature ||
      base.retrieval_signature != fresh.retrieval_signature ||
      base.revision + 1 != fresh.revision)
    return {};
  const auto links = Links(base, fresh, checkpoint);
  std::vector<bool> used(base.points.size());
  std::vector<int> destination(fresh.points.size(), -1);
  size_t unique = 0;
  for (const auto& link : links) {
    if (used[link.old] || destination[link.fresh] != -1) continue;
    destination[link.fresh] = static_cast<int>(link.old);
    used[link.old] = true;
    ++unique;
  }
  if (unique < 24) return {};
  const auto replace = ReplacedViews(base, fresh, destination, checkpoint);
  PlaceMap result;
  result.signature = base.signature;
  result.retrieval_signature = base.retrieval_signature;
  result.revision = fresh.revision;
  result.points = base.points;
  for (size_t i = 0; i < base.places.size(); ++i)
    if (!replace[i]) result.places.push_back(base.places[i]);
  for (size_t i = 0; i < fresh.points.size(); ++i) {
    if (destination[i] >= 0) continue;
    destination[i] = static_cast<int>(result.points.size());
    result.points.push_back(fresh.points[i]);
  }
  for (const auto& v : fresh.places) {
    result.places.push_back(v);
    for (auto& id : result.places.back().ids) id = destination[id];
  }
  if (!Compact(result)) return {};
  return result;
}

}  // namespace keyframe::prior
