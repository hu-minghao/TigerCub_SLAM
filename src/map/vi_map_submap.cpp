#include "vi_map_submap.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "tiger_vslam/local_mapping_backend.h"

namespace keyframe::prior {
namespace {
constexpr int64_t kWindow = 5500000000LL;
constexpr size_t kHistory = 5;
constexpr size_t kSupport = 8;
constexpr double kMaxRange = 90.;
}  // namespace

SubmapSnapshot CaptureSubmap(LocalMapReadView map, int current, double scale,
                             const std::vector<int>& recent_queries,
                             int64_t segment_start) {
  SubmapSnapshot result;
  if (!(scale > 0.) || !std::isfinite(scale) || current < 0 ||
      size_t(current) >= map.frames.size())
    return result;
  const auto& pivot = map.frames[current];
  if (pivot.status != "tracking") return result;
  result.stamp = pivot.timestamp;
  if (recent_queries.empty()) return result;
  const auto add = [&](int id, bool extra) {
    if (id < 0 || id >= current) return false;
    const auto& f = map.frames[id];
    if (f.status != "tracking" || f.timestamp >= pivot.timestamp ||
        f.timestamp < segment_start || pivot.timestamp - f.timestamp > kWindow)
      return false;
    CameraPose cv = Compose(pivot.pose, Inverse(f.pose));
    cv.translation *= scale;
    if (extra &&
        std::any_of(
            result.views.begin(), result.views.end(), [&](const auto& old) {
              return old.keyframe &&
                     (old.current_from_view.translation - cv.translation)
                             .squaredNorm() < .045 * .045;
            }))
      return false;
    SubmapView view{f.timestamp, cv, {}, f.keyframe};
    const size_t cap = 600;
    view.measured.reserve(std::min(f.observations.size(), cap));
    for (const auto& o : f.observations) {
      if (view.measured.size() == cap) break;
      if (o.point < 0 || size_t(o.point) >= map.points.size()) continue;
      const auto& pt = map.points[o.point];
      if (pt.depth_information < .15 || o.weight < .2f) continue;
      const Vector3 p = scale * pivot.pose.Transform(pt.position);
      if (p.allFinite() && p.squaredNorm() < kMaxRange * kMaxRange)
        view.measured.push_back({o.point, o.pixel, p});
    }
    result.views.push_back(std::move(view));
    return true;
  };
  // Ordinary query exposures retain their own IDs and poses. Add real
  // keyframes on other baselines for independent local BA support.
  for (auto i = recent_queries.rbegin();
       i != recent_queries.rend() && result.views.size() < 8; ++i)
    add(*i, false);
  size_t probes = 0, added = 0;
  for (auto i = map.keyframes.rbegin();
       i != map.keyframes.rend() && probes < 48 && added < kSupport;
       ++i, ++probes) {
    if (*i < current && *i >= 0 &&
        pivot.timestamp - map.frames[*i].timestamp > kWindow)
      break;
    if (std::find(recent_queries.begin(), recent_queries.end(), *i) ==
            recent_queries.end() &&
        add(*i, true))
      ++added;
  }
  return result;
}

namespace {
using submap::Pair;
using submap::Problem;
using submap::Track;

Eigen::Vector2d Pixel(const cv::Point2f& p) { return {p.x, p.y}; }

struct Vote {
  int ref = -1;
  float best = 0;
  uint32_t views = 0;
  void Add(const SubmapHit& hit, int view) {
    if (hit.quality > best) {
      ref = hit.reference;
      best = hit.quality;
    }
    views |= 1u << view;
  }
};

bool Valid(const SubmapHit& h, const PlaceMap& map, const Features& f) {
  return h.query >= 0 && size_t(h.query) < f.pixels.size() &&
         h.landmark < map.points.size() && h.reference >= 0 &&
         size_t(h.reference) < map.places.size() && h.quality > 0.f &&
         std::isfinite(h.quality);
}

bool Consistent(const CameraModel& camera, const CameraPose& lv,
                const Vector3& local, const Eigen::Vector2d& uv) {
  Eigen::Vector2d prediction;
  return camera.project(lv.rotation.transpose() * (local - lv.translation),
                        prediction) &&
         (uv - prediction).squaredNorm() < 2.5 * 2.5;
}

double Parallax(const Problem& problem, const Track& track) {
  if (track.pixels.size() < 2) return 0.;
  Vector3 sum = Vector3::Zero();
  for (const auto& p : track.pixels) {
    const Vector3 d = track.point - problem.poses[p.view].translation;
    if (d.squaredNorm() < .12 * .12) return 0.;
    sum += d.normalized();
  }
  sum /= track.pixels.size();
  return std::sqrt(std::max(0., 1. - sum.squaredNorm()));
}

// Build current 3D tracks before using any historical position or pose.
// Track identity is established in the live map or by independent matching
// and triangulation between live images, never by a putative old point ID.
Problem Build(const CameraModel& camera, const PlaceMap& map,
              const CameraPose& oc, const std::vector<SubmapProbe>& history,
              const SubmapSnapshot& snapshot, SubmapStats& stats,
              TemporalMatches& matches) {
  Problem problem;
  std::vector<MappingView> views;
  std::vector<const SubmapProbe*> train;
  const CameraPose lc{oc.rotation, Vector3::Zero()};
  double baseline = 0.;
  for (const auto& probe : history) {
    const auto it =
        std::find_if(snapshot.views.begin(), snapshot.views.end(),
                     [&](const auto& f) { return f.stamp == probe.stamp; });
    if (it == snapshot.views.end()) continue;
    const auto lv = Compose(lc, it->current_from_view);
    const auto delta = probe.odom_from_camera.translation - oc.translation;
    if ((lv.translation - delta).norm() > .10 + .09 * delta.norm() ||
        (probe.odom_from_camera.rotation - lv.rotation).norm() > .09)
      continue;
    baseline = std::max(baseline, delta.norm());
    auto points = it->measured;
    for (auto& p : points) p.position = lc.Transform(p.position);
    views.push_back({it->stamp, lv, probe.features, std::move(points)});
    problem.poses.push_back(lv);
    train.push_back(&probe);
  }
  stats.views = int(views.size());
  if (views.size() < 3 || baseline < .25) {
    stats.status = "motion";
    return {};
  }
  // Support frames never provide global appearance votes. They add
  // measured pixels of the *same* landmark on different local baselines.
  using Support = std::vector<submap::Pixel>;
  std::unordered_map<int, Support> observed;
  for (const auto& view : snapshot.views) {
    int index = -1;
    for (size_t i = 0; i < views.size(); ++i)
      if (views[i].stamp == view.stamp) index = int(i);
    if (index < 0) {
      if (!view.keyframe) continue;
      index = int(problem.poses.size());
      problem.poses.push_back(Compose(lc, view.current_from_view));
    }
    for (const auto& p : view.measured) {
      auto& support = observed[p.id];
      if (!support.empty() && support.back().view == index) continue;
      const auto uv = Pixel(p.pixel);
      if (Consistent(camera, problem.poses[index], lc.Transform(p.position),
                     uv))
        support.push_back({index, uv});
    }
  }
  std::vector<std::vector<std::vector<const SubmapHit*>>> lookup(views.size());
  for (size_t i = 0; i < views.size(); ++i) {
    lookup[i].resize(train[i]->features.pixels.size());
    for (const auto& m : train[i]->hits) {
      if (!Valid(m, map, train[i]->features)) continue;
      lookup[i][m.query].push_back(&m);
      problem.candidates.push_back(
          {{int(i), Pixel(views[i].features.pixels[m.query]), m.query}, m});
    }
  }
  std::unordered_set<int> used;
  for (const auto& source : TriangulatedTracks(camera, views, matches)) {
    Track track{source.point, {}, 0., false};
    std::map<uint32_t, Vote> votes;
    if (source.local_id >= 0) {
      const auto& measurements = observed[source.local_id];
      if (measurements.size() >= 2) {
        if (!used.insert(source.local_id).second) continue;
        track.mature = true;
        track.pixels = measurements;
      }
    }
    for (const auto& [i, row] : source.rows) {
      const auto uv = Pixel(views[i].features.pixels[row]);
      auto previous = std::find_if(track.pixels.begin(), track.pixels.end(),
                                   [&](const auto& p) { return p.view == i; });
      if (previous == track.pixels.end())
        track.pixels.push_back({i, uv, row});
      else
        previous->feature = row;
      for (const auto* h : lookup[i][row]) votes[h->landmark].Add(*h, i);
    }
    if (votes.empty()) continue;
    track.parallax = Parallax(problem, track);
    if (track.parallax < .010 || track.pixels.size() < 3) continue;
    const int id = int(problem.tracks.size());
    for (const auto& [landmark, v] : votes) {
      const double n = std::bitset<32>(v.views).count();
      const double quality = v.best * std::sqrt(n) *
                             std::min(1., track.parallax / .035) *
                             (track.mature ? 1.1 : 1.);
      problem.pairs.push_back({id, landmark, v.ref, quality, v.views});
    }
    stats.mature += track.mature;
    problem.tracks.push_back(std::move(track));
  }
  stats.tracks = int(problem.tracks.size());
  stats.pairs = int(problem.pairs.size());
  stats.status = "tracks";
  return problem;
}

// Every coordinate here is measured in the latest exposure, which has not
// participated in either the 3D consensus or the bundle adjustment.
std::optional<Fix> Holdout(const CameraModel& camera, const PlaceMap& map,
                           const CameraPose& oc, const Features& features,
                           const std::vector<SubmapHit>& hits,
                           const submap::Alignment& alignment,
                           SubmapStats& stats) {
  Fix fix;
  fix.submap = true;
  fix.map_from_camera = {alignment.pose.rotation * oc.rotation,
                         alignment.pose.translation};
  fix.position_sigma = alignment.sigma;
  fix.tilt_rad = alignment.tilt;
  const auto cm = Inverse(fix.map_from_camera);
  std::bitset<16> cells;
  std::bitset<4> columns;
  std::unordered_set<int> query;
  std::unordered_set<uint32_t> landmarks;
  std::vector<double> residuals;
  std::map<int, int> votes;
  int leading = 0;
  for (const auto& m : hits) {
    if (!Valid(m, map, features) || query.count(m.query) ||
        landmarks.count(m.landmark))
      continue;
    const auto& point = map.points[m.landmark];
    const auto uv = Pixel(features.pixels[m.query]);
    Eigen::Vector2d predicted;
    Vector3 ray;
    if (!camera.project(cm.Transform(point), predicted) ||
        !camera.unproject(uv, ray))
      continue;
    const double d = (predicted - uv).norm();
    if (!(d <= 3.)) continue;
    const int x = std::clamp(int(4 * uv.x() / camera.width()), 0, 3);
    const int y = std::clamp(int(4 * uv.y() / camera.height()), 0, 3);
    cells.set(4 * y + x);
    columns.set(x);
    query.insert(m.query);
    landmarks.insert(m.landmark);
    residuals.push_back(d);
    if (++votes[m.reference] > leading) {
      fix.reference = m.reference;
      leading = votes[m.reference];
    }
    if (fix.pixels.size() < 96)
      fix.pixels.push_back(
          {point, uv, oc.rotation * ray.normalized(), m.landmark, m.reference});
  }
  fix.inliers = int(residuals.size());
  fix.cells = int(cells.count());
  stats.held_out = std::max(fix.inliers, stats.held_out);
  if (fix.inliers < 8 || fix.cells < 4 || columns.count() < 2) return {};
  auto middle = residuals.begin() + residuals.size() / 2;
  std::nth_element(residuals.begin(), middle, residuals.end());
  fix.median_px = *middle;
  if (!(fix.median_px <= 1.75)) return {};
  return fix;
}

void Attempt(const CameraModel& camera, const PlaceMap& map,
             const CameraPose& oc, const std::vector<SubmapProbe>& history,
             const SubmapSnapshot& snapshot, const Features& features,
             const std::vector<SubmapHit>& hits, TemporalMatches& matches,
             Verification& v) {
  auto& log = v.l3;
  log.attempted = true;
  auto local = Build(camera, map, oc, history, snapshot, log, matches);
  if (local.tracks.size() < 12) return;
  log.status = "consensus";
  const auto candidates = submap::Consensus(local, map, camera);
  std::optional<Fix> selected;
  std::vector<CameraPose> hypotheses;
  // Keep diagnostics for a single hypothesis. Combining the best counts
  // of unrelated rivals would make a failure difficult to reproduce.
  const auto initial = log;
  bool reached_holdout = false;
  for (auto solution : candidates) {
    auto trial = initial;
    trial.inliers = int(solution.inliers.size());
    trial.status = "adjustment";
    if (!submap::Adjust(local, map, camera, solution, trial)) {
      if (!reached_holdout &&
          (!log.inliers || trial.bundle_points > log.bundle_points))
        log = trial;
      continue;
    }
    hypotheses.push_back(
        {solution.pose.rotation * oc.rotation, solution.pose.translation});
    trial.status = "holdout";
    auto hit = Holdout(camera, map, oc, features, hits, solution, trial);
    if (!selected && (!reached_holdout || trial.held_out > log.held_out))
      log = trial;
    reached_holdout = true;
    if (!hit || (selected && selected->inliers >= hit->inliers)) continue;
    log = trial;
    selected = std::move(hit);
  }
  if (!selected) return;
  // A failed retrieval on the newest image is not negative evidence for
  // another well-constrained 3D fit. Remember both hypotheses and require
  // independent full-image evidence to distinguish the places.
  const auto& a = selected->map_from_camera;
  for (const auto& b : hypotheses) {
    if ((a.translation - b.translation).norm() <= .30 &&
        std::abs(Yaw(a.rotation * b.rotation.transpose())) <= .09)
      continue;
    if (!v.alternatives)
      v.alternatives.emplace(a, b);
    else
      v.additional_rival = true;
    v.ambiguous = true;
  }
  if (v.ambiguous) {
    log.status = "ambiguous";
    return;
  }
  log.status = "verified";
  v.fix = std::move(selected);
}
}  // namespace

void SubmapRecovery::Resolve(const CameraModel& camera, const PlaceMap& map,
                             uint64_t segment, int64_t stamp,
                             const CameraPose& oc, const Features& features,
                             std::vector<SubmapHit> hits,
                             const SubmapSnapshot* snapshot,
                             Verification& result) {
  const auto reset = [&] {
    matches_.clear();
    history_.clear();
  };
  if (segment != segment_ ||
      (!history_.empty() && (stamp <= history_.back().stamp ||
                             stamp - history_.back().stamp > 1500000000LL)))
    reset();
  segment_ = segment;
  // Lower tiers always take precedence. An explicit disagreement must
  // survive, even when one side has a far denser submap.
  if (!snapshot || snapshot->stamp != stamp || result.ambiguous ||
      result.projected || result.awaiting_unique) {
    reset();
    return;
  }
  if (!history_.empty() && stamp - history_.back().stamp < 200000000LL) return;
  while (!history_.empty() && stamp - history_.front().stamp > kWindow)
    history_.erase(history_.begin());
  result.l3.status = result.fix ? "standby" : "collecting";
  if (!result.fix && history_.size() >= 3 && hits.size() >= 8) {
    const auto start = std::chrono::steady_clock::now();
    Attempt(camera, map, oc, history_, *snapshot, features, hits, matches_,
            result);
    result.l3.ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  }
  if (result.ambiguous) {
    reset();
    return;
  }
  if (history_.size() >= kHistory) history_.erase(history_.begin());
  if (!features.descriptors.empty())
    history_.push_back({stamp, oc, features, std::move(hits)});
}
}  // namespace keyframe::prior
