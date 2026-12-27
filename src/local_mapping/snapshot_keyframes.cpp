#include "snapshot_keyframes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <unordered_map>

namespace keyframe {
bool VisualHistoryFrame(LocalMapReadView map, const LocalMapToken& token,
                        int id) {
  if (id < 0 || id > token.reference_frame ||
      static_cast<size_t>(id) >= map.frames.size())
    return false;
  const auto& f = map.frames[id];
  return f.id == id && f.keyframe && f.timestamp >= 0 &&
         f.timestamp <= token.reference_timestamp && f.status != "imu_bridge" &&
         f.status != "imu_supported" && !f.observations.empty() &&
         f.pose.rotation.allFinite() && f.pose.translation.allFinite();
}

namespace {
// A large archive may supply candidates, but it must never turn one tracking
// snapshot into a map-wide pixel scan. Only IDs and poses are used to
// shortlist.
constexpr size_t kPoseSamples = 1024;
constexpr size_t kCandidates = 192;
constexpr size_t kMeasurements = 64;
constexpr int kMinShared = 6;
constexpr double kParallax = .01;

bool Eligible(const SnapshotKeyframeQuery& q, int id) {
  return VisualHistoryFrame(q.map, q.token, id) && !q.fixed_ids.count(id) &&
         (!q.retired || static_cast<size_t>(id) >= q.retired->size() ||
          !(*q.retired)[id]);
}

// Use bounded postings only for nomination. Final scores always come from the
// live, canonical measurements at this revision, including merged landmarks.
std::vector<int> Nominations(const SnapshotKeyframeQuery& q) {
  if (!q.index) return {};
  std::unordered_map<int, int> votes;
  std::unordered_set<int> seen;
  const auto& view = q.fixed[q.token.reference_frame > 0 ? 1 : 0];
  const size_t n = std::min(kMeasurements, view.observations.size());
  for (size_t i = 0; i < n; ++i) {
    const int id =
        q.canonical(view.observations[i * view.observations.size() / n].point);
    if (id < 0 || q.observed_from(id) < 0 || !seen.insert(id).second) continue;
    const auto observers = q.index->BoundedRawObservers(id, 256);
    if (!observers) continue;
    for (int frame : *observers)
      if (Eligible(q, frame)) ++votes[frame];
  }
  std::vector<int> ids;
  for (const auto& [id, count] : votes)
    if (count >= 2) ids.push_back(id);
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return votes.at(a) != votes.at(b) ? votes.at(a) > votes.at(b) : a > b;
  });
  if (ids.size() > 32) ids.resize(32);
  return ids;
}

std::vector<int> Candidates(const SnapshotKeyframeQuery& q) {
  const auto& keys = q.map.keyframes;
  std::vector<int> ids;
  ids.reserve(std::min(keys.size(), kCandidates));
  std::unordered_set<int> seen;
  seen.reserve(ids.capacity());
  const size_t recent =
      keys.size() <= kCandidates ? keys.size() : kCandidates / 2;
  for (size_t i = 0; i < recent; ++i) {
    const int id = keys[keys.size() - 1 - i];
    if (Eligible(q, id) && seen.insert(id).second) ids.push_back(id);
  }
  if (keys.size() <= recent) return ids;

  auto offer = [&](int id) {
    if (ids.size() < kCandidates && seen.insert(id).second) ids.push_back(id);
  };
  for (int id : Nominations(q)) offer(id);
  // Reserve samples throughout the trajectory, including the first views.
  // Group adjacent keyframes so a revisit can supply actual two-view support.
  const auto& pose = q.map.frames[q.token.reference_frame].pose;
  const auto center = pose.Center();
  const size_t history = keys.size() - recent;
  const size_t samples = std::min(history, kPoseSamples);
  // Keep the most separated sample in each stretch as well. This survives
  // a long stop even when every posting exceeds the lookup budget.
  const size_t stride = (samples + 15) / 16;
  std::array<std::pair<double, int>, 16> extremes{};
  Vector3 origin = center;
  std::vector<std::pair<double, int>> nearby;
  nearby.reserve(samples);
  for (size_t i = 0; i < samples; ++i) {
    const size_t j = i * history / samples;
    const int id = keys[j];
    if (!Eligible(q, id)) continue;
    const auto& candidate = q.map.frames[id].pose;
    if (i % stride == 0) {
      origin = candidate.Center();
      offer(id);
      if (j + 1 < history && Eligible(q, keys[j + 1])) offer(keys[j + 1]);
    }
    auto& extreme = extremes[i / stride];
    const double distance2 = (candidate.Center() - origin).squaredNorm();
    if (distance2 > extreme.first) extreme = {distance2, id};
    const double cosine = candidate.rotation.row(2).dot(pose.rotation.row(2));
    nearby.emplace_back(
        (candidate.Center() - center).squaredNorm() * (2. - cosine), id);
  }
  for (const auto& [distance, id] : extremes)
    if (distance > 0) offer(id);
  std::sort(nearby.begin(), nearby.end());
  for (const auto& entry : nearby) {
    if (ids.size() == kCandidates) break;
    offer(entry.second);
  }
  return ids;
}

struct Candidate {
  int id;
  Vector3 center;
  double nearest2;
  int shared = 0, direct = 0, parallax_support = 0;
  double parallax_sum = 0, inverse_range_sum = 0;
  // For a disconnected region, retain IDs of measured points that actually
  // project into the current view. No projected pixel is an observation.
  std::vector<int> visible = {};
  double Separation() const {
    return std::sqrt(nearest2) * inverse_range_sum / std::max(1, shared);
  }
};

bool Overlaps(const ImageGeometry& geometry, const CameraPose& pose,
              const CameraPose& reference, const Vector3& x,
              const cv::Point2f& measured) {
  Eigen::Vector2d pixel;
  const auto& camera = geometry.workingModel();
  if (!camera.project(reference.Transform(x), pixel) ||
      !(pixel.x() >= 0 && pixel.x() < geometry.width() && pixel.y() >= 0 &&
        pixel.y() < geometry.height()))
    return false;
  return camera.project(pose.Transform(x), pixel) &&
         (pixel - Eigen::Vector2d(measured.x, measured.y)).squaredNorm() <= 4.;
}

Candidate Score(const SnapshotKeyframeQuery& q, int id,
                SnapshotStatistics& stats) {
  const auto& f = q.map.frames[id];
  const auto& reference = q.map.frames[q.token.reference_frame].pose;
  Candidate c{id, f.pose.Center(), 0.};
  const auto delta = (c.center - reference.Center()).squaredNorm();
  c.nearest2 = delta;
  for (const auto& anchor : q.fixed)
    c.nearest2 =
        std::min(c.nearest2, (c.center - anchor.pose.Center()).squaredNorm());

  const size_t n = std::min({kMeasurements, f.observations.size(),
                             static_cast<size_t>(q.budget.max_observations)});
  ++stats.candidate_frames;
  stats.candidate_observations += n;
  std::array<int, kMeasurements> common;
  for (size_t i = 0; i < n; ++i) {
    const auto& o = f.observations[i * f.observations.size() / n];
    // The owner validates bindings at installation and again on copy. Do
    // not touch a separate heap object per rejected historical sample.
    if (!q.index && (!o.binding || o.binding->frame != id ||
                     o.binding->timestamp != f.timestamp ||
                     o.binding->session != q.token.session))
      continue;
    const int point = q.canonical(o.point);
    if (point < 0) continue;
    const int from = q.observed_from(point);
    if (from < 0 && (!q.allow_revisits || q.available_points < kMinShared))
      continue;
    const auto& x = q.map.points[point].position;
    const Vector3 ray = x - c.center;
    const double range2 = ray.squaredNorm();
    if (!(range2 > 0) || !std::isfinite(range2)) continue;
    if (from < 0) {
      // Scale-free range gate and an actual camera-domain visibility check.
      if (delta <= .16 * range2 &&
          Overlaps(q.geometry.left(), f.pose, reference, x, o.pixel))
        c.visible.push_back(point);
      continue;
    }
    const auto end = common.begin() + c.shared;
    if (std::find(common.begin(), end, point) != end) continue;
    const Vector3 other = x - q.map.frames[from].pose.Center();
    const double d = range2 * other.squaredNorm();
    if (!(d > 0) || !std::isfinite(d)) continue;
    const double parallax = std::sqrt(ray.cross(other).squaredNorm() / d);
    common[c.shared++] = point;
    c.direct += from >= q.token.reference_frame - 1;
    c.parallax_support += parallax >= kParallax;
    c.parallax_sum += std::min(.12, parallax);
    c.inverse_range_sum += 1. / std::sqrt(range2);
  }
  std::sort(c.visible.begin(), c.visible.end());
  c.visible.erase(std::unique(c.visible.begin(), c.visible.end()),
                  c.visible.end());
  return c;
}

// Intersect distinct point IDs, not raw feature multiplicity. Both historical
// views must see the same points with triangulation leverage in this revision.
int PairSupport(const Candidate& a, const Candidate& b, LocalMapReadView map) {
  size_t i = 0, j = 0;
  int count = 0;
  while (i < a.visible.size() && j < b.visible.size()) {
    if (a.visible[i] < b.visible[j]) {
      ++i;
    } else if (a.visible[i] > b.visible[j]) {
      ++j;
    } else {
      const auto& x = map.points[a.visible[i]].position;
      const Vector3 first = x - a.center;
      const Vector3 second = x - b.center;
      if (first.cross(second).squaredNorm() >=
          kParallax * kParallax * first.squaredNorm() * second.squaredNorm())
        ++count;
      ++i;
      ++j;
    }
  }
  return count;
}

void AddRevisits(const std::vector<Candidate>& candidates, LocalMapReadView map,
                 size_t capacity, std::vector<int>& selected) {
  if (capacity < 2) return;
  struct Pair {
    int support;
    int first, last;
  };
  std::vector<Pair> pairs;
  std::vector<const Candidate*> views;
  for (const auto& c : candidates)
    if (c.id >= 0 && c.visible.size() >= kMinShared) views.push_back(&c);
  std::sort(views.begin(), views.end(),
            [](auto a, auto b) { return a->id < b->id; });
  // Search short, connected pairs inside each historical visit. Avoid a
  // quadratic all-pairs pass and never admit an isolated spatial neighbour.
  for (size_t i = 0; i < views.size(); ++i)
    for (size_t j = i + 1; j < std::min(i + 5, views.size()); ++j) {
      const auto& a = *views[i];
      const auto& b = *views[j];
      const int support = PairSupport(a, b, map);
      if (support >= kMinShared) pairs.push_back({support, a.id, b.id});
    }
  std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
    return std::tie(a.support, a.last, a.first) >
           std::tie(b.support, b.last, b.first);
  });
  std::unordered_set<int> used;
  for (const auto& pair : pairs) {
    if (used.count(pair.first) || used.count(pair.last)) continue;
    used.insert(pair.first);
    used.insert(pair.last);
    selected.push_back(pair.last);
    selected.push_back(pair.first);
    if (used.size() + 2 > capacity) break;
  }
}
}  // namespace

std::vector<int> RankSnapshotKeyframes(const SnapshotKeyframeQuery& q,
                                       SnapshotStatistics& stats) {
  const size_t slots =
      static_cast<size_t>(q.budget.max_frames) - q.fixed.size();
  const auto fixed_keys = std::count_if(
      q.fixed.begin(), q.fixed.end(), [](const auto& f) { return f.keyframe; });
  if (q.map.keyframes.size() <= slots + fixed_keys) return {};

  const auto ids = Candidates(q);
  std::vector<Candidate> candidates;
  candidates.reserve(ids.size());
  for (int id : ids) candidates.push_back(Score(q, id, stats));

  std::vector<int> selected;
  selected.reserve(std::min(slots, ids.size()));
  // Start with high-parallax views. Recompute the distance to the closest
  // selected camera after every pick, so a cluster cannot consume this quota.
  const auto choose = [&](bool baseline, size_t limit) {
    while (selected.size() < limit) {
      Candidate* best = nullptr;
      double best_score = -1;
      for (auto& c : candidates) {
        if (c.id < 0 || c.shared < kMinShared) continue;
        const double separation = c.Separation();
        if (baseline && (c.parallax_support < kMinShared || separation < .005))
          continue;
        const double overlap = c.shared + c.direct;
        const double score = baseline
                                 ? c.parallax_sum * (overlap / c.shared) *
                                       std::min(separation, .1)
                                 : overlap * (1. + std::min(separation, .1));
        if (!best || score > best_score ||
            (score == best_score && c.id > best->id)) {
          best = &c;
          best_score = score;
        }
      }
      if (!best) break;
      selected.push_back(best->id);
      best->id = -1;
      for (auto& c : candidates)
        c.nearest2 =
            std::min(c.nearest2, (c.center - best->center).squaredNorm());
    }
  };
  // The usual 42 free slots admit 12 diverse baselines, 16 more covisible
  // views, up to five pairs from a revisit and chronological reserve. Unused
  // baseline slots are available to covisibility, then recency.
  choose(true, std::min(slots, std::max<size_t>(2, slots * 2 / 7)));
  stats.baseline_frames = selected.size();
  choose(false, std::max<size_t>(1, slots * 2 / 3));
  stats.covisible_frames = selected.size() - stats.baseline_frames;
  if (q.allow_revisits)
    AddRevisits(
        candidates, q.map,
        std::min({slots - selected.size(), std::max<size_t>(2, slots / 4),
                  2 * (q.available_points / kMinShared)}),
        selected);
  stats.spatial_frames =
      selected.size() - stats.baseline_frames - stats.covisible_frames;
  // Compare membership with the chronological fill on this same revision.
  // Merely reordering hosts inside the old window is not an extra view.
  // A tail full of retired/bridged views may never fill the slots. Compare
  // the actual IDs even in that case instead of assuming a time cutoff.
  std::unordered_set<int> outside(selected.begin(), selected.end());
  size_t needed = slots;
  for (size_t i = 0;
       !outside.empty() && needed &&
       i < std::min(q.map.keyframes.size(), 4 * size_t(q.budget.max_frames));
       ++i) {
    const int id = q.map.keyframes[q.map.keyframes.size() - 1 - i];
    if (!Eligible(q, id)) continue;
    --needed;
    outside.erase(id);
  }
  stats.outside_recent = outside.size();
  for (int id : outside) {
    const auto age = q.token.reference_timestamp - q.map.frames[id].timestamp;
    stats.oldest_outside_s = std::max(stats.oldest_outside_s, age * 1e-9);
  }
  return selected;
}
}  // namespace keyframe
