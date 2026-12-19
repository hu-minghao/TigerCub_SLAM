#include "tiger_vslam/landmark_quality_report.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
namespace {
void Checkpoint(const std::function<void()>& checkpoint, size_t item) {
  if (checkpoint && item % 64 == 0) checkpoint();
}
void Observe(LandmarkSupport& support, const StereoFrame& frame) {
  if (support.last_frame == frame.id) return;
  if (!support.frames++) support.first_frame = frame.id;
  support.last_frame = frame.id;
  if (frame.keyframe) {
    if (!support.keyframes++) support.first_keyframe = frame.id;
    support.last_keyframe = frame.id;
  }
}
size_t Bin(const LandmarkQuality& q) {
  if (!q.available() || !std::isfinite(q.relative_sigma)) return 6;
  constexpr double edges[] = {.05, .1, .25, .5, 1};
  for (size_t i = 0; i < 5; ++i)
    if (q.relative_sigma < edges[i]) return i;
  return 5;
}
std::string Hint(size_t id, const LandmarkQualityRow& row) {
  if (static_cast<int>(id) != row.canonical) return "alias";
  if (!row.merged.frames) return "unobserved";
  if (!row.merged.keyframes) return "unsupported";
  return row.merged.keyframes == 1 ? "candidate" : "confirmed";
}
// Resolve a functional graph in linear time, with self edges as roots.
void Normalize(std::vector<int>& links, const std::function<void()>& checkpoint,
               size_t& payload, size_t& capacity) {
  std::vector<unsigned char> state(links.size());
  std::vector<int> path;
  size_t maximum_path = 0;
  for (size_t start = 0; start < links.size(); ++start) {
    Checkpoint(checkpoint, start);
    if (state[start] == 2) continue;
    int node = static_cast<int>(start);
    path.clear();
    while (state[node] == 0) {
      Checkpoint(checkpoint, path.size());
      state[node] = 1;
      path.push_back(node);
      maximum_path = std::max(maximum_path, path.size());
      const int next = links[node];
      if (next == node) break;
      node = next;
    }
    if (state[node] == 1 && links[node] != node)
      throw std::invalid_argument("Landmark resolver cycle");
    const int root = links[node];
    size_t installed = 0;
    for (int member : path) {
      Checkpoint(checkpoint, installed++);
      links[member] = root;
      state[member] = 2;
    }
  }
  payload += state.size() * sizeof(unsigned char) + maximum_path * sizeof(int);
  capacity +=
      state.capacity() * sizeof(unsigned char) + path.capacity() * sizeof(int);
}
}  // namespace
LandmarkQualityReport BuildLandmarkQualityReport(
    const LandmarkOriginSnapshot& origins,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const StereoFactorFactory& factory,
    const std::function<int(int)>& canonicalize,
    const std::function<void()>& checkpoint, int active_window_start) {
  const auto started = std::chrono::steady_clock::now();
  if (origins.origins.size() != points.size() ||
      points.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("Landmark origin/point slot mismatch");
  LandmarkQualityReport report;
  report.rows.resize(points.size());
  std::vector<int> canonical(points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    Checkpoint(checkpoint, i);
    canonical[i] =
        canonicalize ? canonicalize(static_cast<int>(i)) : static_cast<int>(i);
    if (canonical[i] < 0 || static_cast<size_t>(canonical[i]) >= points.size())
      throw std::invalid_argument("Landmark resolver out of range");
  }
  Normalize(canonical, checkpoint, report.temporary_payload_bytes,
            report.temporary_capacity_bytes);
  for (size_t i = 0; i < points.size(); ++i) {
    Checkpoint(checkpoint, i);
    report.rows[i].canonical = canonical[i];
  }
  std::vector<int> newest_group_birth(points.size(), -1);
  for (size_t i = 0; i < points.size(); ++i) {
    Checkpoint(checkpoint, i);
    auto& latest = newest_group_birth[canonical[i]];
    latest = std::max(latest, origins.origins[i].birth_keyframe);
  }
  int previous_frame = -1;
  for (const auto& frame : frames) {
    if (checkpoint) checkpoint();
    if (frame.id <= previous_frame)
      throw std::invalid_argument(
          "Landmark report requires increasing frame IDs");
    previous_frame = frame.id;
    ++report.scanned_frames;
    for (const auto& observation : frame.observations) {
      Checkpoint(checkpoint, report.scanned_observations++);
      if (observation.point < 0 ||
          static_cast<size_t>(observation.point) >= points.size())
        throw std::invalid_argument("Landmark observation out of range");
      auto& raw = report.rows[observation.point];
      auto& group = report.rows[raw.canonical];
      Observe(raw.raw, frame);
      Observe(group.merged, frame);
      if (!frame.keyframe || group.reference_frame >= 0) continue;
      Checkpoint(checkpoint, report.reference_evaluations++);
      const auto quality = EvaluateLandmarkQuality(
          factory, observation,
          frame.pose.Transform(points[raw.canonical].position));
      if (quality.available()) {
        if (quality.inlier) {
          group.current = quality;
          group.reference_frame = frame.id;
        } else {
          group.current.reason = LandmarkQualityReason::kNoInlierReference;
        }
      } else if (group.current.reason == LandmarkQualityReason::kNoReference) {
        group.current = quality;
      }
    }
  }
  for (size_t i = 0; i < points.size(); ++i) {
    Checkpoint(checkpoint, i);
    auto& row = report.rows[i];
    const auto& origin = origins.origins[i];
    row.birth.reason = LandmarkQualityReason::kUnknownBirth;
    if (origin.cross_keyframe) {
      const auto& birth = *origin.cross_keyframe;
      row.birth.reason = LandmarkQualityReason::kAvailable;
      row.birth.dof = 4;
      const Vector3 position(origin.point_left[0], origin.point_left[1],
                             origin.point_left[2]);
      row.birth.distance = factory.kind() == StereoFactorKind::kModelPixel
                               ? position.norm()
                               : position.z();
      // The estimator reports relative uncertainty in Euclidean ray range.
      // Its relative value is invariant to scaling by this fixed ray's z.
      row.birth.relative_sigma = birth.relative_sigma;
      row.birth.sigma = row.birth.distance * birth.relative_sigma;
      row.birth.parallax_radians = birth.parallax_radians;
      row.birth.inlier = true;
      row.birth.weak_depth = birth.relative_sigma >= kWeakDepthRelativeSigma;
    } else if (origin.source != LandmarkSource::kArchiveUnknown) {
      Checkpoint(checkpoint, report.birth_evaluations++);
      row.birth = EvaluateLandmarkQuality(
          factory, origin.measurement,
          Vector3(origin.point_left[0], origin.point_left[1],
                  origin.point_left[2]));
    }
    ++report.sources[LandmarkSourceName(origin.source)];
    ++report.birth_reasons[LandmarkQualityReasonName(row.birth.reason)];
    ++report.birth_histogram[Bin(row.birth)];
    report.birth_weak_depth += row.birth.weak_depth;
    if (static_cast<int>(i) == row.canonical) {
      ++report.canonical_points;
      row.group_support_state =
          ClassifyLandmarkSupport(row.merged.keyframes, newest_group_birth[i],
                                  row.merged.last_frame, active_window_start);
      ++report.group_support_states[LandmarkStateName(row.group_support_state)];
      ++report.current_reasons[LandmarkQualityReasonName(row.current.reason)];
      ++report.current_histogram[Bin(row.current)];
      report.current_weak_depth += row.current.weak_depth;
    }
  }
  for (size_t i = 0; i < points.size(); ++i) {
    Checkpoint(checkpoint, i);
    auto& row = report.rows[i];
    const auto& group = report.rows[row.canonical];
    row.merged = group.merged;
    row.group_support_state = group.group_support_state;
    row.current = group.current;
    row.reference_frame = group.reference_frame;
    row.hint = Hint(i, row);
    ++report.hints[row.hint];
  }
  report.temporary_payload_bytes +=
      report.rows.size() * sizeof(LandmarkQualityRow) +
      (canonical.size() + newest_group_birth.size()) * sizeof(int);
  report.temporary_capacity_bytes +=
      report.rows.capacity() * sizeof(LandmarkQualityRow) +
      (canonical.capacity() + newest_group_birth.capacity()) * sizeof(int);
  report.diagnostics_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
  return report;
}
}  // namespace keyframe
