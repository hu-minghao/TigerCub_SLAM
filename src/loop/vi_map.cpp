#include "tiger_vslam/vi_map.h"

#include <algorithm>
#include <stdexcept>

namespace keyframe {

CameraPose ViMapSolution::Apply(int64_t timestamp, const CameraPose& raw) const {
  if (knots.empty()) return raw;
  const auto it = std::lower_bound(knots.begin(), knots.end(), timestamp,
      [](const Knot& k, int64_t t) { return k.timestamp < t; });
  if (it == knots.end()) return Compose(knots.back().correction, raw);
  if (it == knots.begin() || it->timestamp == timestamp) return Compose(it->correction, raw);
  const auto& a = *std::prev(it);
  const double f = double(timestamp - a.timestamp) / (it->timestamp - a.timestamp);
  // Interpolate the action on the IMU centre. Interpolating translations
  // of transforms about the world origin would bend a distant trajectory.
  const auto x = Compose(a.correction, raw);
  const auto y = Compose(it->correction, raw);
  const auto rotation = Eigen::Quaterniond(x.rotation).slerp(f, Eigen::Quaterniond(y.rotation));
  return {rotation.toRotationMatrix(), x.translation + f * (y.translation - x.translation)};
}

void ViMapTrack::Append(int frame, int64_t timestamp, const CameraPose& odom,
                        const ViMapUpdate& update) {
  if (!poses_.empty() && timestamp <= poses_.back().timestamp)
    throw std::invalid_argument("Non-increasing VI map exposure");
  const auto n = poses_.size();
  if (sections_.empty() || sections_.back().segment != update.segment)
    sections_.push_back({update.segment, n, n, n, update.origin, update.solution});
  auto& section = sections_.back();
  if (section.solution != update.solution) {
    section.solution = update.solution;
    section.dirty = section.begin;
  }
  raw_.push_back(Compose(Inverse(update.applied), odom));
  poses_.push_back({frame, timestamp, Compose(update.target, raw_.back())});
  section.end = n + 1;
}

const std::vector<ViMapTrack::Pose>& ViMapTrack::Poses() {
  for (auto& section : sections_) {
    if (section.solution) {
      for (size_t i = section.dirty; i < section.end; ++i) {
        auto& pose = poses_[i];
        pose.world_from_body = Compose(section.origin,
            section.solution->Apply(pose.timestamp, raw_[i]));
      }
    }
    section.dirty = section.end;
  }
  return poses_;
}

}  // namespace keyframe
