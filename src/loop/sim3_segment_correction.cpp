#include "tiger_vslam/sim3_segment_correction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <numeric>
#include <unordered_set>
#include <utility>
#include <vector>

namespace keyframe {
Sim3 CameraPoseToSim3(const CameraPose& pose) {
  Sim3 out;
  out.scale = 1.0;
  out.rotation = pose.rotation.transpose();
  out.translation = pose.Center();
  return out;
}
CameraPose Sim3ToCameraPose(const Sim3& sim) {
  CameraPose pose;
  pose.rotation = sim.rotation.transpose();
  pose.translation = -pose.rotation * sim.translation;
  return pose;
}
namespace {
Sim3 PoseToSim3(const CameraPose& pose) { return CameraPoseToSim3(pose); }
CameraPose Sim3ToPose(const Sim3& sim) { return Sim3ToCameraPose(sim); }
}  // namespace

CameraPose TransformPoseBySim3(const CameraPose& pose, const Sim3& world) {
  return Sim3ToPose(Sim3::Compose(world, PoseToSim3(pose)));
}

Sim3 LoopCorrectionFromConstraint(const CameraPose& reference,
                                  const CameraPose& current,
                                  const Sim3& current_from_reference) {
  // P_C' = P_R * M^-1 (camera-to-world); G = P_R * M^-1 * P_C^-1.
  return Sim3::Compose(
      Sim3::Compose(PoseToSim3(reference), current_from_reference.inverse()),
      PoseToSim3(current).inverse());
}

bool ApplySim3SegmentCorrection(LocalMapWriteView map, int reference_frame,
                                const Sim3& correction) {
  if (!map.frames.empty() && reference_frame >= 0) {
    for (auto& frame : map.frames) {
      if (frame.id <= reference_frame || frame.status == "placeholder") continue;
      frame.pose = TransformPoseBySim3(frame.pose, correction);
    }
  }
  // Host frame = first observation. Only points hosted in the corrected segment
  // (and shared there) are transformed; points still owned by older frames keep
  // their coordinates.
  std::vector<int> host(map.points.size(), std::numeric_limits<int>::max());
  for (const auto& frame : map.frames) {
    if (frame.id <= reference_frame) continue;
    for (const auto& observation : frame.observations) {
      if (observation.point < 0 ||
          static_cast<size_t>(observation.point) >= host.size())
        continue;
      host[observation.point] = std::min(host[observation.point], frame.id);
    }
  }
  bool changed = false;
  for (size_t i = 0; i < map.points.size(); ++i) {
    if (host[i] == std::numeric_limits<int>::max()) continue;
    const Eigen::Vector3d moved = correction * map.points[i].position;
    if (!moved.allFinite()) continue;
    if ((moved - map.points[i].position).norm() > 1e-9) {
      map.points[i].position = moved;
      changed = true;
    }
  }
  return changed;
}


bool ApplySim3PoseGraphCorrection(
    LocalMapWriteView map,
    const std::unordered_map<int, Sim3>& old_keyframe_poses,
    const std::unordered_map<int, Sim3>& new_keyframe_poses) {
  std::unordered_map<int, Sim3> correction;
  for (const auto& [id, old_pose] : old_keyframe_poses) {
    const auto it = new_keyframe_poses.find(id);
    if (it == new_keyframe_poses.end()) continue;
    correction.emplace(id, Sim3::Compose(it->second, old_pose.inverse()));
  }
  if (correction.empty()) return false;
  bool changed = false;
  for (auto& frame : map.frames) {
    const auto it = correction.find(frame.anchor);
    if (it == correction.end()) continue;
    frame.pose = TransformPoseBySim3(frame.pose, it->second);
    changed = true;
  }
  std::vector<int> host(map.points.size(), std::numeric_limits<int>::max());
  for (const auto& frame : map.frames)
    for (const auto& observation : frame.observations)
      if (observation.point >= 0 &&
          static_cast<size_t>(observation.point) < host.size())
        host[observation.point] = std::min(host[observation.point], frame.id);
  for (size_t i = 0; i < map.points.size(); ++i) {
    if (host[i] == std::numeric_limits<int>::max() ||
        static_cast<size_t>(host[i]) >= map.frames.size())
      continue;
    const auto it = correction.find(map.frames[host[i]].anchor);
    if (it == correction.end()) continue;
    const Eigen::Vector3d moved = it->second * map.points[i].position;
    if (!moved.allFinite()) continue;
    if ((moved - map.points[i].position).norm() > 1e-9) {
      map.points[i].position = moved;
      changed = true;
    }
  }
  return changed;
}


bool FuseLoopLandmarks(LocalMapWriteView map,
                       const std::vector<std::pair<int, int>>& pairs) {
  const int n = static_cast<int>(map.points.size());
  if (n == 0 || pairs.empty()) return false;
  std::vector<int> parent(n);
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int(int)> find = [&](int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  bool merged = false;
  for (const auto& [a, b] : pairs) {
    if (a < 0 || b < 0 || a >= n || b >= n || a == b) continue;
    const int ra = find(a), rb = find(b);
    if (ra != rb) {
      parent[rb] = ra;
      merged = true;
    }
  }
  if (!merged) return false;
  std::vector<int> root(n);
  std::vector<Eigen::Vector3d> sum(n, Eigen::Vector3d::Zero());
  std::vector<int> count(n, 0);
  for (int i = 0; i < n; ++i) {
    root[i] = find(i);
    sum[root[i]] += map.points[i].position;
    ++count[root[i]];
  }
  bool changed = false;
  for (int i = 0; i < n; ++i) {
    if (count[root[i]] <= 1) continue;
    const Eigen::Vector3d mean = sum[root[i]] / static_cast<double>(count[root[i]]);
    if (!mean.allFinite()) continue;
    if ((map.points[i].position - mean).norm() > 1e-9) {
      map.points[i].position = mean;
      changed = true;
    }
  }
  for (auto& frame : map.frames) {
    for (auto& observation : frame.observations) {
      if (observation.point < 0 || observation.point >= n) continue;
      const int r = root[observation.point];
      if (r != observation.point) {
        observation.point = r;
        changed = true;
      }
    }
  }
  return changed;
}

}  // namespace keyframe
