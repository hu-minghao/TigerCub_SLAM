#include "tiger_vslam/stereo_graph_correction.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "tiger_vslam/sim3_segment_correction.h"

namespace keyframe {
namespace {
bool IsValidPose(const CameraPose& pose) {
  return pose.translation.allFinite() && pose.rotation.allFinite() &&
         (pose.rotation.transpose() * pose.rotation - Matrix3::Identity())
                 .norm() <= 1e-6 &&
         std::abs(pose.rotation.determinant() - 1) <= 1e-6;
}

void RequireValidPose(const CameraPose& pose, const char* description) {
  if (!IsValidPose(pose))
    throw std::invalid_argument(std::string("Invalid ") + description +
                                " pose for graph correction");
}
}  // namespace

StereoGraphGeometry PrepareStereoGraphGeometry(
    const std::vector<int>& keyframes, const std::vector<CameraPose>& corrected,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const std::vector<int>& archived_hosts, bool monocular) {
  if (keyframes.size() != corrected.size())
    throw std::invalid_argument("Corrected pose count must match keyframes");
  if (frames.empty() || keyframes.empty())
    throw std::invalid_argument(
        "Graph correction requires at least one keyframe");

  std::unordered_map<int, size_t> keyframe_index;
  int previous = -1;
  for (size_t k = 0; k < keyframes.size(); ++k) {
    const int id = keyframes[k];
    if (id <= previous || id < 0 || static_cast<size_t>(id) >= frames.size() ||
        !frames[id].keyframe)
      throw std::invalid_argument(
          "Graph keyframes must be unique, ordered, valid keyframe indices");
    RequireValidPose(corrected[k], "corrected keyframe");
    keyframe_index.emplace(id, k);
    previous = id;
  }
  for (size_t i = 0; i < frames.size(); ++i) {
    if (frames[i].keyframe != (keyframe_index.count(static_cast<int>(i)) != 0))
      throw std::invalid_argument(
          "Graph keyframe list does not cover trajectory");
    RequireValidPose(frames[i].pose, "input frame");
    if (!frames[i].keyframe) {
      const int anchor = frames[i].anchor;
      const bool valid_anchor =
          anchor >= 0 && static_cast<size_t>(anchor) < frames.size() &&
          frames[anchor].keyframe && keyframe_index.count(anchor) != 0;
      if (!valid_anchor && !monocular)
        throw std::invalid_argument(
            "Ordinary frame has an invalid keyframe anchor");
    }
  }
  for (const auto& point : points) {
    if (!point.position.allFinite())
      throw std::invalid_argument("Map point is nonfinite");
  }

  std::vector<int> host(points.size(), -1);
  if (archived_hosts.size() > host.size())
    throw std::invalid_argument("Archived landmark hosts exceed map size");
  std::copy(archived_hosts.begin(), archived_hosts.end(), host.begin());
  for (const int keyframe : keyframes) {
    for (const auto& observation : frames[keyframe].observations) {
      if (observation.point < 0) {
        if (monocular) continue;
        throw std::invalid_argument(
            "Keyframe observation has invalid point ID");
      }
      if (static_cast<size_t>(observation.point) >= points.size())
        throw std::invalid_argument(
            "Keyframe observation has invalid point ID");
      if (host[observation.point] < 0 || keyframe < host[observation.point])
        host[observation.point] = keyframe;
    }
  }
  // Validate observations outside keyframes as well; they are not point hosts,
  // but an invalid ID must never be made latent by a correction operation.
  for (const auto& frame : frames) {
    if (frame.keyframe) continue;
    for (const auto& observation : frame.observations) {
      if (observation.point < 0) {
        if (monocular) continue;
        throw std::invalid_argument("Frame observation has invalid point ID");
      }
      if (static_cast<size_t>(observation.point) >= points.size())
        throw std::invalid_argument("Frame observation has invalid point ID");
    }
  }

  StereoGraphGeometry geometry;
  auto& new_poses = geometry.poses;
  new_poses.resize(frames.size());
  for (size_t k = 0; k < keyframes.size(); ++k)
    new_poses[keyframes[k]] = corrected[k];
  for (size_t i = 0; i < frames.size(); ++i) {
    if (frames[i].keyframe) continue;
    const int anchor = frames[i].anchor;
    const bool valid_anchor =
        anchor >= 0 && static_cast<size_t>(anchor) < frames.size() &&
        frames[anchor].keyframe && keyframe_index.count(anchor) != 0;
    if (monocular && !valid_anchor) {
      new_poses[i] = frames[i].pose;
      continue;
    }
    const CameraPose relative =
        Compose(frames[i].pose, Inverse(frames[frames[i].anchor].pose));
    new_poses[i] = Compose(relative, new_poses[frames[i].anchor]);
    RequireValidPose(new_poses[i], "corrected ordinary frame");
  }

  auto& new_from_anchor = geometry.from_anchors;
  auto& new_anchors = geometry.anchors;
  new_from_anchor.resize(frames.size());
  new_anchors.resize(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    if (frames[i].keyframe) {
      new_anchors[i] = static_cast<int>(i);
      continue;
    }
    const int anchor = frames[i].anchor;
    const bool valid_anchor =
        anchor >= 0 && static_cast<size_t>(anchor) < frames.size() &&
        frames[anchor].keyframe && keyframe_index.count(anchor) != 0;
    if (monocular && !valid_anchor) {
      new_anchors[i] = anchor;
      new_from_anchor[i] = frames[i].from_anchor;
      continue;
    }
    new_anchors[i] = anchor;
    new_from_anchor[i] =
        Compose(new_poses[i], Inverse(new_poses[new_anchors[i]]));
    RequireValidPose(new_from_anchor[i], "updated anchor-relative");
  }

  geometry.points = points;
  for (size_t point = 0; point < points.size(); ++point) {
    if (host[point] < 0) continue;
    const int keyframe = host[point];
    const auto node = keyframe_index.find(keyframe);
    if (node == keyframe_index.end())
      throw std::invalid_argument("Invalid archived landmark host");
    const auto k = node->second;
    const Vector3 in_host_camera =
        frames[keyframe].pose.Transform(points[point].position);
    auto& position = geometry.points[point].position;
    position = corrected[k].Center() +
               corrected[k].rotation.transpose() * in_host_camera;
    if (!position.allFinite())
      throw std::invalid_argument("Corrected map point is nonfinite");
  }

  return geometry;
}

StereoGraphGeometry PrepareMonocularGraphGeometry(
    const std::vector<int>& keyframes, const std::vector<Sim3>& corrections,
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    int active_start_frame) {
  if (keyframes.empty() || keyframes.size() != corrections.size())
    throw std::invalid_argument("Monocular correction requires all keyframes");
  std::vector<int> key_slots(frames.size(), -1);
  for (size_t i = 0; i < keyframes.size(); ++i) {
    const int key = keyframes[i];
    const auto& correction = corrections[i];
    if (key < 0 || static_cast<size_t>(key) >= frames.size() ||
        !frames[key].keyframe || (i && key <= keyframes[i - 1]) ||
        !std::isfinite(correction.scale) || correction.scale <= 0)
      throw std::invalid_argument("Invalid monocular graph correction");
    RequireValidPose({correction.rotation, correction.translation}, "Sim3");
    key_slots[key] = static_cast<int>(i);
  }
  StereoGraphGeometry geometry;
  geometry.poses.resize(frames.size());
  geometry.anchors.resize(frames.size());
  geometry.from_anchors.resize(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& frame = frames[i];
    const int anchor = frame.anchor;
    if (anchor < 0 || static_cast<size_t>(anchor) >= frames.size() ||
        key_slots[anchor] < 0 || (frame.keyframe && anchor != frame.id) ||
        (!frame.keyframe && static_cast<size_t>(anchor) > i))
      throw std::invalid_argument("Invalid monocular anchor");
    geometry.anchors[i] = anchor;
    geometry.poses[i] = frame.status == "placeholder"
                            ? frame.pose
                            : TransformPoseBySim3(
                                  frame.pose, corrections[key_slots[anchor]]);
    RequireValidPose(geometry.poses[i], "corrected monocular frame");
    if (!frame.keyframe)
      geometry.from_anchors[i] =
          Compose(geometry.poses[i], Inverse(geometry.poses[anchor]));
  }

  std::vector<int> hosts(points.size(), -1);
  const auto slot = [&](const Observation& obs) {
    if (obs.point >= 0 && static_cast<size_t>(obs.point) >= points.size())
      throw std::invalid_argument("Invalid monocular landmark ID");
    return obs.point;
  };
  for (int key : keyframes)
    for (const auto& obs : frames[key].observations) {
      const int point = slot(obs);
      if (point >= 0 && hosts[point] < 0) hosts[point] = key_slots[key];
    }
  // Tracking uses the most recent measured views. Give their points the same
  // correction as those views, even when they were first observed far away.
  const size_t tail = active_start_frame >= 0
      ? static_cast<size_t>(active_start_frame)
      : (frames.size() > 8 ? frames.size() - 8 : 0);
  for (size_t i = tail; i < frames.size(); ++i)
    for (const auto& obs : frames[i].observations) {
      const int point = slot(obs);
      if (point >= 0) hosts[point] = key_slots[frames[i].anchor];
    }
  geometry.points = points;
  for (size_t i = 0; i < points.size(); ++i) {
    auto& position = geometry.points[i].position;
    if (hosts[i] >= 0) position = corrections[hosts[i]] * position;
    if (!position.allFinite())
      throw std::invalid_argument("Invalid corrected monocular landmark");
  }
  return geometry;
}

void InstallStereoGraphGeometry(const StereoGraphGeometry& geometry,
                                std::vector<StereoFrame>& frames,
                                std::vector<Landmark>& points) noexcept {
  for (size_t i = 0; i < frames.size(); ++i) {
    frames[i].pose = geometry.poses[i];
    frames[i].from_anchor = geometry.from_anchors[i];
    frames[i].anchor = geometry.anchors[i];
  }
  std::copy(geometry.points.begin(), geometry.points.end(), points.begin());
}

void ApplyStereoPoseGraphCorrection(const std::vector<int>& keyframes,
                                    const std::vector<CameraPose>& corrected,
                                    std::vector<StereoFrame>& frames,
                                    std::vector<Landmark>& points,
                                    bool monocular) {
  const auto geometry =
      PrepareStereoGraphGeometry(keyframes, corrected, frames, points, {},
                                 monocular);
  InstallStereoGraphGeometry(geometry, frames, points);
}
}  // namespace keyframe
