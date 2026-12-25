#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "tiger_vslam/runtime_views.h"

namespace keyframe {
namespace {
uint64_t PairKey(int first, int second) {
  if (first > second) std::swap(first, second);
  return (static_cast<uint64_t>(static_cast<uint32_t>(first)) << 32) |
         static_cast<uint32_t>(second);
}
// Keep the strongest links per node so a dense landmark does not flood the
// display with near-duplicate edges.
std::vector<RuntimeAssociationEdge> TopLinks(
    std::vector<std::vector<std::pair<int, int>>>& adjacency,
    const std::vector<StereoFrame>& frames, const std::vector<int>& nodes,
    size_t max_edges_per_node) {
  std::vector<RuntimeAssociationEdge> edges;
  std::unordered_set<uint64_t> seen;
  for (size_t node = 0; node < adjacency.size(); ++node) {
    auto& links = adjacency[node];
    std::sort(links.begin(), links.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (links.size() > max_edges_per_node) links.resize(max_edges_per_node);
    for (const auto& link : links) {
      if (!seen.insert(PairKey(static_cast<int>(node), link.first)).second)
        continue;
      const int from = frames[nodes[node]].id;
      const int to = frames[nodes[link.first]].id;
      edges.push_back({std::min(from, to), std::max(from, to), link.second});
    }
  }
  return edges;
}
}  // namespace

RuntimeAssociations BuildRuntimeAssociations(
    const std::vector<StereoFrame>& frames, const std::vector<int>& keyframes,
    size_t max_keyframes, size_t max_edges, size_t max_shared_per_point,
    size_t max_edges_per_node) {
  RuntimeAssociations result;
  if (frames.empty() || max_keyframes == 0) return result;
  std::vector<int> nodes;
  for (int index : keyframes)
    if (index >= 0 && static_cast<size_t>(index) < frames.size())
      nodes.push_back(index);
  if (nodes.empty())
    for (size_t i = 0; i < frames.size(); ++i)
      if (frames[i].keyframe) nodes.push_back(static_cast<int>(i));
  std::sort(nodes.begin(), nodes.end());
  nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
  if (nodes.size() > max_keyframes)
    nodes.erase(nodes.begin(), nodes.begin() + (nodes.size() - max_keyframes));
  result.keyframe_nodes = static_cast<int>(nodes.size());
  if (nodes.empty()) return result;

  std::unordered_map<int, std::vector<int>> point_nodes;
  for (size_t node = 0; node < nodes.size(); ++node) {
    for (const auto& observation : frames[nodes[node]].observations) {
      if (observation.point < 0) continue;
      auto& observers = point_nodes[observation.point];
      if (observers.size() < max_shared_per_point &&
          (observers.empty() || observers.back() != static_cast<int>(node)))
        observers.push_back(static_cast<int>(node));
    }
  }

  std::unordered_map<uint64_t, int> shared;
  shared.reserve(point_nodes.size());
  for (const auto& entry : point_nodes) {
    const auto& observers = entry.second;
    if (observers.size() < 2) continue;
    for (size_t a = 0; a < observers.size(); ++a)
      for (size_t b = a + 1; b < observers.size(); ++b)
        ++shared[PairKey(observers[a], observers[b])];
  }
  std::vector<std::vector<std::pair<int, int>>> adjacency(nodes.size());
  for (const auto& entry : shared) {
    const int first = static_cast<int>(entry.first >> 32);
    const int second = static_cast<int>(entry.first & 0xffffffffu);
    adjacency[first].push_back({second, entry.second});
    adjacency[second].push_back({first, entry.second});
  }
  result.keyframe_edges =
      TopLinks(adjacency, frames, nodes, max_edges_per_node);
  if (result.keyframe_edges.size() > max_edges) {
    std::partial_sort(
        result.keyframe_edges.begin(),
        result.keyframe_edges.begin() + max_edges, result.keyframe_edges.end(),
        [](const auto& a, const auto& b) { return a.shared > b.shared; });
    result.keyframe_edges.resize(max_edges);
  }
  for (const auto& edge : result.keyframe_edges)
    result.max_shared = std::max(result.max_shared, edge.shared);

  const int current = static_cast<int>(frames.size()) - 1;
  std::unordered_set<int> current_points;
  for (const auto& observation : frames[current].observations)
    if (observation.point >= 0) current_points.insert(observation.point);
  if (!current_points.empty()) {
    std::unordered_map<int, int> overlap;
    for (int point : current_points) {
      const auto found = point_nodes.find(point);
      if (found == point_nodes.end()) continue;
      for (int node : found->second)
        if (nodes[node] != current) ++overlap[node];
    }
    std::vector<std::pair<int, int>> ranked(overlap.begin(), overlap.end());
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (ranked.size() > max_edges_per_node) ranked.resize(max_edges_per_node);
    for (const auto& link : ranked) {
      if (link.second <= 0 || !frames[nodes[link.first]].keyframe) continue;
      result.current_edges.push_back(
          {frames[current].id, frames[nodes[link.first]].id, link.second});
      result.max_shared = std::max(result.max_shared, link.second);
    }
    result.current_links = static_cast<int>(result.current_edges.size());
  }
  return result;
}

namespace {
// In ENU an edge can only join two published GVINS epochs. A local-map
// centre is in a different frame and cannot fill a gap before alignment.
std::unordered_map<int, Vector3> FrameCenters(
    const std::vector<RuntimePose>& trajectory,
    const std::vector<RuntimeGlobalPoint>* global) {
  std::unordered_map<int, Vector3> centers;
  if (global) {
    centers.reserve(global->size());
    for (const auto& point : *global)
      if (point.frame >= 0) centers.emplace(point.frame, point.position);
    return centers;
  }
  centers.reserve(trajectory.size());
  for (const auto& pose : trajectory)
    if (pose.frame >= 0) centers.emplace(pose.frame, pose.pose.Center());
  return centers;
}
}  // namespace

std::vector<RuntimeLoopSegment> ResolveLoopSegments(
    const std::vector<RuntimePose>& trajectory,
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<RuntimeGlobalPoint>* global) {
  if (edges.empty()) return {};
  const auto centers = FrameCenters(trajectory, global);
  std::vector<RuntimeLoopSegment> segments;
  segments.reserve(edges.size());
  for (const auto& edge : edges) {
    const auto reference = centers.find(edge.first);
    const auto current = centers.find(edge.second);
    if (reference == centers.end() || current == centers.end()) continue;
    segments.push_back({reference->second, current->second});
  }
  return segments;
}

std::vector<RuntimeAssociationSegment> ResolveAssociationSegments(
    const std::vector<RuntimePose>& trajectory,
    const std::vector<RuntimeAssociationEdge>& edges,
    const std::vector<RuntimeGlobalPoint>* global) {
  if (edges.empty()) return {};
  const auto centers = FrameCenters(trajectory, global);
  std::vector<RuntimeAssociationSegment> segments;
  segments.reserve(edges.size());
  for (const auto& edge : edges) {
    const auto from = centers.find(edge.from);
    const auto to = centers.find(edge.to);
    if (from == centers.end() || to == centers.end()) continue;
    segments.push_back({from->second, to->second, edge.shared});
  }
  return segments;
}
}  // namespace keyframe
