#include "tiger_vslam/final_loop_refinement.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <optional>
#include <set>
#include <stdexcept>

#include "tiger_vslam/euroc_pipeline_finish.h"
#include "tiger_vslam/final_loop_detection.h"
#include "tiger_vslam/final_loop_optimization.h"
#include "tiger_vslam/stereo.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_graph_correction.h"
#include "tiger_vslam/loop_features.h"
#include "tiger_vslam/mono_loop_geometry.h"
#include "tiger_vslam/global_loop_detector.h"
#include "tiger_vslam/sim3.h"
#include "tiger_vslam/sim3_segment_correction.h"
#include "tiger_vslam/sim3_pose_graph.h"
#include <unordered_map>

namespace keyframe {
namespace {
using Clock = std::chrono::steady_clock;
constexpr double kFinalSolveBudgetMs = 12000.0;

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void CaptureGraphCandidate(const EurocPipelineFinishContext& c,
                           const std::vector<CameraPose>& keyframe_poses) {
  if (!c.diagnostics || keyframe_poses.empty()) return;
  const auto map = c.backend.Read();
  auto frames = map.frames;
  auto points = map.points;
  const auto graph =
      PrepareStereoGraphGeometry(map.keyframes, keyframe_poses, frames, points,
                                 c.backend.ArchivedLandmarkHosts());
  InstallStereoGraphGeometry(graph, frames, points);
  c.diagnostics->CaptureStage("final_loop_graph_candidate", true, frames,
                              points, c.session, *c.geometry, *c.noise);
}

std::optional<std::vector<StereoFrame>> ReadArchivedEndpoints(
    LocalMappingBackend& backend,
    const std::vector<LoopGeometryResult>& loops) {
  const auto map = backend.Read();
  std::set<int> ids;
  for (const auto& loop : loops) {
    ids.insert(loop.reference);
    ids.insert(loop.current);
  }
  std::vector<StereoFrame> recovered;
  for (int id : ids) {
    try {
      if (auto observations = backend.LoadLoopArchiveEvidence(id)) {
        auto frame = map.frames.at(id);
        frame.observations = std::move(*observations);
        recovered.push_back(std::move(frame));
      }
    } catch (const std::runtime_error&) {
      return std::nullopt;
    }
  }
  return recovered;
}

void PublishFinalLoopEvents(const EurocPipelineFinishContext& c,
                            const FinalLoopDetectionResult& detection,
                            const std::vector<StereoFrame>& before) {
  if (!c.async_event_handler) return;
  const auto map = c.backend.Read();
  for (const auto& loop : detection.new_loops) {
    LoopEvent event;
    event.reference = loop.reference;
    event.current = loop.current;
    event.stage = "final_loop_committed";
    event.reason = "accepted";
    event.matches = loop.matches;
    event.inliers = loop.inliers;
    event.constraint = loop.constraint;
    event.accepted = true;
    event.match_pixels = loop.match_pixels;
    const auto& old_pose = before.at(loop.current).pose;
    const auto& new_pose = map.frames.at(loop.current).pose;
    event.correction_m = (old_pose.Center() - new_pose.Center()).norm();
    event.correction_rad = std::abs(
        Eigen::AngleAxisd(old_pose.rotation.transpose() * new_pose.rotation)
            .angle());
    c.async_event_handler(event);
  }
}

void WriteReport(const EurocPipelineFinishContext& c,
                 const FinalLoopDetectionResult& detection,
                 const FinalLoopOptimizationResult& solution,
                 const LocalMapToken& source, bool committed,
                 double detection_ms, double solve_ms) {
  std::ofstream report(c.output / "final_loop_refinement.json");
  if (!report) throw std::runtime_error("Cannot write final loop report");
  report.imbue(std::locale::classic());
  report << std::setprecision(16)
         << "{\"source_map_revision\":" << source.revision
         << ",\"map_revision\":" << c.backend.CurrentToken().revision
         << ",\"keyframes_queried\":" << detection.keyframes_queried
         << ",\"candidate_pairs\":" << detection.candidate_pairs
         << ",\"duplicate_pairs\":" << detection.duplicate_pairs
         << ",\"geometry_checks\":" << detection.geometry_checks
         << ",\"revisit_groups\":" << detection.revisit_groups
         << ",\"geometry_budget_groups\":" << detection.geometry_budget_groups
         << ",\"unsupported_pairs\":" << detection.unsupported_pairs
         << ",\"unavailable_keyframes\":" << detection.unavailable_keyframes
         << ",\"new_loops\":" << detection.new_loops.size()
         << ",\"solve_attempted\":"
         << (detection.new_loops.empty() ? "false" : "true")
         << ",\"committed\":" << (committed ? "true" : "false")
         << ",\"reason\":" << std::quoted(solution.reason)
         << ",\"optimized_points\":" << solution.optimized_points
         << ",\"updated_points\":" << solution.updated_points
         << ",\"merged_points\":" << solution.merged_points
         << ",\"cross_loop_points\":" << solution.cross_loop_points
         << ",\"pixel_observations\":" << solution.pixel_observations
         << ",\"validation_observations\":" << solution.validation_observations
         << ",\"detection_ms\":" << detection_ms << ",\"solve_ms\":" << solve_ms
         << ",\"solve_budget_ms\":" << kFinalSolveBudgetMs
         << ",\"initial_whitened_rmse\":";
  if (std::isfinite(solution.initial_pixel_rmse))
    report << solution.initial_pixel_rmse;
  else
    report << "null";
  report << ",\"final_whitened_rmse\":";
  if (std::isfinite(solution.final_pixel_rmse))
    report << solution.final_pixel_rmse;
  else
    report << "null";
  report << ",\"loop_pairs\":[";
  const auto* separator = "";
  for (const auto& loop : detection.new_loops) {
    report << separator << "{\"reference\":" << loop.reference
           << ",\"current\":" << loop.current << ",\"inliers\":" << loop.inliers
           << ",\"reference_timestamp\":" << loop.constraint.reference_timestamp
           << ",\"current_timestamp\":" << loop.constraint.current_timestamp
           << ",\"committed\":" << (committed ? "true" : "false")
           << ",\"translation\":[";
    const auto& pose = loop.current_from_reference;
    for (int i = 0; i < 3; ++i) report << (i ? "," : "") << pose.translation[i];
    report << "],\"rotation_row_major\":[";
    for (int i = 0; i < 9; ++i)
      report << (i ? "," : "") << pose.rotation(i / 3, i % 3);
    report << "],\"information_diagonal\":[";
    for (int i = 0; i < 6; ++i)
      report << (i ? "," : "") << loop.constraint.information_diagonal[i];
    report << "]}";
    separator = ",";
  }
  report << "]}\n";
  report.close();
  if (!report) throw std::runtime_error("Cannot finish final loop report");
}
}  // namespace


namespace {
bool RefineMonoFinalLoopMap(const EurocPipelineFinishContext& c) {
  const auto map = c.backend.Read();
  const auto source = c.backend.CurrentToken();
  const auto& keyframes = map.keyframes;
  const auto& checkpoint = c.hooks.optimization_checkpoint
                               ? c.hooks.optimization_checkpoint
                               : c.hooks.cancel_checkpoint;
  const auto raw = c.config.image_mode == StereoImageMode::kRawModel
                       ? c.reader.model() : nullptr;
  GlobalLoopDetector detector(c.reader.camera(), c.config.loop_vocabulary,
                              nullptr, c.config.loop_features, raw);
  detector.SetMonocular(true);
  LoopGeometryResult best;
  int best_reference = -1, best_current = -1, pairs = 0;
  if (c.hooks.stage)
    c.hooks.stage("final_loop_detection", 0, static_cast<int>(keyframes.size()));
  for (size_t i = 0; i < keyframes.size(); ++i) {
    if (checkpoint) checkpoint();
    const int id = keyframes[i];
    const auto candidates = detector.QueryAndRemember(
        c.reader.Read(id), map.frames[id], static_cast<int>(i), 1, nullptr,
        &map.points);
    for (const auto& candidate : candidates) {
      if (checkpoint) checkpoint();
      auto geometry = VerifyMonoSim3Loop(detector.Features(candidate.frame),
                                         detector.Features(id), .05, 200, 15,
                                         raw ? &raw->rig().left() : nullptr);
      ++pairs;
      if (!geometry.accepted || geometry.inliers <= best.inliers) continue;
      best = std::move(geometry);
      best_reference = candidate.ordinal;
      best_current = static_cast<int>(i);
    }
    if (c.hooks.stage && ((i + 1) % 32 == 0 || i + 1 == keyframes.size()))
      c.hooks.stage("final_loop_detection", static_cast<int>(i + 1),
                    static_cast<int>(keyframes.size()));
  }
  std::ofstream report(c.output / "mono_sim3_loop.json");
  if (!report) throw std::runtime_error("Cannot write monocular loop report");
  if (!best.accepted) {
    report << "{\"accepted\":false,\"pairs\":" << pairs
           << ",\"reason\":\"no_verified_loop\"}\n";
    if (c.hooks.final_loop_comparison)
      c.hooks.final_loop_comparison(FinalLoopStatus::kNoNewLoop, {}, {});
    return false;
  }
  if (c.hooks.stage) c.hooks.stage("final_loop_optimization", 0, 1);
  Sim3 measurement;
  measurement.scale = best.constraint.scale;
  measurement.rotation = best.current_from_reference.rotation;
  measurement.translation = best.current_from_reference.translation;
  // Sim3 pose graph over keyframes: odometry edges (scale 1) + loop edge.
  std::vector<Sim3> initial;
  initial.reserve(keyframes.size());
  std::unordered_map<int, Sim3> old_poses;
  for (int id : keyframes) {
    Sim3 pose;
    pose.scale = 1.0;
    pose.rotation = map.frames[id].pose.rotation.transpose();
    pose.translation = map.frames[id].pose.Center();
    old_poses.emplace(id, pose);
    initial.push_back(pose);
  }
  std::vector<Sim3PoseGraphEdge> edges;
  for (size_t i = 0; i + 1 < initial.size(); ++i) {
    Sim3PoseGraphEdge edge;
    edge.from = static_cast<int>(i);
    edge.to = static_cast<int>(i + 1);
    edge.measurement = Sim3::Compose(initial[i + 1].inverse(), initial[i]);
    edge.translation_sigma = 0.05;
    edge.rotation_sigma = 0.02;
    edge.scale_sigma = 0.02;
    edges.push_back(edge);
  }
  Sim3PoseGraphEdge loop_edge;
  loop_edge.from = best_reference;
  loop_edge.to = best_current;
  loop_edge.measurement = measurement;
  loop_edge.translation_sigma = 0.2;
  loop_edge.rotation_sigma = 0.05;
  loop_edge.scale_sigma = 0.1;
  loop_edge.loop = true;
  edges.push_back(loop_edge);
  const auto graph = OptimizeSim3PoseGraph(initial, edges, 30);
  bool changed = false;
  const auto residual_ok = [&](const Sim3PoseGraphEdge& edge) {
    const auto relative = Sim3::Compose(graph.poses[edge.to].inverse(),
                                       graph.poses[edge.from]);
    const auto residual = Sim3::Compose(edge.measurement.inverse(), relative);
    const double angle = Eigen::AngleAxisd(residual.rotation).angle();
    return residual.translation.allFinite() && std::isfinite(angle) &&
           std::isfinite(residual.scale) && residual.scale > 0 &&
           residual.translation.norm() <= 3 * edge.translation_sigma &&
           angle <= 3 * edge.rotation_sigma &&
           std::abs(std::log(residual.scale)) <= 3 * edge.scale_sigma;
  };
  if (graph.usable && graph.poses.size() == keyframes.size() &&
      std::isfinite(graph.final_cost) &&
      std::all_of(edges.begin(), edges.end(), residual_ok)) {
    std::unordered_map<int, Sim3> new_poses;
    for (size_t i = 0; i < keyframes.size(); ++i)
      new_poses.emplace(keyframes[i], graph.poses[i]);
    auto frames = map.frames;
    auto writable_keyframes = keyframes;
    auto points = map.points;
    const auto& factory = c.backend.FactorFactory();
    const auto inliers = [&](const StereoFrame& frame,
                             const std::vector<Landmark>& geometry) {
      return std::count_if(frame.observations.begin(), frame.observations.end(),
                           [&](const Observation& obs) {
        return obs.point >= 0 && factory.Inlier(
                   frame.pose, obs, geometry.at(obs.point), 3.5);
      });
    };
    if (ApplySim3PoseGraphCorrection({frames, points, writable_keyframes}, old_poses,
                                     new_poses)) {
      bool supported = true;
      for (size_t i = 0; i < frames.size() && supported; ++i) {
        if (checkpoint) checkpoint();
        const auto before = inliers(map.frames[i], map.points);
        const auto after = inliers(frames[i], points);
        supported = after + std::max<ptrdiff_t>(5, before / 5) >= before;
      }
      if (supported) {
        auto poses = c.relocalizer.PreparePoses(frames);
        changed = c.backend.CommitGlobalCorrection(source, frames, points);
        if (changed) {
          c.relocalizer.CommitPoses(poses);
          if (c.hooks.final_loop_comparison)
            c.hooks.final_loop_comparison(FinalLoopStatus::kCommitted, frames,
                                          c.backend.Read().frames);
        }
      }
    }
  }
  report << "{\"accepted\":true,\"reference\":" << keyframes[best_reference]
         << ",\"current\":" << keyframes[best_current]
         << ",\"inliers\":" << best.inliers
         << ",\"scale\":" << measurement.scale << ",\"graph_usable\":"
         << (graph.usable ? "true" : "false") << ",\"graph_cost\":";
  if (std::isfinite(graph.final_cost))
    report << graph.final_cost;
  else
    report << "null";
  report << ",\"changed\":" << (changed ? "true" : "false") << "}\n";
  if (!changed && c.hooks.final_loop_comparison)
    c.hooks.final_loop_comparison(FinalLoopStatus::kRejected, {}, {});
  return changed;
}
}  // namespace
bool RefineFinalLoopMap(const EurocPipelineFinishContext& c) {
  if (c.config.monocular) {
    const char* requested = std::getenv("VSLAM_ENABLE_MONO_SIM3_LOOP");
    const bool enabled = requested && std::string(requested) == "1";
    if (enabled && !c.config.online_vislam &&
        ResolveLoopModel(c.config) == LoopModel::kSim3)
      return RefineMonoFinalLoopMap(c);
    if (c.hooks.final_loop_comparison)
      c.hooks.final_loop_comparison(FinalLoopStatus::kUnavailable, {}, {});
    return false;
  }
  if (!c.async_session ||
      !c.async_session->HasDetectionBackend() || c.config.photometric_bundle ||
      (c.config.inertial_adjustment && !c.batch_seed)) {
    if (c.hooks.final_loop_comparison)
      c.hooks.final_loop_comparison(FinalLoopStatus::kUnavailable, {}, {});
    return false;
  }
  const auto& checkpoint = c.hooks.optimization_checkpoint
                               ? c.hooks.optimization_checkpoint
                               : c.hooks.cancel_checkpoint;
  const auto source = c.backend.CurrentToken();
  std::cout << "Final loop scan: " << c.backend.Read().keyframes.size()
            << " keyframes" << std::endl;
  if (c.hooks.stage)
    c.hooks.stage("final_loop_detection", 0,
                  2 * static_cast<int>(c.backend.Read().keyframes.size()));
  const auto started = Clock::now();
  const auto detection = DetectFinalLoops(
      c.reader, c.backend, *c.async_session, c.config, checkpoint,
      [&](int completed, int total) {
        if (c.hooks.stage && (completed % 32 == 0 || completed == total))
          c.hooks.stage("final_loop_detection", completed, total);
        if (!c.hooks.stage && completed == total / 2)
          std::cout << "Final loop scan: vocabulary pass complete" << std::endl;
      });
  const double detection_ms = ElapsedMs(started);
  FinalLoopOptimizationResult solution;
  solution.reason = "no_new_loop";
  double solve_ms = 0;
  bool committed = false;
  if (!detection.new_loops.empty()) {
    if (c.hooks.stage) c.hooks.stage("final_loop_optimization", 0, 1);
    const auto solve_started = Clock::now();
    if (const auto archived =
            ReadArchivedEndpoints(c.backend, detection.new_loops)) {
      solution = OptimizeFinalLoops(
          c.backend.Read(), c.backend.FactorFactory(),
          c.async_session->fusion(), c.async_session->FinalGraphEdges(),
          detection.new_loops, checkpoint, kFinalSolveBudgetMs,
          c.backend.ArchivedLandmarkHosts(),
          c.backend.ArchivedObservationPoints(), *archived);
    } else {
      solution.reason = "archived_loop_evidence_unavailable";
    }
    solve_ms = ElapsedMs(solve_started);
    CaptureGraphCandidate(c, solution.graph_only_poses);
    if (solution.usable) {
      auto relocalizer_poses = c.relocalizer.PreparePoses(solution.frames);
      solution.fusion.Synchronize(solution.points);
      if (checkpoint) checkpoint();
      committed = c.backend.CommitGlobalCorrection(source, solution.frames,
                                                   solution.points);
      if (committed) {
        c.async_session->CommitFinalLoopFusion(solution.fusion);
        c.relocalizer.CommitPoses(relocalizer_poses);
        if (c.hooks.final_loop_comparison)
          c.hooks.final_loop_comparison(FinalLoopStatus::kCommitted,
                                        solution.frames,
                                        c.backend.Read().frames);
        PublishFinalLoopEvents(c, detection, solution.frames);
        if (c.diagnostics) {
          const auto map = c.backend.Read();
          c.diagnostics->CaptureStage("post_final_loop", true, map.frames,
                                      map.points, c.session, *c.geometry,
                                      *c.noise);
        }
      } else {
        solution.reason = "map_commit_rejected";
      }
    }
  }
  if (!committed && c.hooks.final_loop_comparison)
    c.hooks.final_loop_comparison(detection.new_loops.empty()
                                      ? FinalLoopStatus::kNoNewLoop
                                      : FinalLoopStatus::kRejected,
                                  {}, {});
  WriteReport(c, detection, solution, source, committed, detection_ms,
              solve_ms);
  return committed;
}
}  // namespace keyframe
