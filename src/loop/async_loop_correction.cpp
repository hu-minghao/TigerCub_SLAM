#include "tiger_vslam/async_loop_correction.h"
#include "tiger_vslam/sim3_segment_correction.h"

#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include "tiger_vslam/async_loop_graph.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/loop_fusion_matches.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_graph_correction.h"

namespace keyframe {
namespace {
using Clock = std::chrono::steady_clock;

double ElapsedMilliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

bool ValidPose(const CameraPose& pose) {
  return pose.translation.allFinite() && pose.rotation.allFinite() &&
         (pose.rotation.transpose() * pose.rotation - Matrix3::Identity())
                 .norm() <= 1e-6 &&
         std::abs(pose.rotation.determinant() - 1.0) <= 1e-6;
}

bool SameGaugePose(const CameraPose& first, const CameraPose& second) {
  constexpr double kGaugeTolerance = 1e-7;
  const double angle = std::abs(
      Eigen::AngleAxisd(first.rotation.transpose() * second.rotation).angle());
  return (first.translation - second.translation).norm() <= kGaugeTolerance &&
         angle <= kGaugeTolerance;
}

bool ValidProposal(const AsyncLoopProposal& proposal, uint64_t epoch,
                   const std::vector<int>& live_keyframes,
                   const std::vector<StereoFrame>& frames) {
  if (proposal.sequence == 0 || proposal.base_epoch != epoch ||
      epoch == std::numeric_limits<uint64_t>::max() || !proposal.solve.usable ||
      !proposal.geometry.accepted ||
      !std::isfinite(proposal.solve.initial_cost) ||
      !std::isfinite(proposal.solve.final_cost) ||
      proposal.solve.iterations < 0 ||
      !ValidPose(proposal.geometry.current_from_reference) ||
      proposal.keyframe_ids.empty() ||
      proposal.keyframe_ids.size() > live_keyframes.size() ||
      proposal.before_poses.size() != proposal.keyframe_ids.size() ||
      proposal.after_poses.size() != proposal.keyframe_ids.size())
    return false;
  for (size_t i = 0; i < proposal.keyframe_ids.size(); ++i) {
    if (!ValidPose(proposal.before_poses[i]) ||
        !ValidPose(proposal.after_poses[i]))
      return false;
  }
  if (!std::equal(proposal.keyframe_ids.begin(), proposal.keyframe_ids.end(),
                  live_keyframes.begin()))
    return false;
  if (!SameGaugePose(proposal.before_poses.front(),
                     proposal.after_poses.front()) ||
      !SameGaugePose(frames[proposal.keyframe_ids.front()].pose,
                     proposal.before_poses.front()))
    return false;
  auto contains_prefix_id = [&](int id) {
    return id >= 0 &&
           std::find(proposal.keyframe_ids.begin(), proposal.keyframe_ids.end(),
                     id) != proposal.keyframe_ids.end();
  };
  return contains_prefix_id(proposal.geometry.reference) &&
         contains_prefix_id(proposal.geometry.current);
}

std::vector<Sim3> MonoCorrections(const AsyncLoopProposal& proposal,
                                 size_t live_keyframes) {
  const size_t count = proposal.keyframe_ids.size();
  if (proposal.before_sim3.size() != count || proposal.after_sim3.size() != count)
    throw std::invalid_argument("Missing monocular graph scale");
  std::vector<Sim3> corrections;
  corrections.reserve(live_keyframes);
  for (size_t i = 0; i < count; ++i) {
    const auto& before = proposal.before_sim3[i];
    const auto& after = proposal.after_sim3[i];
    if (!(before.scale > 0.2 && before.scale < 5.0 && after.scale > 0.2 &&
          after.scale < 5.0) ||
        !ValidPose(Sim3ToCameraPose(before)) ||
        !ValidPose(Sim3ToCameraPose(after)))
      throw std::invalid_argument("Invalid Sim3 graph vertex");
    corrections.push_back(Sim3::Compose(after, before.inverse()));
  }
  if (std::abs(corrections.front().scale - 1) > 1e-7 ||
      !SameGaugePose(Sim3ToCameraPose(corrections.front()), CameraPose{}))
    throw std::invalid_argument("Monocular graph changed its fixed gauge");
  const auto tail = corrections.back();
  corrections.resize(live_keyframes, tail);
  return corrections;
}

bool RetainsMonoTrackingSupport(const StereoFactorFactory& factory,
                                const std::vector<StereoFrame>& frames,
                                const std::vector<Landmark>& points,
                                const StereoGraphGeometry& correction,
                                int reference, int current, int active_start) {
  const auto supports = [&](size_t i) {
    size_t before = 0, retained = 0;
    const auto& frame = frames[i];
    for (const auto& obs : frame.observations) {
      if (obs.point < 0 || static_cast<size_t>(obs.point) >= points.size())
        continue;
      if (!factory.Inlier(frame.pose, obs, points[obs.point], 2.5)) continue;
      ++before;
      retained += factory.Inlier(correction.poses[i], obs,
                                 correction.points[obs.point], 2.5);
    }
    return retained + std::max(size_t{2}, before / 10) >= before &&
           (before < 15 || retained >= 15);
  };
  const size_t tail = frames.size() > 8 ? frames.size() - 8 : 0;
  const size_t start = active_start < 0
      ? tail : std::min(tail, static_cast<size_t>(active_start));
  for (size_t i = start; i < frames.size(); ++i)
    if ((frames[i].keyframe || i >= tail) && !supports(i)) return false;
  return supports(reference) && supports(current);
}

const char* InvalidLoopSource(const AsyncLoopProposal& proposal,
                              const LocalMapToken& live,
                              const std::vector<StereoFrame>& frames) {
  const auto& source = proposal.constraint;
  if (!source.session || source.session != live.session ||
      source.camera_version != live.calibration_version)
    return "foreign_loop_context";
  if (!source.map_revision || source.map_revision > live.revision ||
      source.geometry_generation > live.geometry_generation)
    return "invalid_loop_source_version";
  const auto matches_frame = [&](int id, int64_t timestamp) {
    return id >= 0 && static_cast<size_t>(id) < frames.size() &&
           frames[id].keyframe && frames[id].id == id &&
           frames[id].timestamp == timestamp;
  };
  if (!source.accepted || source.reference != proposal.geometry.reference ||
      source.current != proposal.geometry.current ||
      !matches_frame(source.reference, source.reference_timestamp) ||
      !matches_frame(source.current, source.current_timestamp))
    return "invalid_loop_endpoints";
  return nullptr;
}

LoopEvent MakeEvent(const AsyncLoopProposal& proposal, const CameraPose& before,
                    const CameraPose& after) {
  LoopEvent event;
  event.reference = proposal.geometry.reference;
  event.current = proposal.geometry.current;
  event.score = proposal.score;
  event.stage = "committed";
  event.reason = "accepted";
  event.matches = proposal.geometry.matches;
  event.inliers = proposal.geometry.inliers;
  event.constraint = proposal.constraint;
  event.accepted = true;
  event.match_pixels = proposal.geometry.match_pixels;
  event.correction_m = (after.Center() - before.Center()).norm();
  event.correction_rad = std::abs(
      Eigen::AngleAxisd(before.rotation.transpose() * after.rotation).angle());
  event.initial_cost = proposal.solve.initial_cost;
  event.final_cost = proposal.solve.final_cost;
  event.iterations = proposal.solve.iterations;
  event.iteration_limit = 50;
  return event;
}

MapFusionResult PrepareFusion(
    const LoopGeometryResult& geometry, std::vector<StereoFrame>& frames,
    std::vector<Landmark>& points, StereoMapFusion& fusion, bool fast_path,
    bool targeted_observers, const StereoFactorFactory* reprojection = nullptr,
    const std::vector<std::vector<int>>& archived_points = {}) {
  if (fast_path)
    fusion.CanonicalizeAll(frames, points.size());
  else
    for (auto& frame : frames) fusion.Canonicalize(frame);
  const auto matches =
      PrepareLoopFusionMatches(geometry, frames, points, fusion, reprojection);
  const auto result =
      fusion.Apply(frames, points, geometry.current, matches, fast_path,
                   targeted_observers, archived_points);
  if (!fast_path)
    for (auto& frame : frames) fusion.Canonicalize(frame);
  fusion.Synchronize(points);
  return result;
}

template <typename BeforePublish, typename CommitMap>
bool ApplyCorrection(const AsyncLoopProposal& proposal, uint64_t& epoch,
                     const std::vector<StereoFrame>& frames,
                     const std::vector<Landmark>& points,
                     const std::vector<int>& keyframes, StereoMapFusion& fusion,
                     Relocalizer& relocalizer, LoopEvent& event,
                     AsyncLoopApplyTiming* timing,
                     std::shared_ptr<const StereoMapFusion>* committed_fusion,
                     BeforePublish before_publish, bool fast_path,
                     bool targeted_observers, bool pose_graph_only,
                     const StereoFactorFactory* mono_verification,
                     const std::vector<int>& archived_landmark_hosts,
                     CommitMap commit_map) {
  const Clock::time_point started = Clock::now();
  const Clock::time_point prepare_started = started;
  if (timing) *timing = {};
  auto finish = [&](bool applied) {
    if (timing) timing->total_ms = ElapsedMilliseconds(started);
    return applied;
  };

  if (frames.empty() || keyframes.empty()) {
    event.stage = "rejected";
    event.reason = "empty_correction_input";
    return finish(false);
  }
  std::vector<int> live_keyframes;
  live_keyframes.reserve(keyframes.size());
  int previous = -1;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (frames[i].id != static_cast<int>(i)) return finish(false);
    if (!frames[i].keyframe) continue;
    if (static_cast<int>(i) <= previous) return finish(false);
    live_keyframes.push_back(static_cast<int>(i));
    previous = static_cast<int>(i);
  }
  size_t subsequence = 0;
  for (const int id : keyframes) {
    while (subsequence < live_keyframes.size() &&
           live_keyframes[subsequence] != id)
      ++subsequence;
    if (subsequence == live_keyframes.size()) {
      event.stage = "rejected";
      event.reason = "graph_keyframes_not_in_live_map";
      return finish(false);
    }
  }
  if (!ValidProposal(proposal, epoch, live_keyframes, frames)) {
    event.stage = "rejected";
    event.reason = proposal.base_epoch == epoch ? "proposal_invalid"
                                               : "proposal_epoch_stale";
    return finish(false);
  }

  bool applied = false;
  try {
    applied = [&]() {
      StereoMapFusion candidate_fusion = fusion;

      std::unordered_map<int, size_t> proposal_index;
      proposal_index.reserve(proposal.keyframe_ids.size());
      for (size_t i = 0; i < proposal.keyframe_ids.size(); ++i)
        proposal_index.emplace(proposal.keyframe_ids[i], i);
      StereoGraphGeometry geometry;
      if (proposal.monocular) {
        const auto corrections = MonoCorrections(proposal, live_keyframes.size());
        geometry = PrepareMonocularGraphGeometry(
            live_keyframes, corrections, frames, points,
            proposal.mono_active_start_frame);
        if (proposal.based_on_live_poses) {
          const auto chart = [&](int id) {
            auto pose = CameraPoseToSim3(geometry.poses[id]);
            pose.scale = corrections.at(proposal_index.at(id)).scale;
            return pose;
          };
          if (!AcceptAsyncMonoLoopResidual(proposal.geometry,
                                            chart(proposal.geometry.reference),
                                            chart(proposal.geometry.current))) {
            event.stage = "rejected";
            event.reason = "live_mono_loop_residual_rejected";
            return false;
          }
        }
        if (mono_verification &&
            !RetainsMonoTrackingSupport(*mono_verification, frames, points,
                                         geometry, proposal.geometry.reference,
                                         proposal.geometry.current,
                                         proposal.mono_active_start_frame)) {
          event.stage = "rejected";
          event.reason = "mono_tracking_support_rejected";
          return false;
        }
      } else {
        std::vector<CameraPose> corrected;
        corrected.reserve(live_keyframes.size());
        const auto tail = Compose(Inverse(proposal.before_poses.back()),
                                  proposal.after_poses.back());
        for (size_t i = 0; i < live_keyframes.size(); ++i) {
          const auto& live = frames[live_keyframes[i]].pose;
          if (i == 0) {
            corrected.push_back(live);
          } else if (i < proposal.keyframe_ids.size()) {
            corrected.push_back(Compose(
                live, Compose(Inverse(proposal.before_poses[i]),
                              proposal.after_poses[i])));
          } else {
            corrected.push_back(Compose(live, tail));
          }
          if (!ValidPose(corrected.back())) return false;
        }
        if (proposal.based_on_live_poses &&
            !AcceptAsyncLoopResidual(
                proposal.geometry,
                corrected.at(proposal_index.at(proposal.geometry.reference)),
                corrected.at(proposal_index.at(proposal.geometry.current)))) {
          event.stage = "rejected";
          event.reason = "live_loop_residual_rejected";
          return false;
        }
        geometry = PrepareStereoGraphGeometry(
            live_keyframes, corrected, frames, points, archived_landmark_hosts);
      }
      std::vector<StereoFrame> candidate_frames;
      std::vector<Landmark> candidate_points;
      if (!pose_graph_only) {
        candidate_frames = frames;
        candidate_points.resize(points.size());
        InstallStereoGraphGeometry(geometry, candidate_frames,
                                   candidate_points);
        if (!proposal.monocular)
          PrepareFusion(proposal.geometry, candidate_frames, candidate_points,
                        candidate_fusion, fast_path, targeted_observers);
      } else {
        if (candidate_fusion.HasAliases())
          candidate_fusion.Synchronize(geometry.points);
        candidate_frames.resize(frames.size());
        for (size_t i = 0; i < frames.size(); ++i) {
          candidate_frames[i].id = frames[i].id;
          candidate_frames[i].pose = geometry.poses[i];
        }
      }
      std::vector<CameraPose> candidate_cache_poses =
          relocalizer.PreparePoses(candidate_frames);
      LoopEvent candidate_event =
          MakeEvent(proposal, frames[proposal.geometry.current].pose,
                    candidate_frames[proposal.geometry.current].pose);
      std::shared_ptr<const StereoMapFusion> candidate_fusion_snapshot;
      if (committed_fusion)
        candidate_fusion_snapshot =
            std::make_shared<const StereoMapFusion>(candidate_fusion);
      try {
        before_publish(frames, candidate_frames, geometry.poses);
      } catch (const std::invalid_argument& error) {
        throw std::runtime_error(
            std::string("Async loop pre-publish callback failed: ") +
            error.what());
      }
      if (timing) timing->prepare_ms = ElapsedMilliseconds(prepare_started);

      const Clock::time_point publish_started = Clock::now();
      if (!commit_map(candidate_frames, candidate_points, geometry)) {
        event.stage = "rejected";
        event.reason = "commit_failed";
        return false;
      }
      fusion.Swap(candidate_fusion);
      relocalizer.CommitPoses(candidate_cache_poses);
      using std::swap;
      swap(event, candidate_event);
      ++epoch;
      if (committed_fusion)
        *committed_fusion = std::move(candidate_fusion_snapshot);
      if (timing) timing->publish_ms = ElapsedMilliseconds(publish_started);
      return true;
    }();
  } catch (const std::invalid_argument& error) {
    event.stage = "rejected";
    event.reason = std::string("geometry_invalid: ") + error.what();
    if (timing) timing->prepare_ms = ElapsedMilliseconds(prepare_started);
    return finish(false);
  }
  if (!applied && timing)
    timing->prepare_ms = ElapsedMilliseconds(prepare_started);
  return finish(applied);
}
}  // namespace

bool ApplyAsyncLoopCorrection(
    const AsyncLoopProposal& proposal, uint64_t& epoch,
    std::vector<StereoFrame>& frames, std::vector<Landmark>& points,
    const std::vector<int>& keyframes, StereoMapFusion& fusion,
    Relocalizer& relocalizer, LoopEvent& event, AsyncLoopApplyTiming* timing,
    std::shared_ptr<const StereoMapFusion>* committed_fusion,
    const AsyncLoopBeforePublish& before_publish, bool fast_path,
    bool targeted_observers) {
  LoopEvent candidate_event;
  const bool applied = ApplyCorrection(
      proposal, epoch, frames, points, keyframes, fusion, relocalizer, candidate_event,
      timing, committed_fusion,
      [&](const auto& before, const auto& after, const auto&) {
        if (before_publish) before_publish(before, after);
      },
      fast_path, targeted_observers, false, nullptr, {},
      [&](auto& candidate_frames, auto& candidate_points, const auto&) {
        frames.swap(candidate_frames);
        points.swap(candidate_points);
        return true;
      });
  if (applied) event = std::move(candidate_event);
  return applied;
}

bool ApplyAsyncLoopCorrection(
    const AsyncLoopProposal& proposal, uint64_t& epoch,
    LocalMappingBackend& owner, StereoMapFusion& fusion,
    Relocalizer& relocalizer, LoopEvent& event, AsyncLoopApplyTiming* timing,
    std::shared_ptr<const StereoMapFusion>* committed_fusion,
    const AsyncLoopBeforeGeometryPublish& before_publish) {
  const auto token = owner.CurrentToken();
  const auto map = owner.Read();
  if (const char* reason = InvalidLoopSource(proposal, token, map.frames)) {
    event.stage = "rejected";
    event.reason = reason;
    if (timing) *timing = {};
    return false;
  }
  try {
    owner.LoadLoopArchiveEvidence(proposal.geometry.reference);
    owner.LoadLoopArchiveEvidence(proposal.geometry.current);
  } catch (const std::runtime_error&) {
    event.stage = "rejected";
    event.reason = "loop_archive_unavailable";
    if (timing) *timing = {};
    return false;
  }
  const auto& archived_hosts = owner.ArchivedLandmarkHosts();
  std::vector<int> canonical_hosts;
  if (!archived_hosts.empty() && fusion.HasAliases()) {
    canonical_hosts.resize(map.points.size(), -1);
    for (size_t point = 0; point < archived_hosts.size(); ++point) {
      const int host = archived_hosts[point];
      if (host < 0) continue;
      auto& representative_host =
          canonical_hosts.at(fusion.Representative(static_cast<int>(point)));
      if (representative_host < 0 || host < representative_host)
        representative_host = host;
    }
  }
  return ApplyCorrection(
      proposal, epoch, map.frames, map.points, map.keyframes, fusion,
      relocalizer, event, timing, committed_fusion,
      [&](const auto& before, const auto&, const auto& poses) {
        if (before_publish) before_publish(before, poses);
      },
      false, false, true, proposal.monocular ? &owner.FactorFactory() : nullptr,
      canonical_hosts.empty() ? archived_hosts : canonical_hosts,
      [&](auto&, auto&, const auto& geometry) {
        return owner.CommitGlobalGeometry(token, geometry);
      });
}

LoopFusionStatus ApplyAsyncLoopFusion(
    const LoopGeometryResult& geometry, LocalMappingBackend& owner,
    StereoMapFusion& fusion,
    std::shared_ptr<const StereoMapFusion>& committed_fusion, bool fast_path,
    bool targeted_observers) {
  const auto token = owner.CurrentToken();
  const auto map = owner.Read();
  auto frames = map.frames;
  auto points = map.points;
  auto candidate = fusion;
  std::optional<std::vector<Observation>> reference_archive, current_archive;
  try {
    reference_archive = owner.LoadLoopArchiveEvidence(geometry.reference);
    current_archive = owner.LoadLoopArchiveEvidence(geometry.current);
  } catch (const std::runtime_error&) {
    return LoopFusionStatus::kFailed;
  }
  const bool archived = reference_archive || current_archive;
  const auto* reprojection =
      (archived || owner.UsesRawImages()) ? &owner.FactorFactory() : nullptr;
  try {
    if (reference_archive)
      frames.at(geometry.reference).observations =
          std::move(*reference_archive);
    if (current_archive)
      frames.at(geometry.current).observations = std::move(*current_archive);
    const auto result = PrepareFusion(
        geometry, frames, points, candidate, fast_path, targeted_observers,
        reprojection, owner.ArchivedObservationPoints());
    if (result.merged == 0 && result.added == 0)
      return LoopFusionStatus::kUnchanged;
    // The decoded endpoint payload is evidence only. The archive keeps its
    // original IDs, which future readers resolve through the fusion aliases.
    if (reference_archive)
      std::vector<Observation>().swap(frames[geometry.reference].observations);
    if (current_archive)
      std::vector<Observation>().swap(frames[geometry.current].observations);
    auto snapshot = std::make_shared<const StereoMapFusion>(candidate);
    if (!owner.CommitGlobalCorrection(token, frames, points))
      return LoopFusionStatus::kFailed;
    fusion.Swap(candidate);
    committed_fusion = std::move(snapshot);
    return LoopFusionStatus::kCommitted;
  } catch (const std::invalid_argument&) {
    return LoopFusionStatus::kFailed;
  }
}

}  // namespace keyframe
