#include "tiger_vslam/async_loop_backend.h"
#include "tiger_vslam/background_budget.h"
#include "tiger_vslam/mono_loop_geometry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/stereo_loop_geometry.h"

namespace keyframe {
namespace {
using Clock = std::chrono::steady_clock;

double ElapsedMilliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void WriteMatchEvidence(const std::filesystem::path& output_path,
                        const LoopGeometryResult& geometry,
                        const LoopFeatures& reference,
                        const LoopFeatures& current) {
  std::filesystem::create_directories(output_path.parent_path());
  std::ofstream output(output_path);
  if (!output) throw std::runtime_error("Cannot write async loop evidence");
  output << "reference_feature,current_feature,reference_point,current_point,"
            "reference_u,reference_v,reference_right,reference_right_y,"
            "current_u,current_v,current_right,current_right_y\n"
         << std::setprecision(12);
  for (const auto& pair : geometry.pairs) {
    const Observation& ref = reference.observations.at(pair.reference_feature);
    const Observation& cur = current.observations.at(pair.current_feature);
    output << pair.reference_feature << ',' << pair.current_feature << ','
           << pair.reference_point << ',' << pair.current_point << ','
           << ref.pixel.x << ',' << ref.pixel.y << ',' << ref.right << ','
           << ref.right_y << ',' << cur.pixel.x << ',' << cur.pixel.y << ','
           << cur.right << ',' << cur.right_y << '\n';
  }
  output.flush();
  if (!output) throw std::runtime_error("Cannot finish async loop evidence");
}
}  // namespace

AsyncLoopBackend::AsyncLoopBackend(const Camera& camera,
                                   const StereoConfig& config,
                                   const StereoSequence& sequence,
                                   const std::filesystem::path& output_path,
                                   EventSink event_sink,
                                   std::shared_ptr<BackgroundBudget> budget)
    : camera_(camera),
      config_(config),
      reader_(sequence),
      output_path_(output_path),
      event_sink_(std::move(event_sink)),
      budget_(std::move(budget)),
      parallel_(budget_ ? 1 : config_.backend_threads),
      detector_(std::make_unique<GlobalLoopDetector>(
          camera_, config_.loop_vocabulary, &parallel_, config_.loop_features,
          config_.image_mode == StereoImageMode::kRawModel ? reader_.model()
                                                           : nullptr)),
      fusion_snapshot_(std::make_shared<const StereoMapFusion>()) {
  graph_.SetMonocular(config_.monocular, config_.ba_window);
  detector_->SetMonocular(config_.monocular);
  if (!event_sink_)
    throw std::invalid_argument("Async loop event sink is empty");
  std::filesystem::create_directories(output_path_);
  loop_profile_.open(output_path_ / "async_loop_profile.csv");
  if (!loop_profile_)
    throw std::runtime_error("Cannot write async loop profile");
  loop_profile_ << "frame_id,source_epoch,queue_wait_ms,read_ms,query_ms,"
                   "geometry_ms,pgo_ms,ack_wait_ms,work_ms,detected,"
                   "features_ms,vocabulary_ms,index_ms,detection_budget_skip\n"
                << std::setprecision(12);
  pose_graph_.open(output_path_ / "pose_graph.csv");
  if (!pose_graph_)
    throw std::runtime_error("Cannot write async pose graph log");
  pose_graph_ << "current,reference,nodes,odom_edges,loop_edges,usable,"
                 "initial_cost,final_cost,iterations,pgo_ms,base_epoch,"
                 "budget_exhausted\n"
              << std::setprecision(12);
  loop_consistency_.open(output_path_ / "loop_consistency.csv");
  if (!loop_consistency_)
    throw std::runtime_error("Cannot write loop consistency log");
  loop_consistency_ << "reference,current,evidence_reference,evidence_current,"
                       "source,status,translation_error_m,rotation_error_rad\n"
                    << std::setprecision(12);
}

bool AsyncLoopBackend::CheckLoopConsistency(
    const LoopGeometryResult& candidate, int reference_node, int current_node,
    const std::vector<CameraPose>& poses,
    const AsyncLoopWorker::Checkpoint& checkpoint) {
  const auto& ids = graph_.keyframe_ids();
  constexpr int kNeighborRadius = 8;
  const auto* nearby =
      FindNearbyCommittedLoop(graph_.edges(), reference_node, current_node);

  int reference = -1, current = -1;
  CameraPose supporting;
  const char* source = "unavailable";
  const int stride = config_.async_loop_keyframe_stride.value_or(1);
  if (nearby) {
    reference = nearby->from;
    current = nearby->to;
    supporting = Inverse(nearby->measurement);
    source = "committed_loop_edge";
  } else if (stride <= kNeighborRadius && reference_node >= stride &&
             detector_->HasFeatures(ids.at(reference_node - stride)) &&
             detector_->HasFeatures(ids.at(current_node - stride))) {
    reference = reference_node - stride;
    current = current_node - stride;
    auto lease = budget_ ? budget_->ReserveLoop() : BackgroundBudget::Lease{};
    const auto neighbor = VerifyStereoLoop(
        camera_, detector_->Features(ids.at(reference)),
        detector_->Features(ids.at(current)), *fusion_snapshot_, checkpoint,
        &parallel_,
        config_.image_mode == StereoImageMode::kRawModel ? reader_.model()
                                                         : nullptr);
    if (neighbor.accepted) {
      supporting = neighbor.current_from_reference;
      source = "neighbor_geometry";
    } else {
      reference = current = -1;
    }
  }
  auto& log = loop_consistency_;
  log << candidate.reference << ',' << candidate.current << ',';
  bool accepted = true;
  if (reference < 0) {
    log << ",," << source << ",no_evidence,,\n";
  } else {
    const auto comparison = CompareLoopEvidence(
        candidate.current_from_reference, supporting, poses.at(reference_node),
        poses.at(current_node), poses.at(reference), poses.at(current));
    accepted = comparison.consistent;
    log << ids[reference] << ',' << ids[current] << ',' << source << ','
        << (accepted ? "supported" : "conflict") << ','
        << comparison.translation_error_m << ','
        << comparison.rotation_error_rad << '\n';
  }
  log.flush();
  if (!log) throw std::runtime_error("Cannot write loop consistency evidence");
  return accepted;
}

void AsyncLoopBackend::Process(const AsyncLoopTask& task,
                               const AsyncLoopWorker::PublishProposal& publish,
                               const AsyncLoopWorker::Checkpoint& checkpoint) {
  const Clock::time_point started = Clock::now();
  double read_ms = 0.0;
  double query_ms = 0.0;
  double geometry_ms = 0.0;
  double pgo_ms = 0.0;
  double ack_wait_ms = 0.0;
  LoopQueryTiming query_timing;
  bool detected = false;
  bool detection_budget_skip = false;
  auto write_profile = [&] {
    loop_profile_ << task.frame.id << ',' << task.source_epoch << ','
                  << task.queue_wait_ms << ',' << read_ms << ',' << query_ms
                  << ',' << geometry_ms << ',' << pgo_ms << ',' << ack_wait_ms
                  << ',' << ElapsedMilliseconds(started) << ',' << detected
                  << ',' << query_timing.features_ms << ','
                  << query_timing.vocabulary_ms << ',' << query_timing.index_ms
                  << ',' << detection_budget_skip << '\n';
    loop_profile_.flush();
    if (!loop_profile_)
      throw std::runtime_error("Cannot write async loop profile row");
  };

  try {
    if (checkpoint) checkpoint();
    if (task.source_epoch > graph_.committed_epoch())
      throw std::invalid_argument("Async task comes from a future graph epoch");
    if (!task.frame.keyframe) {
      write_profile();
      return;
    }
    graph_.Remember(task);
    const int ordinal = static_cast<int>(graph_.keyframe_ids().size()) - 1;
    const int stride = config_.async_loop_keyframe_stride.value_or(1);
    if (ordinal % stride != 0) {
      write_profile();
      return;
    }
    if (task.DetectionIsOverBudget(
            config_.async_loop_max_queue_wait_ms.value_or(0),
            static_cast<size_t>(stride))) {
      detection_budget_skip = true;
      // The ordinal gap resets the detector's consecutive-hit streak.
      write_profile();
      return;
    }
    detected = true;

    StereoImages images;
    const Clock::time_point read_started = Clock::now();
    if (task.images && !task.images->left.empty() &&
        (config_.monocular || !task.images->right.empty())) {
      images = *task.images;
    } else {
      images = reader_.Read(task.frame.id);
    }
    read_ms = ElapsedMilliseconds(read_started);

    const Clock::time_point query_started = Clock::now();
    std::vector<LoopPlace> candidates;
    {
      auto lease = budget_ ? budget_->ReserveLoop() : BackgroundBudget::Lease{};
      candidates = detector_->QueryAndRemember(
          images, task.frame, ordinal, stride, &query_timing);
    }
    query_ms = ElapsedMilliseconds(query_started);
    if (candidates.empty()) {
      LoopEvent event;
      event.current = task.frame.id;
      event.stage = "query";
      event.reason = "no_candidate";
      RecordEvent(event);
      write_profile();
      return;
    }

    for (const LoopPlace& place : candidates) {
      if (checkpoint) checkpoint();
      const Clock::time_point geometry_started = Clock::now();
      const LoopFeatures& reference_features = detector_->Features(place.frame);
      const LoopFeatures& current_features = detector_->Features(task.frame.id);
      const auto capture_live = [&](bool mono) {
        AsyncLoopProposal request;
        request.base_epoch = graph_.committed_epoch();
        request.keyframe_ids = graph_.keyframe_ids();
        request.request_live_poses = true;
        request.monocular = mono;
        if (mono) {
          for (size_t i = 0; i < request.mono_endpoints.size(); ++i) {
            const auto& features = i == 0 ? reference_features : current_features;
            auto& endpoint = request.mono_endpoints[i];
            endpoint.frame = features.frame;
            for (const auto& observation : features.observations)
              endpoint.points.push_back(observation.point);
          }
        }
        const auto requested = Clock::now();
        auto live = publish(std::move(request));
        ack_wait_ms += ElapsedMilliseconds(requested);
        return live;
      };
      AsyncLoopAck live;
      LoopGeometryResult geometry;
      if (config_.monocular) {
        live = capture_live(true);
        if (live.live_poses.size() != graph_.keyframe_ids().size() ||
            live.mono_camera_points[0].size() != reference_features.observations.size() ||
            live.mono_camera_points[1].size() != current_features.observations.size())
          continue;
        auto reference = reference_features;
        auto current = current_features;
        auto update_geometry = [](LoopFeatures& features, std::vector<Vector3>& points) {
          features.camera_points = std::move(points);
          features.depth_valid.resize(features.camera_points.size());
          for (size_t i = 0; i < features.camera_points.size(); ++i)
            features.depth_valid[i] = features.camera_points[i].allFinite() &&
                                      features.camera_points[i].squaredNorm() > 1e-6;
        };
        update_geometry(reference, live.mono_camera_points[0]);
        update_geometry(current, live.mono_camera_points[1]);
        geometry = VerifyMonoSim3Loop(reference, current, .05, 300, 15,
                                      &reader_.model()->rig().left());
      } else {
        auto lease = budget_ ? budget_->ReserveLoop() : BackgroundBudget::Lease{};
        geometry = VerifyStereoLoop(
            camera_, reference_features, current_features, *fusion_snapshot_,
            checkpoint, &parallel_,
            config_.image_mode == StereoImageMode::kRawModel ? reader_.model()
                                                             : nullptr);
      }
      geometry_ms += ElapsedMilliseconds(geometry_started);

      LoopEvent event;
      event.reference = place.frame;
      event.current = task.frame.id;
      event.score = place.score;
      event.matches = geometry.matches;
      event.inliers = geometry.inliers;
      event.reason = geometry.reason;
      event.constraint = geometry.constraint;
      const auto& source = config_.monocular ? live.live_source : task.source;
      event.constraint.session = source.session;
      event.constraint.map_revision = source.revision;
      event.constraint.geometry_generation = source.geometry_generation;
      event.constraint.camera_version = source.calibration_version;
      event.match_pixels = geometry.match_pixels;
      if (!geometry.accepted) {
        event.stage = "rejected";
        RecordEvent(event);
        continue;
      }
      if (!config_.monocular) live = capture_live(false);
      const auto& snapshot = live.live_poses;
      if (snapshot.size() != graph_.keyframe_ids().size()) {
        event.stage = "rejected";
        event.reason = "loop_pose_snapshot_unavailable";
        RecordEvent(event);
        continue;
      }
      const auto consistency_started = Clock::now();
      const bool consistent = config_.monocular || CheckLoopConsistency(
          geometry, place.ordinal, ordinal, snapshot, checkpoint);
      geometry_ms += ElapsedMilliseconds(consistency_started);
      if (!consistent) {
        event.stage = "rejected";
        event.reason = "loop_neighbor_geometry_conflict";
        RecordEvent(event);
        continue;
      }
      const Clock::time_point pgo_started = Clock::now();
      PreparedAsyncLoopGraph prepared = [&] {
        auto lease = budget_ ? budget_->ReserveLoop() : BackgroundBudget::Lease{};
        return graph_.PrepareLoop(geometry, place.score, checkpoint, source,
                                  &snapshot, config_.async_pgo_time_ms);
      }();
      const double candidate_pgo_ms = ElapsedMilliseconds(pgo_started);
      pgo_ms += candidate_pgo_ms;
      const StereoPoseGraphResult& solve = prepared.proposal().solve;
      pose_graph_ << task.frame.id << ',' << place.frame << ','
                  << graph_.keyframe_ids().size() << ','
                  << graph_.keyframe_ids().size() - 1 << ','
                  << graph_.edges().size() -
                         (graph_.keyframe_ids().size() - 1) +
                         (prepared.usable() ? 1 : 0)
                  << ',' << (solve.usable ? "true" : "false") << ',';
      if (std::isfinite(solve.initial_cost)) pose_graph_ << solve.initial_cost;
      pose_graph_ << ',';
      if (std::isfinite(solve.final_cost)) pose_graph_ << solve.final_cost;
      pose_graph_ << ',' << solve.iterations << ',' << candidate_pgo_ms << ','
                  << graph_.committed_epoch() << ',' << solve.budget_exhausted
                  << '\n';
      pose_graph_.flush();
      if (!pose_graph_)
        throw std::runtime_error("Cannot write async pose graph row");

      if (!prepared.usable()) {
        event.stage = "rejected";
        event.reason = solve.usable ? prepared.proposal().constraint.reason
                       : solve.budget_exhausted ? "graph_budget_exhausted"
                                                : "graph_solve_rejected";
        event.initial_cost = solve.initial_cost;
        event.final_cost = solve.final_cost;
        event.iterations = solve.iterations;
        event.iteration_limit = 50;
        RecordEvent(event);
        continue;
      }

      const Clock::time_point ack_started = Clock::now();
      AsyncLoopAck acknowledgement = publish(prepared.proposal());
      const double candidate_ack_wait_ms = ElapsedMilliseconds(ack_started);
      ack_wait_ms += candidate_ack_wait_ms;
      if (!acknowledgement.accepted) {
        LoopEvent rejected = std::move(acknowledgement.event);
        rejected.reference = place.frame;
        rejected.current = task.frame.id;
        rejected.score = place.score;
        rejected.accepted = false;
        if (rejected.stage.empty()) rejected.stage = "rejected";
        if (rejected.reason.empty()) rejected.reason = "frontend_rejected";
        RecordEvent(rejected);
        continue;
      }
      if (!acknowledgement.fusion_snapshot)
        throw std::runtime_error("Accepted async ACK has no fusion snapshot");
      if (!graph_.Commit(prepared, acknowledgement))
        throw std::logic_error("Accepted async ACK cannot commit graph state");
      fusion_snapshot_ = std::move(acknowledgement.fusion_snapshot);
      detector_->Accepted(ordinal);
      RecordEvent(acknowledgement.event);
      WriteMatchEvidence(output_path_ / "loops" /
                             std::to_string(task.frame.id) / "matches.csv",
                         geometry, detector_->Features(place.frame),
                         detector_->Features(task.frame.id));
      break;
    }
    write_profile();
  } catch (...) {
    write_profile();
    throw;
  }
}

void AsyncLoopBackend::RecordEvent(const LoopEvent& event) const {
  event_sink_(event);
}

}  // namespace keyframe
