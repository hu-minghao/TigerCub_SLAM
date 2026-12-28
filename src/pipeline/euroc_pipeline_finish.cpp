#include "tiger_vslam/euroc_pipeline_finish.h"
#include "../map/vi_map_session.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/aliases.h"
#include "tiger_vslam/euroc_pipeline_updates.h"
#include "tiger_vslam/final_loop_refinement.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/landmark_quality_report.h"
#include "tiger_vslam/local_ba_controller.h"
#include "tiger_vslam/local_mapping_worker.h"
#include "tiger_vslam/long_term_map.h"
#include "tiger_vslam/map_export.h"
#include "tiger_vslam/stereo.h"
#include "tiger_vslam/stereo_archive.h"
#include "tiger_vslam/stereo_direct.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/trajectory_output.h"
#include "tiger_vslam/vislam_calibration.h"

namespace keyframe {
namespace {
using Clock = std::chrono::steady_clock;

bool FinishOwnedMap(const EurocPipelineFinishContext& c,
                    LocalMapWriteView writable,
                    const LandmarkOriginSnapshot& origins,
                    const std::shared_ptr<const AliasRevision>& local_aliases,
                    double async_drain_ms, bool final_loop_committed) {
  bool changed = false;
  double ordinary_refine_ms = 0;
  auto& dataset = c.dataset;
  auto& output = c.output;
  auto& config = c.config;
  auto& hooks = c.hooks;
  auto& reader = c.reader;
  auto& optimizer = c.optimizer;
  auto& frames = writable.frames;
  auto& points = writable.points;
  auto& keyframes = writable.keyframes;
  auto& relocalizer = c.relocalizer;
  auto& async_session = c.async_session;
  auto& telemetry = c.telemetry;
  auto& started = c.started;
  auto& count = c.count;
  auto& local_map_observations = c.local_map_observations;
  auto& cycle_stats = c.cycle_stats;
  auto& geometry = c.geometry;
  auto& session = c.session;
  ObservationPublisher publisher(session, geometry, c.noise);
  for (auto& published : frames) publisher.Stamp(published);
  const auto capture_stage = [&](const std::string& stage) {
    if (c.diagnostics)
      c.diagnostics->CaptureStage(stage, true, frames, points, session,
                                  *geometry, *c.noise);
  };
  if (config.photometric_bundle) {
    if (hooks.stage) hooks.stage("photometric_ba", 0, config.global_iterations);
    changed |= PhotometricBundle(reader.camera())
                   .Optimize(
                       frames, points, keyframes,
                       [&](int id) { return reader.Read(id); },
                       config.global_iterations, hooks.optimization_checkpoint);
    capture_stage("post_photometric");
    std::cout << "Refining ordinary frames against final map" << std::endl;
    const auto refine_started = Clock::now();
    for (auto& frame : frames) {
      if (hooks.stage) hooks.stage("refining", frame.id, count);
      if (hooks.optimization_checkpoint) hooks.optimization_checkpoint();
      if (frame.keyframe) continue;
      const auto previous_pose = frame.pose;
      const auto previous_observations = frame.observations.size();
      frame.pose = Compose(frame.from_anchor, frames[frame.anchor].pose);
      if (!optimizer.Track(frame, points)) {
        throw std::runtime_error("Final pose refinement failed at " +
                                 std::to_string(frame.id));
      }
      changed |= frame.pose.rotation != previous_pose.rotation ||
                 frame.pose.translation != previous_pose.translation ||
                 frame.observations.size() != previous_observations;
    }
    ordinary_refine_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - refine_started)
            .count();
    capture_stage("post_refine");
  }
  if (async_session && config.photometric_bundle)
    changed |= SynchronizePointAliases(writable, async_session->fusion());
  if (c.gravity_from_map) {
    // Change the gauge atomically after all asynchronous writers drain.
    // Relative anchor transforms and camera-space observations are invariant.
    const auto map_from_gravity = Inverse(*c.gravity_from_map);
    for (auto& frame : frames)
      frame.pose = Compose(frame.pose, map_from_gravity);
    for (auto& point : points)
      point.position = c.gravity_from_map->Transform(point.position);
    changed = true;
    std::vector<StereoFrame> startup_frames;
    // Use the same body frame, metric scale and map revision on both sides
    // of the batch solve. A published odometry sample is not its input.
    const auto body_rows = [&] {
      auto rows = CaptureTrajectoryPoseRows(frames);
      for (const auto& earlier : startup_frames)
        rows.at(earlier.id) = CaptureTrajectoryPoseRow(earlier);
      for (auto& row : rows) {
        row.pose.translation *= c.metric_scale;
        row.pose = Compose(c.body_from_camera, row.pose);
      }
      return rows;
    };
    if (c.batch_seed) {
      if (config.record_online_odometry)
        WriteTrajectoryFiles(output, "pre_batch_imu.csv", "pre_batch_imu.tum",
                             body_rows(), Matrix3::Identity());
      if (hooks.stage)
        hooks.stage("inertial_ba", 0,
                    config.global_iterations * config.inertial_rounds);
      auto solution = SolveInertialBatch(reader, dataset, output, frames, points, config,
                                         c.batch_seed->stationary,
                                         hooks.optimization_checkpoint,
                                         &c.batch_seed->calibration, c.batch_seed->loops);
      startup_frames = std::move(solution.startup_frames);
      for (auto& frame : frames)
        if (!frame.keyframe)
          frame.from_anchor =
              Compose(frame.pose, Inverse(frames.at(frame.anchor).pose));
      if (async_session)
        SynchronizePointAliases(writable, async_session->fusion());
      capture_stage("post_inertial");
    }
    auto rows = body_rows();
    if (config.monocular) {
      // Change units only after the last visual/loop update. The body
      // trajectory above already includes the physical, unscaled lever arm.
      for (auto& frame : frames) {
        frame.pose.translation *= c.metric_scale;
        frame.from_anchor.translation *= c.metric_scale;
      }
      for (auto& point : points) point.position *= c.metric_scale;
    }
    WriteTrajectoryFiles(output, "trajectory_imu.csv", "trajectory_imu.tum",
                         rows, Matrix3::Identity());
    // Use the same metric body poses, including any recovered startup frames.
    if (c.prior_session) c.prior_session->SetBodyTrajectory(std::move(rows));
  } else if (config.online_vislam && config.monocular) {
    throw std::runtime_error("Monocular VI could not establish observable metric scale and gravity");
  } else if (config.online_vislam && config.inertial_adjustment) {
    throw std::runtime_error("Final VISLAM BA requires gravity initialization");
  } else if (config.online_vislam) {
    std::cerr << "VISLAM gravity initialization unavailable, exporting visual "
                 "map coordinates only" << std::endl;
  }
  if (config.save_map) {
    SaveStereoArchive(output / "visual_map.bin", frames, points);
    const auto long_term =
        BuildMapBundle(reader.camera(), reader.rectification(), frames, points,
                       keyframes, relocalizer, ResolveMapVocabularyPath(config),
                       geometry, !async_session, local_aliases, c.session);
    LongTermMapWriter::Save(output / "long_term_map.bin", c.session, *long_term,
                            c.noise ? c.noise->version() : std::string{});
  } else if (config.save_long_term_map) {
    const auto long_term =
        BuildLongTermMapBundle(reader.camera(), reader.rectification(), frames,
                               points, relocalizer, geometry, c.session);
    LongTermMapWriter::Save(output / "long_term_map.bin", c.session, long_term,
                            c.noise ? c.noise->version() : std::string{});
  }
  if (config.inertial_adjustment && !config.online_vislam) {
    if (hooks.stage)
      hooks.stage("inertial_ba", 0,
                  config.global_iterations * config.inertial_rounds);
    changed |= OptimizeStereoInertial(reader, dataset, output, frames, points,
                                      config, hooks.optimization_checkpoint);
    capture_stage("post_inertial");
  }
  if (hooks.map_ready) {
    hooks.map_ready(BuildMapBundle(reader.camera(), reader.rectification(),
                                   frames, points, keyframes, relocalizer,
                                   ResolveMapVocabularyPath(config), geometry,
                                   !async_session, local_aliases, c.session));
  }
  if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
  WriteTrajectoryFiles(output, "trajectory.csv", "trajectory.tum", frames,
                       reader.rectification());
  const StereoFactorFactory quality_factory(reader.camera(), geometry, session,
                                            c.noise);
  const auto canonicalize = [&](int point) {
    if (local_aliases) point = local_aliases->Canonical(point);
    if (async_session) point = async_session->fusion().Representative(point);
    return point;
  };
  if (config.landmark_quality)
    WriteLandmarkQualityReport(
        output, config.profile_frontend, origins, frames, points,
        quality_factory, canonicalize, hooks.cancel_checkpoint,
        LandmarkWindowStart(keyframes, config.ba_window));
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  if (async_session)
    async_session->FinishMetrics(async_drain_ms, seconds * 1000.0);
  const StereoRunSummaryContext summary{
      config,
      reader.camera(),
      frames.size(),
      keyframes.size(),
      points.size(),
      seconds,
      local_map_observations,
      cycle_stats,
      !config.map_input.empty(),
      async_session,
      geometry,
      session,
      telemetry.local_ba_statistics(),
      c.local_ba ? c.local_ba->Statistics() : LocalBaScheduleStatistics{},
      config.keyframe_lifecycle_evaluation,
      c.keyframe_lifecycle,
      c.relocalizer.ResidentBytes(),
      ordinary_refine_ms,
      final_loop_committed,
      c.gravity_from_map.has_value(),
      c.metric_scale,
      SynchronizeReplayMapping(config, hooks), c.metric_loops,
      c.gravity_from_map.has_value() && c.batch_seed != nullptr,
      c.batch_seed ? c.batch_seed->calibration.batch_ground_height.value_or(0.) : 0.};
  WriteStereoRunSummary(output, summary);
  std::cout << "Completed " << frames.size() << " frames in " << seconds
            << " seconds; " << output << std::endl;
  return changed;
}
}  // namespace
void FinishEurocPipeline(const EurocPipelineFinishContext& c) {
  double async_drain_ms = 0;
  if (c.async_session) {
    const auto& checkpoint = c.hooks.optimization_checkpoint
                                 ? c.hooks.optimization_checkpoint
                                 : c.hooks.cancel_checkpoint;
    async_drain_ms = c.async_session->DrainAfterSavingFrontendSnapshot(
        c.output, c.backend, c.relocalizer, c.reader.rectification(),
        c.frontend_finished_ms, c.async_event_handler, checkpoint);
  }
  // A deferred window can rebuild against the final loop-corrected geometry.
  if (c.local_ba)
    c.local_ba->Finish(c.backend, c.hooks.cancel_checkpoint, c.telemetry);
  if (c.drain_landmark_creation) c.drain_landmark_creation();
  if (c.async_session)
    c.backend.SynchronizeLandmarkAliases(c.async_session->fusion());
  {
    const auto base = c.backend.Read();
    if (c.online_log) c.online_log->Finish();
    WriteTrajectoryFiles(c.output, "progress.csv", "progress.tum", base.frames,
                         c.reader.rectification());
    if (c.hooks.before_refinement) {
      // Freeze the same full revision as progress.csv after draining workers.
      // The last UI sample can be sparse or several revisions behind.
      const FinalMapTransform transform{
          c.gravity_from_map.value_or(CameraPose{}),
          c.gravity_from_map && c.config.monocular ? c.metric_scale : 1.,
          c.gravity_from_map.has_value() && !c.batch_seed};
      c.hooks.before_refinement(base.frames, transform);
    }
    if (c.config.save_map)
      SaveStereoArchive(c.output / "online_map.bin", base.frames, base.points);
    if (c.diagnostics)
      c.diagnostics->CaptureStage("post_local_mapping", true, base.frames,
                                  base.points, c.session, *c.geometry,
                                  *c.noise);
  }
  const bool final_loop_committed = RefineFinalLoopMap(c);
  const auto origins = c.backend.LandmarkOrigins();
  const auto local_aliases = c.backend.LocalLandmarkAliases();
  c.backend.ApplyLegacyUpdate(
      "pipeline finalization", [&](LocalMapWriteView writable) {
        return FinishOwnedMap(c, writable, origins, local_aliases,
                              async_drain_ms, final_loop_committed);
      });
  // Read the finalized map after observation reconciliation.
  const auto statistics = c.backend.ObservationStatistics();
  const auto token = c.backend.CurrentToken();
  std::ofstream index(c.output / "observation_index.json");
  if (!index) throw std::runtime_error("Cannot open observation index summary");
  index << "{\n  \"schema_version\": 1,\n  \"session\": " << token.session
        << ",\n  \"map_revision\": " << token.revision
        << ",\n  \"stored_frames\": " << statistics.stored_frames
        << ",\n  \"posting_entries\": " << statistics.posting_entries
        << ",\n  \"last_updated_frames\": " << statistics.last_updated_frames
        << ",\n  \"last_updated_observations\": "
        << statistics.last_updated_observations
        << ",\n  \"total_updated_frames\": " << statistics.total_updated_frames
        << ",\n  \"retired_landmarks\": " << c.backend.RetiredLandmarkCount()
        << "\n}\n";
  index.close();
  if (!index)
    throw std::runtime_error("Cannot write observation index summary");
  if (c.hooks.landmark_display)
    c.hooks.landmark_display(c.backend.SampleLandmarksForDisplay());
  if (c.hooks.finished || c.prior_session) {
    const auto map = c.backend.Read();
    if (c.prior_session)
      c.prior_session->Finish(map.frames, map.points, c.gravity_from_map.has_value(), c.hooks);
    if (c.hooks.finished) c.hooks.finished(map.frames, map.points, map.keyframes);
    if (c.prior_session)
      std::filesystem::rename(c.output / "run.vi-pending.json", c.output / "run.json");
  }
}
}  // namespace keyframe
