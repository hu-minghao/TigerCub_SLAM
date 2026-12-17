#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <stdexcept>

#include "tiger_vslam/async_loop_session.h"
#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/euroc_keyframe_mapping.h"
#include "tiger_vslam/euroc_long_term_pipeline.h"
#include "tiger_vslam/euroc_pipeline_finish.h"
#include "tiger_vslam/euroc_pipeline_updates.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/image_input_log.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/local_ba_controller.h"
#include "tiger_vslam/local_mapping_worker.h"
#include "tiger_vslam/map_export.h"
#include "tiger_vslam/mono_initializer.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/runtime_cancellation.h"
#include "tiger_vslam/stereo.h"
#include "tiger_vslam/stereo_anchor.h"
#include "tiger_vslam/stereo_archive.h"
#include "tiger_vslam/stereo_direct.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_joint.h"
#include "tiger_vslam/stereo_keyframe.h"
#include "tiger_vslam/stereo_local_map.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/stereo_run_summary.h"
#include "tiger_vslam/stereo_support.h"
#include "tiger_vslam/stereo_temporal_cycle.h"
#include "tiger_vslam/stereo_triangulation.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
static void ProcessStereo(const StereoSequence& reader,
                          const std::filesystem::path& dataset,
                          const std::filesystem::path& output,
                          const StereoConfig& config,
                          const PipelineHooks& hooks) {
  using Stage = FrontendStage;
  const bool raw = config.image_mode == StereoImageMode::kRawModel;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  const SessionId session = NewObservationSession();
  auto noise = std::make_shared<const ObservationNoise>(
      config.pixel_noise, raw ? "raw_sensor_pixel" : "rectified_pixel");
  ObservationPublisher publisher(session, geometry, noise);
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, session, noise);
  const auto raw_context = raw ? reader.model() : nullptr;
  cv::setNumThreads(config.cv_threads);
  cv::setRNGSeed(7);
  std::filesystem::create_directories(output);
  {
    std::ofstream pending(output / "run.json");
    if (!pending) throw std::runtime_error("Cannot write run manifest");
    pending << "{\"completed\":false}\n";
  }
  std::filesystem::remove(output / "final_loop_refinement.json");
  for (const auto* stage : {"final_loop_graph_candidate", "post_final_loop"}) {
    const auto directory = output / "optimization_stages" / stage;
    for (const auto* file : {"trajectory.csv", "trajectory.tum", "stage.json"})
      std::filesystem::remove(directory / file);
    if (std::filesystem::is_directory(directory) &&
        std::filesystem::is_empty(directory))
      std::filesystem::remove(directory);
  }
  if (!config.long_term_map_input.empty()) {
    ProcessLongTermLocalization(reader, output, config, hooks, geometry, noise,
                                factory, session);
    return;
  }
  // Invalidate this run's diagnostics before any work or cancellation callback.
  // Single-entry removal preserves unexpected nonempty directories and reports
  // their cleanup failure instead of deleting their contents.
  for (const auto* name :
       {"landmark_quality.json", "landmark_quality.json.pending",
        "landmark_quality.csv", "landmark_maintenance.csv"})
    std::filesystem::remove(output / name);
  if (const auto& rolling_shutter = reader.rollingShutter()) {
    const auto& timestamps = reader.timestamps();
    std::vector<double> shifts;
    shifts.reserve(timestamps.size() * 2);
    int covered = 0;
    const int sides = reader.monocular() ? 1 : 2;
    for (const int64_t stamp : timestamps) {
      if (stamp >= rolling_shutter->firstTimestampNs() &&
          stamp <= rolling_shutter->lastTimestampNs())
        ++covered;
      for (int side = 0; side < sides; ++side)
        shifts.push_back(rolling_shutter->MaxPixelShift(side, stamp));
    }
    std::sort(shifts.begin(), shifts.end());
    const auto percentile = [&](double q) {
      if (shifts.empty()) return 0.0;
      const size_t index = std::min(
          shifts.size() - 1, static_cast<size_t>(q * (shifts.size() - 1)));
      return shifts[index];
    };
    std::ofstream summary(output / "rs_summary.json");
    if (summary) {
      summary << std::setprecision(10);
      summary << "{\"enabled\":true,\"row_delay_s\":["
              << rolling_shutter->rowDelay(0);
      if (sides > 1) summary << "," << rolling_shutter->rowDelay(1);
      summary << "],\"time_offset_s\":[" << rolling_shutter->timeOffset(0);
      if (sides > 1) summary << "," << rolling_shutter->timeOffset(1);
      summary << "],\"imu_samples\":" << rolling_shutter->imuSamples()
              << ",\"frames\":" << timestamps.size()
              << ",\"imu_coverage_frames\":" << covered
              << ",\"max_pixel_shift\":{\"median\":" << percentile(.5)
              << ",\"p90\":" << percentile(.9)
              << ",\"max\":" << (shifts.empty() ? 0.0 : shifts.back())
              << "}}\n";
    }
    std::cout << "rolling_shutter: row_delay_s=" << rolling_shutter->rowDelay(0)
              << " time_offset_s=" << rolling_shutter->timeOffset(0)
              << " imu_samples=" << rolling_shutter->imuSamples()
              << " frames=" << timestamps.size() << " covered=" << covered
              << " max_shift_px(med/p90/max)=" << percentile(.5) << "/"
              << percentile(.9) << "/" << (shifts.empty() ? 0.0 : shifts.back())
              << std::endl;
  }
  const auto started = std::chrono::steady_clock::now();
  std::unique_ptr<StereoSupportLog> support_log;
  if (config.support_diagnostics)
    support_log = std::make_unique<StereoSupportLog>(
        reader.camera(), output / "stereo_support.csv");
  std::ofstream budget_log(output / "tracking_budget.csv");
  if (!budget_log) throw std::runtime_error("Cannot write tracking budget log");
  budget_log
      << "frame,map_revision,geometry_generation,reference_timestamp,"
         "snapshot_frames,snapshot_points,snapshot_observations,"
         "observations_dropped,projection_attempts,added_observations,"
         "skipped_hosts,truncated,soft_time_exceeded,quality_ranked_frames,"
         "orb_appearance_compared,orb_appearance_rejected,orb_corners_"
         "redetected,"
         "orb_anchor_changes,orb_geometry_retained,"
         "track_ray_checked,track_ray_rejected,track_ray_right_cleared,"
         "track_ray_bypassed\n";
  const auto write_budget = [&](const TrackingResult& result) {
    const auto& w = result.work;
    budget_log << result.frame.id << "," << result.map_version.value_or(0)
               << "," << result.geometry_generation.value_or(0) << ","
               << result.reference_timestamp.value_or(0) << ","
               << w.snapshot_frames << "," << w.snapshot_points << ","
               << w.snapshot_observations << "," << w.observations_dropped
               << "," << w.projection_attempts << "," << w.added_observations
               << "," << w.skipped_hosts << "," << w.truncated << ","
               << w.soft_time_exceeded << "," << w.quality_ranked_frames << ","
               << w.orb_appearance_compared << "," << w.orb_appearance_rejected
               << "," << w.orb_corners_redetected << "," << w.orb_anchor_changes
               << "," << w.orb_geometry_retained << "," << w.track_ray_checked
               << "," << w.track_ray_rejected << ","
               << w.track_ray_right_cleared << "," << w.track_ray_bypassed
               << "\n";
    budget_log.flush();
  };
  std::unique_ptr<PipelineDiagnostics> diagnostics_log;
  if (config.record_optimization_stages)
    diagnostics_log = std::make_unique<PipelineDiagnostics>(
        output, reader.rectification(), started);
  PipelineHooks mapping_hooks = hooks;
  mapping_hooks.tracking = [&](const TrackingResult& result) {
    if (diagnostics_log) diagnostics_log->Record(result);
    write_budget(result);
    if (hooks.tracking) hooks.tracking(result);
  };
  std::shared_ptr<GyroRotation> gyro_rotation;
  if (config.track_ray_check && config.track_ray_use_imu && !dataset.empty())
    gyro_rotation =
        LoadGyroRotation(dataset, reader.body_from_camera());
  if (gyro_rotation)
    std::cout << "track_ray_rotation=imu samples=" << gyro_rotation->samples()
              << " bias=" << gyro_rotation->gyroBias().transpose()
              << " source=" << gyro_rotation->biasSource()
              << " time_offset_ms=" << gyro_rotation->timeOffsetSeconds() * 1e3
              << std::endl;
  FeatureParallelExecutor feature_pool(config.frontend_threads);
  FrameTracker tracker(reader.camera(), config, &feature_pool, raw_context,
                       factory, gyro_rotation);
  auto& frontend = tracker.frontend();
  auto& optimizer = tracker.optimizer();
  auto& relocalizer = tracker.relocalizer();
  FrontendTelemetry telemetry(output, config.profile_frontend);
  const auto measure = [&telemetry](Stage stage, auto&& callable) {
    return telemetry.Measure(stage, std::forward<decltype(callable)>(callable));
  };
  std::unique_ptr<OnlineOdometryLog> online_log;
  if (config.record_online_odometry)
    online_log =
        std::make_unique<OnlineOdometryLog>(output, reader.rectification());
  JointStereoOptimizer joint_optimizer(reader.camera(), factory);
  int local_map_observations = 0;
  TemporalCycleStatistics cycle_stats;
  LocalMappingWorker mapping_worker(
      reader.camera(), config, session, factory, output,
      LocalMappingWorkerMode::kDedicatedThread, &reader, dataset, hooks,
      &relocalizer, &telemetry);
  const auto ready = mapping_worker.WaitResult();
  if (!ready)
    throw std::runtime_error("Local mapping worker did not become ready");
  if (std::holds_alternative<CancelledResult>(*ready)) throw Cancelled{};
  if (const auto* failure = std::get_if<FailureResult>(&*ready))
    failure->Rethrow();
  if (!std::holds_alternative<ReadyResult>(*ready))
    throw std::logic_error("Unexpected result during local mapping startup");
  uint64_t map_read_request = 0;
  const auto read_map = [&](ReadMapMessage message) {
    message.request_id = ++map_read_request;
    if (mapping_worker.Submit(std::move(message)) !=
        LocalMappingSubmit::kAccepted)
      throw std::runtime_error("Local mapping map read was rejected");
    auto result = mapping_worker.WaitResult();
    if (result && std::holds_alternative<CancelledResult>(*result))
      throw Cancelled{};
    if (!result || std::holds_alternative<FailureResult>(*result))
      throw std::runtime_error("Local mapping map read failed");
    if (!std::holds_alternative<MapReadResult>(*result))
      throw std::logic_error("Unexpected result for map read");
    auto value = std::get<MapReadResult>(std::move(*result));
    if (value.request_id != message.request_id)
      throw std::logic_error("Local mapping map read id mismatch");
    return value;
  };
  mapping_worker.Run([&](LocalMappingBackend&) {
    mapping_worker.OpenKeyframeEvents(output, hooks.keyframe);
  });
  const int feature_target = std::min(EffectiveFeatureTarget(config),
                                      config.tracking_budget.max_observations);
  const int policy_target =
      config.monocular
          ? feature_target
          : (config.realtime_priority.value_or(false) ? feature_target : 1200);
  KeyframePolicy keyframe_policy(reader.camera(), raw_context, policy_target,
                                 config.monocular);
  std::unique_ptr<CrossKeyframeTracker> cross_keyframe;
  if (config.cross_keyframe_landmarks.value_or(false) ||
      config.cross_keyframe_association)
    cross_keyframe = std::make_unique<CrossKeyframeTracker>();
  std::ofstream landmark_maintenance;
  if (cross_keyframe || config.model_multiview) {
    landmark_maintenance.open(output / "landmark_maintenance.csv");
    if (!landmark_maintenance)
      throw std::runtime_error("Cannot open landmark maintenance log");
    landmark_maintenance
        << "keyframe,host_candidates,neighborhood_scans,match_attempts,"
           "matches,triangulated,created,host_cursor,creation_budget_exhausted,"
           "association_hosts,association_neighborhood_scans,association_point_"
           "scans,association_attempts,"
           "association_matches,linked,association_cursor,association_budget_"
           "exhausted,"
           "multiview_hosts,multiview_neighborhood_"
           "scans,"
           "multiview_observation_scans,multiview_candidates,"
           "multiview_refined,multiview_cursor,multiview_budget_exhausted,"
           "support_attempts,support_inliers,creation_deferred_for_ba,"
           "weak_stereo_seeds,lk_created,orb_match_attempts,orb_matches,"
           "orb_triangulated,orb_support_inliers,orb_created,"
           "cross_created_near_weak_stereo\n";
  }
  size_t model_multiview_cursor = 0;
  const auto make_updates = [&](LocalMappingBackend& backend) {
    return EurocPipelineUpdates{
        config,
        hooks,
        reader,
        tracker,
        backend,
        telemetry,
        joint_optimizer,
        &mapping_worker.local_ba(),
        cross_keyframe.get(),
        landmark_maintenance.is_open() ? &landmark_maintenance : nullptr,
        factory.get(),
        &model_multiview_cursor};
  };
  StereoImages previous;
  int count = static_cast<int>(reader.timestamps().size());
  if (config.max_frames > 0) count = std::min(count, config.max_frames);
  if (hooks.started) hooks.started(reader, count);
  double frontend_finished_ms = 0.0;
  if (!config.map_input.empty()) {
    auto archive = LoadStereoArchive(config.map_input);
    if (archive.frames.size() != static_cast<size_t>(count))
      throw std::runtime_error(
          "Stereo archive does not cover the requested images");
    for (int i = 0; i < count; ++i)
      if (archive.frames[i].timestamp != reader.timestamps()[i])
        throw std::runtime_error(
            "Stereo archive timestamps differ from dataset");
    mapping_worker.Run([&](LocalMappingBackend& backend) {
      backend.Import(std::move(archive.frames), std::move(archive.points),
                     std::move(archive.keyframes));
      if (config.local_map_tracking)
        for (int id = 0; id < count; ++id) {
          if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
          const auto images = reader.Read(id);
          backend.ApplyLegacyUpdate(
              "archive local-map replay", [&](LocalMapWriteView writable) {
                const int added =
                    tracker.RefineReplayMap(images, writable.frames[id],
                                            writable.frames, writable.points);
                local_map_observations += added;
                return added != 0;
              });
          if (id % 100 == 0)
            std::cout << "Local map replay " << id << '/' << count << ", added "
                      << local_map_observations << std::endl;
        }
    });
    if (hooks.frame) {
      std::vector<StereoFrame> frames_copy;
      std::vector<Landmark> points_copy;
      std::vector<int> keyframes_copy;
      ReadMapMessage request;
      request.frames = request.points = request.keyframes = true;
      request.landmark_display = bool(hooks.landmark_display);
      auto map = read_map(std::move(request));
      frames_copy = std::move(map.frames);
      points_copy = std::move(map.points);
      keyframes_copy = std::move(map.keyframes);
      if (hooks.landmark_display)
        hooks.landmark_display(std::move(map.landmark_display));
      hooks.frame(reader.Read(count - 1), frames_copy, points_copy,
                  keyframes_copy, {});
    }
  }
  if (config.monocular && config.map_input.empty()) {
    const auto first = reader.Read(0);
    const auto calibration = reader.model()->rig().left().calibration();
    MonoInitializerConfig init_config;
    MonoInitialization init;
    int init_frame = -1;
    size_t verified_tracks = 0;
    const auto find_initial_pair = [&](int verification_span,
                                       size_t minimum_verified) {
      for (int k = 1; k < count && k < 200; ++k) {
        if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
        auto candidate = reader.Read(k);
        init = InitializeMonocular(first.left, candidate.left, calibration,
                                   init_config);
        if (init.success) {
          std::vector<Landmark> seed_map;
          StereoFrame verified;
          verified.pose = {init.rotation, init.translation};
          for (size_t i = 0; i < init.points3d.size(); ++i) {
            seed_map.push_back({init.points3d[i]});
            verified.observations.push_back(
                {static_cast<int>(i), init.points1[i]});
          }
          auto last_image = candidate;
          const size_t minimum_support =
              std::max(minimum_verified, seed_map.size() / 2);
          bool supported = k + verification_span < count;
          for (int check = k + 1; supported && check <= k + verification_span;
               ++check) {
            if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
            auto next = reader.Read(check);
            verified.id = check;
            verified.timestamp = reader.timestamps()[check];
            verified.observations = frontend.Track(last_image.left, next.left,
                                                   verified.observations);
            publisher.Stamp(verified, next.left_exposure_seconds);
            supported = verified.observations.size() >= minimum_support &&
                        optimizer.Track(verified, seed_map) &&
                        verified.observations.size() >= minimum_support;
            last_image = std::move(next);
          }
          if (!supported) continue;
          verified_tracks = verified.observations.size();
          init_frame = k;
          previous = std::move(candidate);
          break;
        }
      }
    };
    find_initial_pair(6, 24);
    if (init_frame < 0) {
      // Forward motion may yield small angular parallax even in a trackable
      // scene. Require more geometrically verified points in this case.
      init_config.min_parallax_deg = 1.25;
      init_config.min_triangulated = 65;
      init_config.calibrated_essential = true;
      find_initial_pair(4, 30);
    }
    if (init_frame < 0)
      throw std::runtime_error(
          "Monocular initialization found no pair with sustained tracking "
          "support");
    // Keep input frame IDs without publishing poses for unused images.
    std::vector<StereoFrame> frames(init_frame + 1);
    for (int i = 0; i <= init_frame; ++i) {
      auto& frame = frames[i];
      frame.id = i;
      frame.timestamp = reader.timestamps()[i];
      frame.anchor = 0;
      frame.status = "placeholder";
    }
    auto& anchor = frames.front();
    auto& current = frames.back();
    anchor.keyframe = current.keyframe = true;
    anchor.status = current.status = "mono_initialized";
    current.anchor = init_frame;
    current.pose = {init.rotation, init.translation};
    std::vector<Landmark> points;
    points.reserve(init.points3d.size());
    for (size_t i = 0; i < init.points3d.size(); ++i) {
      points.push_back({init.points3d[i]});
      Observation observation;
      observation.point = static_cast<int>(i);
      observation.pixel = init.points0[i];
      anchor.observations.push_back(observation);
      observation.pixel = init.points1[i];
      current.observations.push_back(observation);
    }
    mapping_worker.Run([&](LocalMappingBackend& backend) {
      backend.Import(std::move(frames), std::move(points), {0, init_frame});
      const auto map = backend.Read();
      tracker.RememberRelocalizer(first, map.frames.front(), telemetry);
      tracker.RememberRelocalizer(previous, map.frames.back(), telemetry);
      tracker.RememberTrackingCaches(previous, map.frames.back(), telemetry);
      if (auto* loop = mapping_worker.async_session()) {
        const auto source = backend.CurrentToken();
        loop->EnqueueKeyframe(map.frames.front(), nullptr, first, source);
        loop->EnqueueKeyframe(map.frames.back(), &map.frames.front(), previous,
                              source);
      }
    });
    std::ofstream initialization(output / "monocular_initialization.json");
    initialization << "{\"anchor_frame\":0,\"second_frame\":" << init_frame
                   << ",\"model\":\"" << init.model << "\""
                   << ",\"parallax_deg\":" << init.parallax_deg
                   << ",\"triangulated\":" << init.triangulated
                   << ",\"verified_tracks\":" << verified_tracks << "}\n";
    initialization.close();
    if (!initialization)
      throw std::runtime_error("Cannot write monocular initialization report");
    std::cout << "[mono] initialized at frame " << init_frame
              << " points=" << init.triangulated << "\n";
  }
  const int first_frame =
      static_cast<int>(read_map(ReadMapMessage{}).frame_count);
  const size_t capacity =
      std::max(size_t{1},
               std::min(StereoImagePrefetcher::CapacityForDimensions(
                            reader.model()->width(), reader.model()->height()),
                        static_cast<size_t>(count - first_frame)));
  StereoImagePrefetcher image_input(first_frame, count, capacity,
                                    [&](int id) { return reader.Read(id); });
  ImageInputLog image_input_log(output, config.profile_frontend,
                                config.image_mode, first_frame, count,
                                image_input);
  using FrameClock = std::chrono::steady_clock;
  const auto elapsed_ms = [](FrameClock::time_point start) {
    return std::chrono::duration<double, std::milli>(FrameClock::now() - start)
        .count();
  };
  std::ofstream waits;
  if (config.profile_frontend) {
    waits.open(output / "frontend_waits.csv");
    if (!waits) throw std::runtime_error("Cannot write frontend wait profile");
    waits << "frame,boundary_ms,snapshot_ms,commit_ms,history_ms\n";
  }
  std::shared_ptr<const DisplayMapSample> display_map;
  std::shared_ptr<const StereoFrame> previous_display_frame;
  for (int id = first_frame; id < count; ++id) {
    const auto capture_map = [&] {
      if (!hooks.map_ready) return;
      std::vector<StereoFrame> frames_copy;
      std::vector<Landmark> points_copy;
      std::vector<int> keyframes_copy;
      std::shared_ptr<const AliasRevision> aliases;
      ReadMapMessage request;
      request.frames = request.points = request.keyframes = true;
      request.aliases = true;
      auto map = read_map(std::move(request));
      frames_copy = std::move(map.frames);
      points_copy = std::move(map.points);
      keyframes_copy = std::move(map.keyframes);
      aliases = std::move(map.aliases);
      hooks.map_ready(BuildMapBundle(
          reader.camera(), reader.rectification(), frames_copy, points_copy,
          keyframes_copy, relocalizer, ResolveMapVocabularyPath(config),
          geometry, false, std::move(aliases), session));
    };
    const auto before_frame_started = std::chrono::steady_clock::now();
    if (hooks.before_frame_capture)
      hooks.before_frame_capture(capture_map);
    else if (hooks.before_frame)
      hooks.before_frame();
    const auto frame_started = std::chrono::steady_clock::now();
    if (diagnostics_log)
      diagnostics_log->BeginFrame(frame_started,
                                  std::chrono::duration<double, std::milli>(
                                      frame_started - before_frame_started)
                                      .count());
    const auto boundary_started = FrameClock::now();
    if (mapping_worker.Submit(BoundaryMessage{id}) !=
        LocalMappingSubmit::kAccepted)
      throw std::runtime_error("Local mapping boundary was rejected");
    auto boundary_result = mapping_worker.WaitResult();
    const double boundary_wait_ms = elapsed_ms(boundary_started);
    if (!boundary_result)
      throw std::runtime_error("Local mapping boundary failed");
    if (std::holds_alternative<CancelledResult>(*boundary_result))
      throw Cancelled{};
    if (const auto* failure = std::get_if<FailureResult>(&*boundary_result))
      failure->Rethrow();
    const auto prepared = measure(Stage::kRead, [&] {
      return image_input.Next(id, hooks.cancel_checkpoint);
    });
    image_input_log.Record(prepared);
    const auto& images = prepared.images;
    StereoLkPyramids stereo_flow(images);
    const auto stamp = [&](StereoFrame& target) {
      publisher.Stamp(target, images.left_exposure_seconds,
                      images.right_exposure_seconds);
    };
    FrameTrackingCallbacks callbacks;
    callbacks.prepare = stamp;
    const bool publish_map =
        hooks.frame && (id + 1 == count || !hooks.frame_snapshot_requested ||
                        hooks.frame_snapshot_requested(id));
    callbacks.capture_candidates =
        publish_map || hooks.frame_images || hooks.display_frame;
    callbacks.deadline = MakeFrontendDeadline(
        frame_started, config.tracking_budget.soft_time_ms);
    BundleSubmitMetrics snapshot_feedback;
    const auto snapshot_started = FrameClock::now();
    const auto requirements = tracker.Requirements(config.tracking_budget);
    if (mapping_worker.Submit(PrepareSnapshotMessage{
            std::make_shared<const SnapshotRequirements>(requirements),
            config.tracking_budget,
            {},
            true,
            [&](const BundleSubmitMetrics& metrics) {
              snapshot_feedback = metrics;
            },
            true,
            static_cast<uint64_t>(id)}) != LocalMappingSubmit::kAccepted)
      throw std::runtime_error("Local mapping snapshot was rejected");
    const auto snapshot_result = mapping_worker.WaitResult();
    const double snapshot_wait_ms = elapsed_ms(snapshot_started);
    if (!snapshot_result)
      throw std::runtime_error("Local mapping snapshot failed");
    if (std::holds_alternative<CancelledResult>(*snapshot_result))
      throw Cancelled{};
    if (const auto* failure = std::get_if<FailureResult>(&*snapshot_result))
      failure->Rethrow();
    const auto* snapshot_value = std::get_if<SnapshotResult>(&*snapshot_result);
    if (!snapshot_value ||
        snapshot_value->request_id != static_cast<uint64_t>(id))
      throw std::logic_error("Unexpected local mapping snapshot");
    if (snapshot_feedback.applied_previous)
      telemetry.AddBundle(snapshot_feedback.timing);
    telemetry.RecordLocalBundle(id, "before_tracking", snapshot_feedback);
    const auto snapshot = snapshot_value->snapshot;
    callbacks.canonicalize_recovery = [snapshot](StereoFrame& target) {
      for (auto& observation : target.observations)
        observation.point = snapshot->CanonicalPoint(observation.point);
    };
    FrameTrackingOutput tracked;
    try {
      tracked = tracker.Process(
          {id, reader.timestamps()[id], images, previous, &stereo_flow},
          snapshot, callbacks, telemetry);
    } catch (...) {
      StereoFrame failed;
      failed.id = id;
      failed.timestamp = reader.timestamps()[id];
      stamp(failed);
      auto result = DescribeTrackingWithPointLookup(
          failed, {}, [&](int point) { return snapshot->Point(point); },
          *factory, false, id == 0, "Tracking process failed");
      result.source_token = snapshot->token();
      result.map_version = snapshot->token().revision;
      result.geometry_generation = snapshot->token().geometry_generation;
      result.reference_timestamp = snapshot->token().reference_timestamp;
      if (diagnostics_log) diagnostics_log->Record(result);
      write_budget(result);
      if (hooks.tracking) hooks.tracking(result);
      throw;
    }
    if (id > 0) {
      if (diagnostics_log) diagnostics_log->Record(tracked.tracking);
      write_budget(tracked.tracking);
      if (hooks.tracking) hooks.tracking(tracked.tracking);
    }
    if (tracked.failure != FrameTrackingFailure::kNone) {
      if (!config.long_term_fallback_input.empty()) {
        std::vector<StereoFrame> frames_copy;
        ReadMapMessage request;
        request.frames = true;
        frames_copy = read_map(std::move(request)).frames;
        auto rows = CaptureTrajectoryPoseRows(frames_copy);
        FallbackToLongTerm(reader, output, config, hooks, geometry, noise,
                           factory, session, tracker.optimizer(),
                           std::move(rows), id, count);
        return;
      }
      if (tracked.failure == FrameTrackingFailure::kTrackingAndRecovery) {
        std::vector<StereoFrame> frames_copy;
        ReadMapMessage request;
        request.frames = true;
        frames_copy = read_map(std::move(request)).frames;
        WriteTrajectoryFiles(output, "progress.csv", "progress.tum",
                             frames_copy, reader.rectification());
      }
      throw std::runtime_error(tracked.error);
    }
    local_map_observations += tracked.local_map_observations;
    auto diagnostics = std::move(tracked.diagnostics);
    auto decision = PrepareFrameCommit(
        *snapshot, snapshot_value->last_keyframe, snapshot_value->resources,
        keyframe_policy, frontend, images, tracked.tracking, config,
        callbacks.deadline);
    BundleSubmitMetrics commit_feedback;
    CommitFrameMessage message;
    message.keyframe = std::move(decision.keyframe);
    message.ordinary = std::move(decision.ordinary);
    message.source = decision.source;
    message.fallback_eligible = decision.fallback_eligible;
    if (decision.stereo_seed_request) {
      message.prepare_keyframe = [&](KeyframeProposal& proposal) {
        const bool keep = PrepareStereoKeyframeSeeds(
            proposal, *decision.stereo_seed_request, keyframe_policy, frontend,
            stereo_flow, telemetry);
        decision.demand = proposal.demand;
        return keep;
      };
    }
    message.capture_points =
        bool(support_log) || tracked.tracking.frame.id == 0;
    message.capture_display_map =
        hooks.display_frame &&
        (id == first_frame || id + 1 == count || !hooks.display_map_requested ||
         hooks.display_map_requested(id));
    message.after_admission = [&] {
      if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
    };
    message.on_feedback = [&](const BundleSubmitMetrics& metrics) {
      commit_feedback = metrics;
    };
    message.after_commit = [&](LocalMappingBackend& backend) {
      auto context = make_updates(backend);
      mapping_worker.RunCommittedFrame(context, images);
      RefreshBackendLoad(context, id, "after_update");
    };
    const auto commit_started = FrameClock::now();
    if (mapping_worker.Submit(std::move(message)) !=
        LocalMappingSubmit::kAccepted)
      throw std::runtime_error("Local mapping commit transaction was rejected");
    const auto commit_result = mapping_worker.WaitResult();
    const double commit_wait_ms = elapsed_ms(commit_started);
    if (commit_result &&
        std::holds_alternative<CancelledResult>(*commit_result))
      throw Cancelled{};
    if (!commit_result)
      throw std::runtime_error("Local mapping commit transaction failed");
    if (const auto* failure = std::get_if<FailureResult>(&*commit_result)) {
      try {
        failure->Rethrow();
      } catch (const InsufficientKeyframeSupport& error) {
        if (id == 0) {
          auto lost = tracked.tracking;
          lost.state = TrackingState::kLost;
          lost.reason = error.what();
          mapping_hooks.tracking(lost);
        }
        throw;
      }
    }
    auto result = std::get<CommitResult>(std::move(*commit_result));
    diagnostics.correction = result.correction;
    if (commit_feedback.applied_previous)
      telemetry.AddBundle(commit_feedback.timing);
    telemetry.RecordLocalBundle(id, "before_commit", commit_feedback);
    tracked.tracking.source_token = result.token;
    tracked.tracking.map_version = result.token.revision;
    tracked.tracking.geometry_generation = result.token.geometry_generation;
    tracked.tracking.reference_timestamp = result.token.reference_timestamp;
    if (result.committed.id == 0) {
      if (result.points.size() <=
          static_cast<size_t>(result.committed.observations.empty() ? 0 : 0))
        throw std::runtime_error("Missing points for initialization result");
      auto described = DescribeTrackingWithPointLookup(
          result.committed, CaptureTrackingCohort(result.committed),
          [&](int point) { return result.points.at(point).position; }, *factory,
          true, true, {});
      described.source_token = result.token;
      described.map_version = result.token.revision;
      described.geometry_generation = result.token.geometry_generation;
      described.reference_timestamp = result.token.reference_timestamp;
      described.work = tracked.tracking.work;
      if (mapping_hooks.tracking) mapping_hooks.tracking(described);
      diagnostics.tracking_state = described.state;
      diagnostics.tracking_quality = described.quality;
      diagnostics.tracking_reason = described.reason;
      tracked.tracking = std::move(described);
    }
    if (support_log) {
      const auto has = [&](KeyframeReason reason) {
        return (decision.demand.reasons & static_cast<uint32_t>(reason)) != 0;
      };
      support_log->Record(
          result.committed, result.points, decision.pre_add_count, decision.gap,
          has(KeyframeReason::kFrameGap), has(KeyframeReason::kLowSupport),
          has(KeyframeReason::kNearSupply));
    }
    std::vector<int> keyframes;
    const bool need_full = publish_map || id % 100 == 0 || id + 1 == count;
    std::vector<StereoFrame> frames_copy;
    std::vector<Landmark> points_copy;
    double history_wait_ms = 0.0;
    if (need_full) {
      const auto history_started = FrameClock::now();
      ReadMapMessage summary_request;
      summary_request.frames = true;
      summary_request.points = summary_request.keyframes = publish_map;
      summary_request.landmark_display =
          publish_map && bool(hooks.landmark_display);
      auto summary = read_map(std::move(summary_request));
      frames_copy = std::move(summary.frames);
      points_copy = std::move(summary.points);
      keyframes = std::move(summary.keyframes);
      if (publish_map && hooks.landmark_display)
        hooks.landmark_display(std::move(summary.landmark_display));
      history_wait_ms = elapsed_ms(history_started);
    }
    diagnostics.new_points =
        static_cast<int>(result.point_count - result.point_count_before);
    diagnostics.online_pose = std::move(result.online_pose);
    measure(Stage::kHooksOutput, [&] {
      if (online_log)
        online_log->Append(result.frame, result.published_row,
                           result.odometry_pose,
                           diagnostics.online_pose.value());
      diagnostics.milliseconds =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - frame_started)
              .count();
      if (publish_map || hooks.frame_summary || hooks.frame_images ||
          hooks.display_frame) {
        diagnostics.backend =
            RuntimeBackendDiagnostics{snapshot_wait_ms, commit_wait_ms,
                                      snapshot_value->resources.optimization};
        if (hooks.frame_summary)
          hooks.frame_summary(result.committed, diagnostics);
        if (hooks.frame_images)
          hooks.frame_images(images, result.committed, diagnostics);
        if (publish_map)
          hooks.frame(images, frames_copy, points_copy, keyframes, diagnostics);
        if (hooks.display_frame) {
          if (result.display_map) display_map = std::move(result.display_map);
          result.committed.pose = result.published_row.pose;
          auto display_frame =
              std::make_shared<const StereoFrame>(std::move(result.committed));
          hooks.display_frame({images, display_frame,
                               std::move(previous_display_frame),
                               std::move(diagnostics), display_map,
                               result.keyframe_count, result.point_count});
          previous_display_frame = std::move(display_frame);
        }
      }
    });
    cycle_stats += tracked.cycle_statistics;
    previous = images;
    if (id % 100 == 0 || id + 1 == count) {
      std::cout << "Frame " << id << '/' << count << ", tracks "
                << result.published_row.observations << ", keyframes "
                << result.keyframe_count << ", points " << result.point_count
                << std::endl;
      WriteTrajectoryFiles(output, "progress.csv", "progress.tum", frames_copy,
                           reader.rectification());
    }
    telemetry.FlushBackendLoad();
    const double frontend_total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - frame_started)
            .count();
    telemetry.WriteFrame(id, frontend_total_ms);
    if (waits.is_open()) {
      waits << id << ',' << boundary_wait_ms << ',' << snapshot_wait_ms << ','
            << commit_wait_ms << ',' << history_wait_ms << '\n';
      if (!waits) throw std::runtime_error("Cannot write frontend wait sample");
    }
    frontend_finished_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    if (mapping_worker.Submit(AsyncFrameMessage{id, frontend_total_ms}) !=
        LocalMappingSubmit::kAccepted)
      throw std::runtime_error("Async frame metrics were rejected");
    const auto metrics_result = mapping_worker.WaitResult();
    if (!metrics_result) throw std::runtime_error("Async frame metrics failed");
    if (std::holds_alternative<CancelledResult>(*metrics_result))
      throw Cancelled{};
    if (const auto* failure = std::get_if<FailureResult>(&*metrics_result))
      failure->Rethrow();
    if (!std::holds_alternative<RunResult>(*metrics_result))
      throw std::logic_error("Unexpected async frame metrics result");
  }
  if (waits.is_open()) {
    waits.close();
    if (!waits) throw std::runtime_error("Cannot finish frontend wait profile");
  }
  image_input.Stop();
  image_input_log.Finish();
  const AsyncLoopSession::EventHandler finish_event_handler =
      [&hooks](const LoopEvent& event) {
        if (hooks.loop) hooks.loop(event);
      };
  mapping_worker.Run([&](LocalMappingBackend& backend) {
    FinishEurocPipeline({dataset,
                         output,
                         config,
                         hooks,
                         reader,
                         optimizer,
                         backend,
                         relocalizer,
                         &mapping_worker.local_ba(),
                         mapping_worker.keyframe_lifecycle_statistics(),
                         mapping_worker.async_session(),
                         online_log.get(),
                         telemetry,
                         started,
                         frontend_finished_ms,
                         count,
                         local_map_observations,
                         cycle_stats,
                         finish_event_handler,
                         geometry,
                         session,
                         noise,
                         diagnostics_log.get(),
                         [&] { mapping_worker.DrainLandmarkCreation(); }});
  });
}

void ProcessEuroc(const std::filesystem::path& dataset,
                  const std::filesystem::path& output,
                  const StereoConfig& requested, const PipelineHooks& hooks) {
  const auto config = ValidateStereoPipelineConfig(requested);
  RollingShutterOptions rolling_shutter;
  rolling_shutter.enabled = config.rolling_shutter;
  rolling_shutter.row_delay_s = config.rolling_shutter_row_delay_s;
  rolling_shutter.time_offset_s = config.rolling_shutter_time_offset_s;
  const StereoSequence sequence(dataset, config.image_mode, config.monocular,
                                rolling_shutter);
  ProcessStereo(sequence, dataset, output, config, hooks);
}

void RunStereo(const StereoSequence& sequence,
               const std::filesystem::path& output,
               const StereoConfig& requested, const PipelineHooks& hooks) {
  auto config = requested;
  config.image_mode = sequence.imageMode();
  if (config.monocular && !sequence.monocular())
    throw std::invalid_argument(
        "A monocular run requires a monocular sequence");
  config.monocular = sequence.monocular();
  if (config.inertial_adjustment || config.inertial_initialization ||
      config.inertial_stationary)
    throw std::invalid_argument("Inertial input requires the EuRoC adapter");
  ProcessStereo(sequence, {}, output, ValidateStereoPipelineConfig(config),
                hooks);
}
}  // namespace keyframe
