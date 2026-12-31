#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stdexcept>

#include "tiger_vslam/async_loop_session.h"
#include "../frontend/vi_motion_support.h"
#include "../frontend/auxiliary_tracker.h"
#include "../map/vi_map_session.h"
#include "tiger_vslam/bundle_worker.h"
#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/euroc_keyframe_mapping.h"
#include "tiger_vslam/mono_initializer.h"
#include "mono_vi_seed.h"
#include "stereo_vi_seed.h"
#include "tiger_vslam/euroc_long_term_pipeline.h"
#include "tiger_vslam/euroc_pipeline_finish.h"
#include "tiger_vslam/euroc_pipeline_updates.h"
#include "tiger_vslam/gnss_replay.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/frontend_telemetry.h"
#include "tiger_vslam/image_input_log.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/rolling_shutter.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/local_ba_controller.h"
#include "tiger_vslam/local_mapping_worker.h"
#include "tiger_vslam/map_export.h"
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
static void ProcessStereo(const StereoSequence& source,
                          const std::filesystem::path& dataset,
                          const std::filesystem::path& output,
                          const StereoConfig& config,
                          const PipelineHooks& hooks) {
  using Stage = FrontendStage;
  const bool raw = config.image_mode == StereoImageMode::kRawModel;
  prior::CheckPath(config, output);
  cv::setNumThreads(config.cv_threads);
  cv::setRNGSeed(7);
  std::filesystem::create_directories(output);
  if (!config.vi_map.empty()) {
    for (const char* name : {"vi_map_poses.csv", "vi_map_final.csv",
                             "vi_map_queries.csv", "vi_map_checks.csv",
                             "vi_map_status.json", "vi_map_imu.csv"})
      std::filesystem::remove(output / name);
  }
  {
    std::ofstream pending(output / "run.json");
    if (!pending) throw std::runtime_error("Cannot write run manifest");
    pending << "{\"completed\":false}\n";
  }
  std::filesystem::remove(output / "stereo_pitch.json");
  // A later online-only or headless run can reuse the output directory.
  // Leave no graph, inertial solution or GUI score from the previous run.
  std::filesystem::remove(output / "multiview.csv");
  std::filesystem::remove(output / "multiview_loops.csv");
  std::filesystem::remove(output / "multiview_coverage.csv");
  std::filesystem::remove(output / "inertial_states.csv");
  std::filesystem::remove(output / "runtime_evaluation.json");
  std::filesystem::remove(output / "metric_history.csv");
  std::filesystem::remove(output / "mono_alignment.csv");
  std::filesystem::remove(output / "multiview_gyro.csv");
  std::filesystem::remove(output / "multiview_right_yaw.csv");
  std::optional<StereoSequence> calibrated;
  if (config.stereo_pitch_calibration) {
    const auto pitch = EstimateStereoPitch(source.camera(), source.Read(0));
    if (pitch.accepted) calibrated.emplace(source.WithRightPitch(pitch.radians));
    std::ofstream report(output / "stereo_pitch.json");
    report << "{\"accepted\":" << (pitch.accepted ? "true" : "false")
           << ",\"fit_count\":" << pitch.fit << ",\"check_count\":" << pitch.check
           << ",\"pitch_rad\":" << pitch.radians
           << ",\"median_before_px\":" << pitch.before_px
           << ",\"median_predicted_px\":" << pitch.after_px << "}\n";
    report.close();
    if (!report) throw std::runtime_error("Cannot write stereo pitch report");
  }
  std::filesystem::remove(output / "rs_summary.json");
  std::optional<StereoSequence> sampled;
  const auto& original = calibrated ? *calibrated : source;
  if (config.image_rate_hz > 0)
    sampled.emplace(original.WithImageRateLimit(config.image_rate_hz));
  const auto& input = sampled ? *sampled : original;
  int count = static_cast<int>(input.timestamps().size());
  if (config.max_frames > 0) count = std::min(count, config.max_frames);
  std::filesystem::remove(output / "image_selection.csv");
  if (sampled) {
    std::ofstream selected(output / "image_selection.csv");
    selected << "frame,source_frame,timestamp_ns\n";
    size_t src = 0;
    for (int id = 0; id < count; ++id) {
      const auto stamp = input.timestamps()[id];
      while (original.timestamps().at(src) != stamp) ++src;
      selected << id << ',' << src++ << ',' << stamp << '\n';
    }
    selected.close();
    if (!selected) throw std::runtime_error("Cannot write image selection");
  }
  const bool gyro_rays = *config.track_ray_check && config.track_ray_use_imu;
  std::shared_ptr<GyroRotation> gyro;
  std::optional<StereoSequence> corrected;
  if (*config.rolling_shutter || gyro_rays) {
    const auto spec = ReadRollingShutterSpec(input, dataset, config);
    gyro = LoadFrontendGyro(input, dataset, spec);
    if (*config.rolling_shutter) {
      auto rs = std::make_shared<RollingShutterModel>(
          spec, *input.physicalModel(), *input.model(), gyro);
      const auto& timestamps = input.timestamps();
      if (count < static_cast<int>(timestamps.size()))
        rs->WriteSummary(output, {timestamps.begin(), timestamps.begin() + count});
      else
        rs->WriteSummary(output, timestamps);
      corrected.emplace(input.WithRollingShutter(std::move(rs)));
    }
  }
  const StereoSequence& reader = corrected ? *corrected : input;
  std::filesystem::remove(output / "auxiliary_tracks.csv");
  std::unique_ptr<AuxiliaryTracker> auxiliary;
  if (!config.auxiliary_cameras.empty())
    auxiliary = std::make_unique<AuxiliaryTracker>(reader, config, dataset, output, gyro);
  std::unique_ptr<prior::Session> prior_session;
  if (!config.vi_map.empty()) {
    prior_session = std::make_unique<prior::Session>(reader, config, output, hooks.offline_imu);
  }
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
  if (config.monocular && config.online_vislam) {
    // A failed metric bootstrap must not leave a previous successful trajectory.
    for (const auto* file : {"trajectory.csv", "trajectory.tum", "online_odometry.csv",
                             "online_odometry.tum", "online_odometry_state.csv",
                             "online_poses.csv", "monocular_initialization.json",
                             "startup_recovery.csv", "startup_recovery.log",
                             "startup_scale.csv"})
      std::filesystem::remove(output / file);
  }
  std::filesystem::remove(output / "final_loop_refinement.json");
  for (const auto* file : {"vislam.csv", "trajectory_imu.csv", "trajectory_imu.tum",
                            "pre_batch_imu.csv", "pre_batch_imu.tum", "online_vi_global.csv",
                            "live_vi_map.csv", "metric_loop_raw.csv", "metric_loop_alternative.csv",
                            "metric_loop_updates.csv", "metric_loops.csv", "tracking_snapshots.csv",
                            "ground_motion.csv", "rtk_evaluation.json",
                            "imu_odometry.csv", "display_timing.csv"})
    std::filesystem::remove(output / file);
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
        "landmark_quality.csv", "landmark_maintenance.csv", "landmark_creation.csv"})
    std::filesystem::remove(output / name);
  const auto started = std::chrono::steady_clock::now();
  std::unique_ptr<StereoSupportLog> support_log;
  if (config.support_diagnostics)
    support_log = std::make_unique<StereoSupportLog>(
        reader.camera(), output / "stereo_support.csv");
  std::ofstream budget_log(output / "tracking_budget.csv");
  if (!budget_log) throw std::runtime_error("Cannot write tracking budget log");
  std::ofstream snapshot_log;
  if (config.profile_frontend && config.online_vislam &&
      (config.monocular || config.SpatialKeyframes())) {
    snapshot_log.open(output / "tracking_snapshots.csv");
    if (!snapshot_log) throw std::runtime_error("Cannot write snapshot log");
    snapshot_log << "frame,revision,retry,reference,requested_hosts,keyframes,"
                    "copied_observations,retained_observations,points,frame_ids,"
                    "baseline_frame,baseline_partner,multiview_points,"
                    "fixed_frames,baseline_frames,covisible_frames,spatial_frames,"
                    "temporal_frames,candidate_frames,candidate_observations,"
                    "outside_recent,oldest_outside_s\n";
  }
  budget_log
      << "frame,map_revision,geometry_generation,reference_timestamp,"
         "snapshot_frames,snapshot_points,snapshot_observations,"
         "observations_dropped,projection_attempts,added_observations,"
         "skipped_hosts,truncated,soft_time_exceeded,quality_ranked_frames,"
         "orb_appearance_compared,orb_appearance_rejected,orb_corners_redetected,"
         "orb_anchor_changes,orb_geometry_retained,"
         "track_ray_checked,track_ray_rejected,track_ray_right_cleared,"
         "track_ray_bypassed,track_prefilter_checked,track_prefilter_rejected,"
         "track_prefilter_fixed,track_prefilter_bypassed,"
         "flow_reference,flow_tracked,rotated_flow_added,range_known,"
         "near_reference,near_flow,near_after_prefilter,near_tracked,"
         "temporal_corners,temporal_forward,temporal_triangulated,temporal_verified,"
         "candidates_before,candidates_carried,candidates_after,"
         "near_dominated,history_added,background_refit,candidates_recovered,"
         "temporal_combined";
  const bool log_motion_checks = UseViMotionChecks(config);
  if (log_motion_checks)
    budget_log << ",predicted_flow_rejected,candidate_motion_rejected,map_patch_motion_rejected,"
                  "stereo_reference_age_ns,stereo_flow_supported,stereo_pose_supported";
  const bool log_mono = config.monocular && config.online_vislam;
  if (log_mono)
    budget_log << ",map_patch_attempts,map_patch_matches,map_patch_inliers,"
                  "mature_candidates,mature_attempts,mature_matches,mature_inliers,"
                  "anchor_attempts,anchor_aligned,anchor_inliers,"
                  "mature_projected,mature_visible,mature_older_matches,"
                  "archive_candidates,archive_attempts,archive_matches,archive_inliers";
  budget_log << "\n";
  const auto write_budget = [&](const TrackingResult& result) {
    const auto& w = result.work;
    budget_log << result.frame.id << "," << result.map_version.value_or(0)
               << "," << result.geometry_generation.value_or(0) << ","
               << result.reference_timestamp.value_or(0) << ","
               << w.snapshot_frames << "," << w.snapshot_points << ","
               << w.snapshot_observations << "," << w.observations_dropped
               << "," << w.projection_attempts << "," << w.added_observations
               << "," << w.skipped_hosts << "," << w.truncated << ","
               << w.soft_time_exceeded << "," << w.quality_ranked_frames
               << "," << w.orb_appearance_compared << "," << w.orb_appearance_rejected
               << "," << w.orb_corners_redetected
               << "," << w.orb_anchor_changes << "," << w.orb_geometry_retained
               << "," << w.track_ray_checked << "," << w.track_ray_rejected
               << "," << w.track_ray_right_cleared << "," << w.track_ray_bypassed
               << "," << w.track_prefilter_checked << "," << w.track_prefilter_rejected
               << "," << w.track_prefilter_fixed << "," << w.track_prefilter_bypassed
               << "," << w.flow_reference << "," << w.flow_tracked
               << "," << w.rotated_flow_added << "," << w.range_known
               << "," << w.near_reference << "," << w.near_flow
               << "," << w.near_after_prefilter << "," << w.near_tracked
               << "," << w.temporal_corners << "," << w.temporal_forward
               << "," << w.temporal_triangulated << "," << w.temporal_verified
               << "," << w.candidates_before << "," << w.candidates_carried
               << "," << w.candidates_after << "," << w.near_dominated
               << "," << w.history_added << "," << w.background_refit
               << "," << w.candidates_recovered << "," << w.temporal_combined;
    if (log_motion_checks)
      budget_log << "," << w.predicted_flow_rejected << "," << w.candidate_motion_rejected
                 << "," << w.map_patch_motion_rejected << "," << w.stereo_reference_age_ns
                 << "," << w.stereo_flow_supported
                 << "," << w.stereo_pose_supported;
    if (log_mono)
      budget_log << "," << w.map_patch_attempts << "," << w.map_patch_matches
                 << "," << w.map_patch_inliers << "," << w.mature_candidates
                 << "," << w.mature_attempts << "," << w.mature_matches
                 << "," << w.mature_inliers << "," << w.anchor_attempts
                 << "," << w.anchor_aligned << "," << w.anchor_inliers
                 << "," << w.mature_projected << "," << w.mature_visible
                 << "," << w.mature_older_matches << "," << w.archive_candidates
                 << "," << w.archive_attempts << "," << w.archive_matches
                 << "," << w.archive_inliers;
    budget_log << "\n";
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
  FeatureParallelExecutor feature_pool(config.frontend_threads);
  std::unique_ptr<OnlineVislam> vislam;
  std::unique_ptr<GnssReplay> gnss;
  if (config.gnss_mode != GnssMode::kOff)
    gnss = std::make_unique<GnssReplay>(
        config.gnss_dir.empty() ? dataset / "gnss0" : config.gnss_dir, output,
        config.gnss_mode, hooks.gnss_input, config.estimate_gnss_extrinsic);
  if (config.online_vislam)
    vislam = std::make_unique<OnlineVislam>(dataset, output, factory,
        config, prior_session ? prior_session->Subscriber(hooks) : hooks.imu_odometry, &reader);
  if (config.gnss_joint_viba && gnss && vislam) gnss->EnableJoint();
  FrameTracker tracker(reader.camera(), config, &feature_pool, raw_context,
                       factory, gyro);
  auto& frontend = tracker.frontend();
  auto& optimizer = tracker.optimizer();
  auto& relocalizer = tracker.relocalizer();
  FrontendTelemetry telemetry(output, config.profile_frontend);
  const auto measure = [&telemetry](Stage stage, auto&& callable) {
    return telemetry.Measure(stage, std::forward<decltype(callable)>(callable));
  };
  std::optional<CameraPose> mono_odom_from_map;
  double mono_scale = 0;
  // A stereo rig knows distance before it knows gravity. Publishing that
  // prefix in the initial camera frame would rotate the odometry stream
  // when the first metric anchor arrives. Visual tracking remains live.
  const bool wait_for_gravity = config.UsesGravityOdometry();
  std::optional<CameraPose> stereo_map_from_gravity;
  std::unique_ptr<OnlineOdometryLog> online_log;
  if (config.record_online_odometry)
    online_log = std::make_unique<OnlineOdometryLog>(
        output, reader.rectification(), wait_for_gravity);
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
      config.online_vislam && raw && !config.monocular
          ? std::min(feature_target, 100)
          : (config.monocular
                 ? feature_target
                 : (config.realtime_priority.value_or(false) ? feature_target
                                                              : 1200));
  const bool spaced_stereo = vislam && (vislam->RealtimeFisheye() || config.async_history);
  KeyframePolicy keyframe_policy(reader.camera(), raw_context, policy_target,
                                 config.monocular, spaced_stereo);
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
        &model_multiview_cursor, vislam.get()};
  };
  StereoImages previous;
  if (vislam && count)
    vislam->CheckClockOverlap(reader.timestamps().front(),
                              reader.timestamps()[count - 1]);
  const bool clocked_vi = vislam && (!hooks.offline_imu || hooks.imu_odometry);
  if (clocked_vi && count)
    vislam->StartPlayback(reader.timestamps()[count - 1], hooks.imu_playback_speed);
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
    const auto seed_start = std::chrono::steady_clock::now();
    int origin = 0;
    auto first = reader.Read(origin);
    const auto calibration = reader.model()->rig().left().calibration();
    const bool wide_vi =
        vislam && config.multiview_odometry && raw &&
        calibration.projection == CameraProjection::kKannalaBrandt4;
    MonoSeedImages seed_images(reader, count,
        wide_vi && config.mono_fast_init && config.async_history &&
            config.rolling_shutter.value_or(false), hooks.cancel_checkpoint);
    MonoInitializerConfig init_config;
    MonoInitialization init;
    int init_frame = -1;
    size_t verified_tracks = 0;
    std::vector<Observation> anchors;
    // Try a short, high-support optical flow baseline before the wider ORB
    // search. Keep both the anchor and the old fallback for weak motion.
    if (config.mono_fast_init) {
      std::vector<cv::Point2f> corners;
      cv::goodFeaturesToTrack(first.left, corners, 400, .01, 12, first.left_mask);
      for (const auto& c : corners)
        anchors.push_back({static_cast<int>(anchors.size()), c});
    }
    const auto verify = [&](const MonoInitialization& seed,
                            const StereoImages& candidate, int k,
                            int verification_span, size_t minimum_support) {
      std::vector<Landmark> seed_map;
      StereoFrame verified;
      verified.pose = {seed.rotation, seed.translation};
      for (size_t i = 0; i < seed.points3d.size(); ++i) {
        seed_map.push_back({seed.points3d[i]});
        verified.observations.push_back(
            {static_cast<int>(i), seed.points1[i]});
      }
      auto last_image = candidate;
      bool supported = k + verification_span < count;
      for (int check = k + 1; supported && check <= k + verification_span;
           ++check) {
        if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
        auto next = seed_images.Read(check);
        verified.id = check;
        verified.timestamp = reader.timestamps()[check];
        verified.observations = frontend.Track(
            last_image.left, next.left, verified.observations, 1., {}, nullptr,
            nullptr, next.left_mask);
        publisher.Stamp(verified, next.left_exposure_seconds);
        supported = verified.observations.size() >= minimum_support &&
                    optimizer.Track(verified, seed_map) &&
                    verified.observations.size() >= minimum_support;
        last_image = std::move(next);
      }
      if (!supported) return false;
      verified_tracks = verified.observations.size();
      return true;
    };
    const auto find_initial_pair = [&](int verification_span,
                                       size_t minimum_verified, bool flow = false,
                                       bool early = false) {
      // A long stationary startup may offer no parallax in the first 200 frames.
      // Extend the fallback search at a reduced cadence for VI only.
      init_config.min_landmark_range = reader.model()->minLandmarkRange();
      const bool extended = vislam && init_config.calibrated_essential;
      int limit = extended ? count : std::min(count, 200);
      if (flow) {
        limit = std::min(count, 41);
        if (early) {
          const auto& ts = reader.timestamps();
          limit = static_cast<int>(std::upper_bound(ts.begin(), ts.begin() + limit,
                                                    ts.front() + 1000000000LL) - ts.begin());
        }
        // At a slow start a wide lens often retains the same tracks well
        // beyond two seconds. Wait for real parallax while overlap lasts.
        if (wide_vi && !early) {
          const auto& ts = reader.timestamps();
          while (limit < std::min(count, 200) &&
                 ts[limit] - ts.front() <= 8000000000LL)
            ++limit;
        }
      }
      for (int k = flow ? 5 : 1; k < limit; k += k < 200 ? 1 : 5) {
        if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
        auto candidate = seed_images.Read(k);
        if (hooks.initialization_image) hooks.initialization_image(k, candidate);
        if (flow) {
          const auto matches = frontend.Track(
              first.left, candidate.left, anchors, 1., {}, nullptr, nullptr,
              candidate.left_mask);
          if (k > 40 && static_cast<int>(matches.size()) <
                            init_config.min_triangulated)
            break;
          std::vector<cv::Point2f> a, b;
          a.reserve(matches.size());
          b.reserve(matches.size());
          for (const auto& m : matches) {
            a.push_back(anchors.at(m.point).pixel);
            b.push_back(m.pixel);
          }
          init = InitializeFromCorrespondences(a, b, calibration, init_config);
        } else {
          init = InitializeMonocular(first.left, candidate.left, calibration,
                                     init_config, first.left_mask,
                                     candidate.left_mask);
        }
        // A high median parallax among a small cheirality subset is
        // insufficient: a rotation-only pair can pass that test.
        if (flow && init.triangulated < .55 * init.matches) continue;
        if (init.success && verify(init, candidate, k, verification_span,
                std::max(minimum_verified, flow ? 3 * init.points3d.size() / 4
                                                : init.points3d.size() / 2))) {
          init_frame = k;
          previous = std::move(candidate);
          break;
        }
      }
    };
    // A well-observed original anchor preserves the first motion and
    // gives alignment a longer baseline than an arbitrary later restart.
    // Only prefer it over the gyro hypothesis if the tracks survive the
    // next six frames and cover at least half the initial feature budget.
    const auto optical_seed = [&](bool early) {
      init_config.ransac_threshold_px = .5;
      init_config.min_parallax_deg = 1.25;
      init_config.calibrated_essential = true;
      init_config.min_triangulated = 65;
      find_initial_pair(6, early ? 200 : 30, true, early);
    };
    if (wide_vi && config.async_history && config.rolling_shutter.value_or(false) &&
        anchors.size() >= 200)
      optical_seed(true);
    std::optional<Vector3> startup_bias;
    std::optional<inertial::MonoRestStart> rest_start;
    if (vislam && init_frame < 0) {
      auto gyro_seed = FindGyroSeed(
          seed_images, vislam->Measurements(), config, count, frontend,
          hooks.cancel_checkpoint,
          [&](const auto& seed, const auto& image, int i) {
            if (seed.model == "gyro_short" || seed.model == "gyro_short_refined")
              return verify(seed, image, i, 5,
                            std::max<size_t>(120, 2 * seed.points3d.size() / 5));
            if (seed.model == "gyro_flow")
              return verify(seed, image, i, 5,
                            std::max<size_t>(38, 2 * seed.points3d.size() / 5));
            return verify(seed, image, i, 11, std::max<size_t>(60, seed.points3d.size() / 2));
          }, hooks.initialization_image);
      if (gyro_seed) {
        origin = gyro_seed->anchor;
        init_frame = gyro_seed->second;
        startup_bias = gyro_seed->gyro_bias;
        rest_start = gyro_seed->rest;
        if (rest_start) {
          vislam->SetMonoRestStart(*rest_start);
          if (gyro && !*config.rolling_shutter) {
            const Matrix3 cb = vislam->BodyFromCamera().rotation.transpose();
            *gyro = GyroRotation(vislam->Measurements().packets(), cb, *startup_bias);
            gyro->setTimeOffsetSeconds(rest_start->offset_ns * 1.e-9);
          }
        }
        init = std::move(gyro_seed->initialization);
        first = seed_images.Read(origin);
        previous = seed_images.Read(init_frame);
      }
    }
    if (init_frame < 0 && !anchors.empty()) optical_seed(false);
    const bool flow_seed = init_frame >= 0 && !startup_bias;
    const bool verified_seed = flow_seed || startup_bias.has_value();
    if (!verified_seed) {
      init_config = MonoInitializerConfig{};
      find_initial_pair(6, 24);
    }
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
          "Monocular initialization found no pair with sustained tracking support");
    if (verified_seed) NormalizeVisualSeed(init, wide_vi);
    // Keep input frame IDs without publishing poses for unused images.
    std::vector<StereoFrame> frames(init_frame + 1);
    for (int i = 0; i <= init_frame; ++i) {
      auto& frame = frames[i];
      frame.id = i;
      frame.timestamp = reader.timestamps()[i];
      frame.anchor = origin;
      frame.status = "placeholder";
    }
    auto& anchor = frames.at(origin);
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
    int verified_history = 0;
    if (verified_seed) {
      // Recover a contiguous prefix from images already seen. Stop at
      // the first failed PnP; no interpolated poses enter calibration.
      constexpr int history = 16;
      StereoImages last = previous;
      for (int i = init_frame - 1; i > origin && init_frame - i <= history; --i) {
        if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
        auto earlier = seed_images.Read(i);
        auto pose = frames[i];
        pose.pose = frames[i + 1].pose;
        pose.observations = frontend.Track(
            last.left, earlier.left, frames[i + 1].observations, 1., {},
            nullptr, nullptr, earlier.left_mask);
        publisher.Stamp(pose, earlier.left_exposure_seconds);
        if (!optimizer.Track(pose, points) || pose.observations.size() < 30) break;
        pose.status = "mono_verified";
        pose.anchor = init_frame;
        pose.from_anchor = Compose(pose.pose, Inverse(current.pose));
        frames[i] = std::move(pose);
        ++verified_history;
        last = std::move(earlier);
      }
    }
    mapping_worker.Run([&](LocalMappingBackend& backend) {
      backend.Import(std::move(frames), std::move(points), {origin, init_frame});
      const auto map = backend.Read();
      tracker.RememberRelocalizer(first, map.frames.at(origin), telemetry);
      tracker.RememberRelocalizer(previous, map.frames.back(), telemetry);
      tracker.RememberTrackingCaches(previous, map.frames.back(), telemetry);
      if (auto* loop = mapping_worker.async_session()) {
        const auto source = backend.CurrentToken();
        loop->EnqueueKeyframe(map.frames.at(origin), nullptr, first, source);
        loop->EnqueueKeyframe(map.frames.back(), &map.frames.at(origin), previous,
                              source);
      }
    });
    std::ofstream initialization(output / "monocular_initialization.json");
    initialization << "{\"anchor_frame\":" << origin << ",\"second_frame\":" << init_frame
                   << ",\"model\":\"" << init.model << "\""
                   << ",\"parallax_deg\":" << init.parallax_deg
                   << ",\"triangulated\":" << init.triangulated
                   << ",\"verified_tracks\":" << verified_tracks
                   << ",\"flow_seed\":" << (flow_seed ? "true" : "false")
                   << ",\"verified_history\":" << verified_history
                   << ",\"cached_reads\":" << seed_images.hits()
                   << ",\"last_requested_frame\":" << seed_images.last_requested()
                   << ",\"seed_start_steady_ns\":"
                   << std::chrono::duration_cast<std::chrono::nanoseconds>(
                          seed_start.time_since_epoch()).count()
                   << ",\"visual_wall_ms\":"
                   << std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - seed_start).count();
    if (startup_bias)
      initialization << ",\"gyro_bias\":[" << startup_bias->x() << ','
                     << startup_bias->y() << ',' << startup_bias->z() << ']';
    if (rest_start)
      initialization << ",\"stationary_begin_ns\":" << rest_start->begin_ns
                     << ",\"stationary_end_ns\":" << rest_start->end_ns
                     << ",\"startup_offset_ns\":" << rest_start->offset_ns
                     << ",\"clock_observed\":" << (rest_start->clock_observed ? "true" : "false");
    if (rest_start && rest_start->mounting_tilt) {
      const auto& tilt = *rest_start->mounting_tilt;
      initialization << ",\"mounting_tilt_rad\":[" << tilt.x() << ',' << tilt.y() << ",0]";
    }
    initialization << "}\n";
    initialization.close();
    if (!initialization)
      throw std::runtime_error("Cannot write monocular initialization report");
    std::cout << "[mono] initialized at frame " << init_frame
              << " points=" << init.triangulated << "\n";
  }
  const int first_frame = static_cast<int>(read_map(ReadMapMessage{}).frame_count);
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
  std::ofstream waits, timeline, vi_timing;
  const auto timeline_origin = FrameClock::now();
  if (config.profile_frontend) {
    if (vislam) {
      vi_timing.open(output / "vislam_timing.csv");
      if (!vi_timing) throw std::runtime_error("Cannot write VI timing");
      vi_timing << "frame,request_id,prepare_wait_ms,solve_ms,install_wait_ms,"
                   "finish_ms,ack_ms,history_age_ms,flow_reused,overlap_ms\n";
    }
    waits.open(output / "frontend_waits.csv");
    if (!waits) throw std::runtime_error("Cannot write frontend wait profile");
    waits << "frame,boundary_ms,snapshot_ms,commit_ms,history_ms\n";
    timeline.open(output / "frontend_timeline.csv");
    if (!timeline)
      throw std::runtime_error("Cannot write frontend timeline profile");
    timeline << std::setprecision(14)
        << "frame,before_frame_ms,frame_start_ms,image_ready_ms,published_ms,"
           "next_ready_ms,timestamp_ns,published_steady_ns\n";
  }
  struct PendingTimeline {
    int frame = -1;
    double before = 0, started = 0, image_ready = 0, published = 0;
    int64_t published_ns = 0;
  } pending_timeline;
  const auto timeline_ms = [&](FrameClock::time_point time) {
    return std::chrono::duration<double, std::milli>(time - timeline_origin)
        .count();
  };
  const auto write_timeline = [&](double next_ready) {
    const auto& t = pending_timeline;
    timeline << t.frame << ',' << t.before << ',' << t.started << ',' << t.image_ready
             << ',' << t.published << ',' << next_ready << ','
             << reader.timestamps()[t.frame] << ',' << t.published_ns << '\n';
    if (!timeline) throw std::runtime_error("Cannot write frontend timeline profile");
  };
  std::optional<PreparedStereoImages> ahead_image;
  std::optional<ViFlow> ahead_flow;
  std::shared_ptr<const DisplayMapSample> display_map;
  std::future<void> progress_write;
  auto finish_progress = [&] {
    if (progress_write.valid()) progress_write.get();
  };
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
    else if (hooks.before_frame) {
      // Synchronous frame-boundary clients may inspect the previous
      // checkpoint. The GUI uses before_frame_capture and never waits here.
      finish_progress();
      hooks.before_frame();
    }
    if (vislam)
      vislam->WaitForImage(reader.timestamps()[id],
                           id + 1 < count ? reader.timestamps()[id + 1] : 0);
    const auto frame_started = std::chrono::steady_clock::now();
    if (timeline.is_open() && pending_timeline.frame >= 0)
      write_timeline(timeline_ms(before_frame_started));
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
      if (ahead_image) {
        if (ahead_image->frame != id)
          throw std::logic_error("Wrong prefetched VI target");
        auto image = std::move(*ahead_image);
        ahead_image.reset();
        return image;
      }
      return image_input.Next(id, hooks.cancel_checkpoint);
    });
    const auto image_ready_at = FrameClock::now();
    image_input_log.Record(prepared);
    const auto& images = prepared.images;
    StereoLkPyramids stereo_flow(images);
    const auto stamp = [&](StereoFrame& target) {
      publisher.Stamp(target, images.left_exposure_seconds,
                      images.right_exposure_seconds);
    };
    FrameTrackingCallbacks callbacks;
    callbacks.prepare = stamp;
    callbacks.vislam = vislam.get();
    callbacks.flow = ahead_flow ? &*ahead_flow : nullptr;
    const bool publish_map =
        hooks.frame &&
        (id + 1 == count || !hooks.frame_snapshot_requested ||
         hooks.frame_snapshot_requested(id));
    callbacks.capture_candidates =
        publish_map || hooks.frame_images || hooks.display_frame;
    callbacks.deadline = MakeFrontendDeadline(
        frame_started, config.tracking_budget.soft_time_ms);
    BundleSubmitMetrics snapshot_feedback;
    const auto snapshot_started = FrameClock::now();
    auto requirements = tracker.Requirements(config.tracking_budget);
    if (vislam && (config.MonoMapMatching() || config.SpatialKeyframes()) &&
        vislam->GravityFromMap()) {
      requirements.summarize_keyframes = config.MonoMapMatching();
      requirements.spatial_keyframes = config.SpatialKeyframes();
      requirements.allow_spatial_revisits = config.vi_revisits;
      const auto baseline = vislam->TrackingBaseline();
      requirements.baseline_frame = baseline.first;
      requirements.baseline_partner = baseline.second;
    }
    // Regular matching uses the reference pair and compact per-point support.
    // Load full historical measurements only for the weak tracking retry,
    // before commit and without consuming BA feedback twice.
    const bool deferred_history = vislam && config.monocular && raw &&
                                  config.async_history;
    const auto capture = [&](bool retry) {
      auto request = std::make_shared<SnapshotRequirements>(requirements);
      if (!retry && deferred_history) request->copy_history_observations = false;
      PrepareSnapshotMessage message;
      message.requirements = std::move(request);
      message.budget = config.tracking_budget;
      message.drain_local_ba = message.wait_for_local_ba = !retry;
      message.request_id = static_cast<uint64_t>(id);
      if (!retry)
        message.on_feedback = [&](const BundleSubmitMetrics& metrics) {
          snapshot_feedback = metrics;
        };
      if (mapping_worker.Submit(std::move(message)) != LocalMappingSubmit::kAccepted)
        throw std::runtime_error("Local mapping snapshot was rejected");
      auto result = mapping_worker.WaitResult();
      if (!result) throw std::runtime_error("Local mapping snapshot failed");
      if (std::holds_alternative<CancelledResult>(*result)) throw Cancelled{};
      if (const auto* failure = std::get_if<FailureResult>(&*result))
        failure->Rethrow();
      auto* value = std::get_if<SnapshotResult>(&*result);
      if (!value || value->request_id != static_cast<uint64_t>(id))
        throw std::logic_error("Unexpected local mapping snapshot");
      if (snapshot_log.is_open() && value->snapshot) {
        const auto& selected = *value->snapshot;
        size_t key_count = 0, copied = 0;
        for (const auto& view : selected.frames()) {
          key_count += view.keyframe;
          copied += view.observations.size();
        }
        snapshot_log << id << ',' << selected.token().revision << ',' << retry << ','
                     << selected.token().reference_frame << ',' << requirements.host_frames.size()
                     << ',' << key_count << ',' << copied << ','
                     << selected.statistics().observations_retained << ','
                     << selected.statistics().points_retained << ',';
        const char* separator = "";
        for (const auto& view : selected.frames()) {
          snapshot_log << separator << view.id;
          separator = " ";
        }
        const auto& stats = selected.statistics();
        snapshot_log << ',' << requirements.baseline_frame << ',' << requirements.baseline_partner
                     << ',' << std::count_if(selected.points().begin(), selected.points().end(),
                          [](const auto& p) { return p.last_keyframe > p.first_keyframe; })
                     << ',' << stats.fixed_frames << ',' << stats.baseline_frames
                     << ',' << stats.covisible_frames << ',' << stats.spatial_frames
                     << ',' << stats.temporal_frames << ',' << stats.candidate_frames
                     << ',' << stats.candidate_observations << ',' << stats.outside_recent
                     << ',' << stats.oldest_outside_s << '\n';
      }
      return std::move(*value);
    };
    const auto snapshot_value = capture(false);
    const double snapshot_wait_ms = elapsed_ms(snapshot_started);
    if (deferred_history)
      callbacks.projection_snapshot = [&] { return capture(true).snapshot; };
    if (snapshot_feedback.applied_previous)
      telemetry.AddBundle(snapshot_feedback.timing);
    telemetry.RecordLocalBundle(id, "before_tracking", snapshot_feedback);
    const auto snapshot = snapshot_value.snapshot;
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
    if (auxiliary && tracked.failure == FrameTrackingFailure::kNone)
      auxiliary->Observe(images, tracked.tracking.frame);
    if (id > 0) {
      if (diagnostics_log) diagnostics_log->Record(tracked.tracking);
      write_budget(tracked.tracking);
      if (hooks.tracking) hooks.tracking(tracked.tracking);
    }
    if (tracked.failure != FrameTrackingFailure::kNone) {
      finish_progress();
      if (!config.long_term_fallback_input.empty()) {
        ReadMapMessage request;
        request.poses = true;
        auto rows = read_map(std::move(request)).poses;
        FallbackToLongTerm(reader, output, config, hooks, geometry, noise,
                           factory, session, tracker.optimizer(),
                           std::move(rows), id, count);
        return;
      }
      if (tracked.failure == FrameTrackingFailure::kTrackingAndRecovery) {
        ReadMapMessage request;
        request.poses = true;
        WriteTrajectoryFiles(output, "progress.csv", "progress.tum",
                             read_map(std::move(request)).poses, reader.rectification());
      }
      throw std::runtime_error(tracked.error);
    }
    local_map_observations += tracked.local_map_observations;
    auto diagnostics = std::move(tracked.diagnostics);
    auto decision = PrepareFrameCommit(
        *snapshot, snapshot_value.last_keyframe, snapshot_value.resources,
        keyframe_policy, frontend, images, tracked.tracking, config,
        callbacks.deadline);
    BundleSubmitMetrics commit_feedback;
    CommitFrameMessage message;
    message.keyframe = std::move(decision.keyframe);
    if (message.keyframe && config.monocular && vislam) {
      if (*config.rolling_shutter)
        message.keyframe->meters_per_unit = vislam->GravityFromMap() ? vislam->Scale() : 0.;
      else if (config.mono_scale_window_s > 0.)
        message.keyframe->meters_per_unit = vislam->Scale();
    }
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
    message.capture_display_map = hooks.display_frame &&
        (id == first_frame || id + 1 == count || !hooks.display_map_requested ||
         hooks.display_map_requested(id));
    message.after_admission = [&] {
      if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
    };
    message.on_feedback = [&](const BundleSubmitMetrics& metrics) {
      commit_feedback = metrics;
    };
    const bool split_vi = vislam && id > 0;
    const uint64_t request_id = static_cast<uint64_t>(id) + 1;
    message.defer_for_vislam = split_vi;
    message.request_id = request_id;
    message.after_commit = [&](LocalMappingBackend& backend) {
      auto context = make_updates(backend);
      mapping_worker.RunCommittedFrame(context, images);
      if (!split_vi) RefreshBackendLoad(context, id, "after_update");
    };
    const auto commit_started = FrameClock::now();
    if (mapping_worker.Submit(std::move(message)) !=
        LocalMappingSubmit::kAccepted)
      throw std::runtime_error("Local mapping commit transaction was rejected");
    auto commit_result = mapping_worker.WaitResult();
    const double prepare_ms = elapsed_ms(commit_started);
    const bool flow_reused = ahead_flow && ahead_flow->reused;
    ahead_flow.reset();
    double solve_ms = 0, install_ms = 0, history_age = 0, overlap_ms = 0;
    std::shared_ptr<const prior::SubmapSnapshot> prior_snapshot;
    if (commit_result &&
        std::holds_alternative<VislamPreparedResult>(*commit_result)) {
      const auto prepared = std::get<VislamPreparedResult>(*commit_result);
      if (!split_vi || prepared.frame != id ||
          prepared.request_id != request_id)
        throw std::logic_error("Unmatched VI preparation");
      if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
      if (clocked_vi && id + 1 < count)
        ahead_flow = vislam->PredictNextFlow(id + 1, reader.timestamps()[id + 1]);
      if (config.gnss_joint_viba && gnss)
        vislam->SetGnssInput(gnss->PendingWindow());
      const auto solve_start = FrameClock::now();
      const auto solve = [&] {
        vislam->Solve(hooks.cancel_checkpoint);
        return FrameClock::now();
      };
      // Starting and immediately joining a thread on every image buys
      // nothing when there is no independent next-image work.
      if (ahead_flow) {
        // One outstanding map version. The next image can run through
        // LK and stereo while the VI worker owns the isolated VI input.
        // The future joins on exceptional exit before the input is released.
        auto done = std::async(std::launch::async, solve);
        const auto begin = FrameClock::now();
        ahead_image = image_input.Next(id + 1);
        auto& flow = *ahead_flow;
        flow.matches = frontend.Track(images.left, ahead_image->images.left,
                                       flow.source, 1., flow.predictions,
                                       nullptr, nullptr,
                                       ahead_image->images.left_mask);
        if (!config.monocular)
          frontend.MatchStereo(ahead_image->images, flow.matches, !config.anchor_tracking);
        const auto end = FrameClock::now();
        const auto solved = done.get();
        solve_ms = std::chrono::duration<double, std::milli>(solved - solve_start).count();
        overlap_ms = std::max(0., std::chrono::duration<double, std::milli>(
            std::min(end, solved) - begin).count());
        telemetry.Add(Stage::kLocalBa, solve_ms);
      } else {
        measure(Stage::kLocalBa, solve);
        solve_ms = elapsed_ms(solve_start);
      }
      if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
      const auto install_start = FrameClock::now();
      CompleteVislamMessage completion{
          id, request_id, [&](LocalMappingBackend& backend) {
            auto context = make_updates(backend);
            mapping_worker.CompleteVislamFrame(context, images);
            if (prior_session && config.ViMapSubmaps())
              prior_snapshot = prior_session->CaptureLocal(
                  backend, id, reader.timestamps()[id],
                  config.monocular ? vislam->Scale() : 1., vislam->OdometrySegment());
            RefreshBackendLoad(context, id, "after_update");
            if (config.profile_frontend && config.historical_ba) {
              const auto load = context.local_ba->Load();
              if (load) history_age = load->oldest_job_age_ms.value_or(0);
            }
          }};
      if (mapping_worker.Submit(std::move(completion)) !=
          LocalMappingSubmit::kAccepted)
        throw std::runtime_error("VI completion submission failed");
      commit_result = mapping_worker.WaitResult();
      install_ms = elapsed_ms(install_start);
    }
    const auto acknowledged = FrameClock::now();
    const double commit_wait_ms = prepare_ms + install_ms;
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
    if (result.frame != id || result.request_id != request_id)
      throw std::logic_error("Unmatched frame commit");
    if (split_vi) {
      const auto finish_started = FrameClock::now();
      measure(Stage::kLocalBa, [&] { vislam->Finish(hooks.cancel_checkpoint); });
      if (config.gnss_joint_viba && gnss)
        gnss->RecordWindow(reader.timestamps()[id], vislam->GnssResult());
      if (vi_timing.is_open()) {
        vi_timing << id << ',' << request_id << ',' << prepare_ms << ','
                  << solve_ms << ',' << install_ms << ','
                  << elapsed_ms(finish_started) << ','
                  << timeline_ms(acknowledged) << ',' << history_age << ','
                  << flow_reused << ',' << overlap_ms << '\n';
        if (!vi_timing) throw std::runtime_error("Cannot record VI timing");
      }
    }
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
    const bool progress = id % 100 == 0 || id + 1 == count;
    const bool write_progress = progress && (!progress_write.valid() ||
        progress_write.wait_for(std::chrono::seconds(0)) == std::future_status::ready ||
        id + 1 == count);
    std::vector<TrajectoryPoseRow> progress_rows;
    std::vector<StereoFrame> frames_copy;
    std::vector<Landmark> points_copy;
    double history_wait_ms = 0.0;
    if (publish_map || write_progress) {
      const auto history_started = FrameClock::now();
      ReadMapMessage summary_request;
      summary_request.frames = publish_map;
      summary_request.poses = write_progress;
      summary_request.points = summary_request.keyframes = publish_map;
      summary_request.landmark_display = publish_map && bool(hooks.landmark_display);
      auto summary = read_map(std::move(summary_request));
      progress_rows = std::move(summary.poses);
      frames_copy = std::move(summary.frames);
      points_copy = std::move(summary.points);
      keyframes = std::move(summary.keyframes);
      if (publish_map && hooks.landmark_display)
        hooks.landmark_display(std::move(summary.landmark_display));
      history_wait_ms = elapsed_ms(history_started);
    }
    diagnostics.new_points =
        static_cast<int>(result.point_count - result.point_count_before);
    const auto alignment = vislam && wait_for_gravity
                               ? vislam->GravityFromMap()
                               : std::nullopt;
    if (vislam && (!wait_for_gravity || alignment)) {
      // Use the same committed extrinsics as IMU replay, including the
      // working camera rectification. Never publish a tentative rig update.
      const auto bc = vislam->BodyFromCamera();
      Eigen::Matrix4d body_from_camera = Eigen::Matrix4d::Identity();
      body_from_camera.topLeftCorner<3, 3>() = bc.rotation;
      body_from_camera.topRightCorner<3, 1>() = bc.translation;
      // Keep the live visual map in its native units. Convert the two
      // camera centres to metres before composing the physical lever arm.
      StereoFrame metric;
      metric.id = result.committed.id;
      metric.timestamp = result.committed.timestamp;
      metric.pose = result.committed.pose;
      if (config.monocular) {
        const auto map_from_gravity = Inverse(*alignment);
        metric.pose = Compose(metric.pose, map_from_gravity);
        if (!mono_odom_from_map) {
          mono_odom_from_map = *alignment;
        } else if (mono_scale != vislam->Scale()) {
          // Preserve the current odometry centre in metres when a scale
          // refinement changes the units used for future displacements.
          const auto pivot = mono_odom_from_map->Transform(result.odometry_pose.Center());
          mono_odom_from_map->translation += (mono_scale / vislam->Scale() - 1.) * pivot;
        }
        mono_scale = vislam->Scale();
        result.odometry_pose = Compose(result.odometry_pose, Inverse(*mono_odom_from_map));
        metric.pose.translation *= vislam->Scale();
        result.odometry_pose.translation *= vislam->Scale();
      }
      result.odometry_pose = vislam->PublishCameraOdometry(
          metric.timestamp, result.odometry_pose, result.committed.status == "tracking");
      if (!config.monocular && !config.multiview_odometry && alignment) {
        // The legacy stereo bridge and its loop corrections use cam0 axes.
        // Freeze a single output basis at gravity initialization so the GNSS
        // graph, IMU overlay and an independent CSV replay see the same odom.
        if (!stereo_map_from_gravity)
          stereo_map_from_gravity = Inverse(*alignment);
        metric.pose = Compose(metric.pose, Inverse(*alignment));
        result.odometry_pose =
            Compose(result.odometry_pose, *stereo_map_from_gravity);
      }
      result.online_pose = MakeOnlinePoseSample(
          metric, result.odometry_pose, body_from_camera,
          result.token, vislam->Loops() ? vislam->Loops()->Statistics().epoch
                                        : result.correction.epoch);
      if ((config.monocular || config.multiview_odometry || prior_session) && !gnss) {
        // With detection disabled the global frame is the odometry frame.
        // Keep the same outputs and visualizer for paired comparisons.
        auto update = vislam->Loops() ? vislam->Loops()->MapUpdate() : ViMapUpdate{};
        update.camera_offset_ns = vislam->CameraOffsetNs();
        result.online_pose->vi_map = std::make_shared<const ViMapUpdate>(std::move(update));
      }
      if (vislam->Loops()) {
        auto loop = vislam->Loops()->TakeEvent();
        if (loop && hooks.loop) hooks.loop(*loop);
      }
    }
    diagnostics.online_pose = std::move(result.online_pose);
    measure(Stage::kHooksOutput, [&] {
      if (prior_session && diagnostics.online_pose) {
        prior_session->Advance(images, result.committed.status == "tracking",
                               vislam->BodyFromCamera(), vislam->CameraOffsetNs(),
                               vislam->OdometrySegment(), *diagnostics.online_pose,
                               std::move(prior_snapshot));
        if (hooks.prior_pose && diagnostics.online_pose->prior_map)
          hooks.prior_pose(*diagnostics.online_pose->prior_map);
      }
      if (gnss && !diagnostics.online_pose && hooks.gnss_input)
        gnss->ObserveBeforeStart(result.committed.timestamp);
      if (gnss && diagnostics.online_pose) {
        const auto& local = *diagnostics.online_pose;
        diagnostics.global_pose =
            gnss->Advance(local.timestamp_ns, local.odom_from_body);
        if (diagnostics.global_pose && hooks.global_pose)
          hooks.global_pose(*diagnostics.global_pose);
      }
      if (online_log && diagnostics.online_pose)
        online_log->Append(result.frame, result.published_row,
                           result.odometry_pose,
                           diagnostics.online_pose.value());
      diagnostics.milliseconds =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - frame_started)
              .count();
      if (publish_map || hooks.frame_summary || hooks.frame_images || hooks.display_frame) {
        diagnostics.backend =
            RuntimeBackendDiagnostics{snapshot_wait_ms, commit_wait_ms,
                                      snapshot_value.resources.optimization};
        if (hooks.frame_summary)
          hooks.frame_summary(result.committed, diagnostics);
        if (hooks.frame_images)
          hooks.frame_images(images, result.committed, diagnostics);
        if (publish_map)
          hooks.frame(images, frames_copy, points_copy, keyframes, diagnostics);
        if (hooks.display_frame) {
          if (result.display_map) display_map = std::move(result.display_map);
          result.committed.pose = result.published_row.pose;
          auto display_frame = std::make_shared<const StereoFrame>(
              std::move(result.committed));
          std::optional<CameraPose> body_from_cam0;
          if (vislam) {
            body_from_cam0 = vislam->BodyFromCamera();
            // T_BW maps rectified working rays into the IMU. Undo the
            // virtual camera when drawing the physical sensor assembly.
            body_from_cam0->rotation =
                (body_from_cam0->rotation * reader.rectification()).eval();
          }
          hooks.display_frame({images, display_frame,
                               std::move(previous_display_frame),
                               std::move(diagnostics), display_map,
                               result.keyframe_count, result.point_count, body_from_cam0,
                               vislam && config.monocular ? vislam->Scale() : 1.});
          previous_display_frame = std::move(display_frame);
        }
      }
    });
    cycle_stats += tracked.cycle_statistics;
    previous = images;
    if (progress) {
      std::cout << "Frame " << id << '/' << count << ", tracks "
                << result.published_row.observations << ", keyframes "
                << result.keyframe_count << ", points " << result.point_count
                << std::endl;
      if (write_progress) {
        // One pending file pair. A slow disk can skip intermediate
        // snapshots, but final export and error handling always join it.
        finish_progress();
        progress_write = std::async(std::launch::async,
            [output, rows = std::move(progress_rows), rect = reader.rectification()] {
              WriteTrajectoryFiles(output, "progress.csv", "progress.tum", rows, rect);
            });
      }
    }
    telemetry.FlushBackendLoad();
    const double frontend_total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - frame_started)
            .count();
    telemetry.WriteFrame(id, frontend_total_ms);
    const auto published_at = FrameClock::now();
    if (timeline.is_open()) {
      pending_timeline = {id, timeline_ms(before_frame_started),
                          timeline_ms(frame_started),
                          timeline_ms(image_ready_at),
                          timeline_ms(published_at),
                          std::chrono::duration_cast<std::chrono::nanoseconds>(
                              published_at.time_since_epoch()).count()};
    }
    if (waits.is_open()) {
      waits << id << ',' << boundary_wait_ms << ',' << snapshot_wait_ms << ','
            << commit_wait_ms << ',' << history_wait_ms << '\n';
      if (!waits) throw std::runtime_error("Cannot write frontend wait sample");
    }
    frontend_finished_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    // Best-effort non-blocking timing record. Do not make the frontend wait
    // for a telemetry acknowledgement on the next frame.
    (void)mapping_worker.Submit(AsyncFrameMessage{id, frontend_total_ms});
  }
  if (vislam) vislam->StopPlayback();
  if (prior_session) prior_session->Drain();
  if (gnss) gnss->Finish();
  finish_progress();
  if (waits.is_open()) {
    waits.close();
    if (!waits) throw std::runtime_error("Cannot finish frontend wait profile");
  }
  if (timeline.is_open()) {
    if (pending_timeline.frame >= 0) write_timeline(pending_timeline.published);
    timeline.close();
    if (!timeline)
      throw std::runtime_error("Cannot finish frontend timeline profile");
  }
  if (vi_timing.is_open()) {
    vi_timing.close();
    if (!vi_timing) throw std::runtime_error("Cannot finish VI timing");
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
                         [&] { mapping_worker.DrainLandmarkCreation(); },
                         vislam ? vislam->GravityFromMap() : std::nullopt,
                         vislam ? vislam->BodyFromCamera() : CameraPose{},
                         vislam ? vislam->Scale() : 1.,
                         vislam ? vislam->FinalSeed() : nullptr,
                         vislam && vislam->Loops()
                             ? &vislam->Loops()->Statistics() : nullptr,
                         prior_session.get()});
  });
}

void ProcessEuroc(const std::filesystem::path& dataset,
                  const std::filesystem::path& output,
                  const StereoConfig& requested, const PipelineHooks& hooks) {
  const auto config = ValidateStereoPipelineConfig(requested);
  const StereoSequence sequence(dataset, config.image_mode, config.monocular);
  ProcessStereo(sequence, dataset, output, config, hooks);
}

void RunStereo(const StereoSequence& sequence,
               const std::filesystem::path& output,
               const StereoConfig& requested, const PipelineHooks& hooks,
               const std::filesystem::path& imu_root) {
  auto config = requested;
  config.image_mode = sequence.imageMode();
  if (config.monocular && !sequence.monocular())
    throw std::invalid_argument("A monocular run requires a monocular sequence");
  config.monocular = sequence.monocular();
  if (config.online_vislam && imu_root.empty())
    throw std::invalid_argument(
        "Online VISLAM needs an IMU root with imu0 data");
  if (!config.online_vislam &&
      (!imu_root.empty() || config.inertial_adjustment ||
       config.inertial_initialization || config.inertial_stationary))
    throw std::invalid_argument("Folder IMU input requires online VISLAM");
  ProcessStereo(sequence, imu_root, output,
                ValidateStereoPipelineConfig(config), hooks);
}
}  // namespace keyframe
