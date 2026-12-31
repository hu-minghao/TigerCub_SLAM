#include "tiger_vslam/stereo_run_summary.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/loop_bow.h"
#include "tiger_vslam/stereo_pipeline_config.h"

namespace keyframe {
namespace {
void WritePixelNoise(std::ostream& out, const PixelNoiseConfig& config,
                     const Eigen::Matrix2d& covariance) {
  out << "{\"sigma_u\":" << config.sigma_u << ",\"sigma_v\":" << config.sigma_v
      << ",\"correlation\":" << config.correlation << ",\"covariance\":[["
      << covariance(0, 0) << ',' << covariance(0, 1) << "],["
      << covariance(1, 0) << ',' << covariance(1, 1) << "]]}";
}
void WriteImuScale(std::ostream& out, const ImuNoiseScale& n) {
  out << "{\"gyro\":" << n.gyro << ",\"accel\":" << n.accel
      << ",\"gyro_walk\":" << n.gyro_walk
      << ",\"accel_walk\":" << n.accel_walk << '}';
}
}  // namespace
void WriteStereoRunSummary(const std::filesystem::path& output,
                           const StereoRunSummaryContext& c) {
  const auto& config = c.config;
  const bool raw = config.image_mode == StereoImageMode::kRawModel;
  const ObservationNoise noise(config.pixel_noise,
                               raw ? "raw_sensor_pixel" : "rectified_pixel");
  for (double value :
       {c.seconds, c.camera.baseline, config.visual_sigma, config.gravity_sigma,
        config.tracking_budget.soft_time_ms,
        config.async_loop_max_queue_wait_ms.value_or(0.0),
        config.async_pgo_time_ms, c.ordinary_refine_ms,
        c.local_ba_schedule_statistics.drain_ms,
        c.local_ba_statistics.maximum.selection_ms})
    if (!std::isfinite(value))
      throw std::invalid_argument("run manifest requires finite scalars");
  // The durable map transaction still has to finish after the VI solve.
  std::ofstream summary(output / (config.vi_map.empty() ? "run.json" : "run.vi-pending.json"));
  if (!summary) throw std::runtime_error("Cannot write run manifest");
  summary.imbue(std::locale::classic());
  summary << std::setprecision(17);
  const auto vi = c.metric_loops ? *c.metric_loops : MetricLoopStats{};
  const bool loops = c.async_session || c.metric_loops;
  const auto global_accepted =
      c.async_session ? c.async_session->applied_corrections() : vi.published;
  const AsyncLoopStatistics async_stats =
      c.async_session ? c.async_session->Statistics() : AsyncLoopStatistics{};
  summary << "{\"mode\":\"" << (config.monocular ? "monocular" : "stereo")
          << "\",\"metric_scale\":" << (config.monocular && !c.gravity_aligned ? "false" : "true")
          << ",\"image_processing\":\"" << (raw ? "raw" : "rectified")
          << "\",\"pose_frame\":\"physical_cam0\",\"state_pose_frame\":\""
          << (raw ? "physical_cam0" : "rectified_cam0")
          << "\",\"factor_kind\":\""
          << (config.monocular ? "monocular_left"
                               : (raw ? "model_pixel" : "rectified_stereo"))
          << "\",\"noise_version\":\"" << noise.version() << "\""
          << ",\"session_id\":" << c.session;
  summary << ",\"pixel_noise\":{\"domain\":\"" << noise.domain()
          << "\",\"units\":\"working_image_pixels\",\"left\":";
  WritePixelNoise(summary, config.pixel_noise.left,
                  noise.BaseCovariance(false));
  summary << ",\"right\":";
  WritePixelNoise(summary, config.pixel_noise.right,
                  noise.BaseCovariance(true));
  summary << ",\"inlier_confidence\":" << config.pixel_noise.inlier_confidence
          << ",\"patch_weight_convention\":\"sqrt_information_once\""
          << ",\"stages\":[\"main_pose_tracking\",\"window_ba\",\"joint_ba\"";
  if (!c.map_replayed) summary << ",\"local_map_refinement\"";
  if (config.online_vislam) summary << ",\"vislam_window\"";
  summary << ']'
          << ",\"exclusions\":[\"ransac_seed\",\"imu\",\"photometric\","
             "\"loop_specific\"";
  if (c.map_replayed) summary << ",\"legacy_archive_local_map_refinement\"";
  summary << "]}";
  const auto& budget = config.tracking_budget;
  summary << ",\"tracking_budget\":{\"max_frames\":" << budget.max_frames
          << ",\"max_points\":" << budget.max_points
          << ",\"max_observations\":" << budget.max_observations
          << ",\"max_local_candidates\":" << budget.max_local_candidates
          << ",\"max_local_additions\":" << budget.max_local_additions
          << ",\"max_recovery_entries\":" << budget.max_recovery_entries
          << ",\"pose_iterations\":" << budget.pose_iterations
          << ",\"pose_refine_iterations\":" << budget.pose_refine_iterations
          << ",\"soft_time_ms\":" << budget.soft_time_ms << "}";
  const auto& lb = config.local_ba_budget;
  const auto& stats = c.local_ba_statistics;
  const auto& actual = stats.maximum;
  summary << ",\"local_ba_budget\":{\"fixed_frames\":" << lb.fixed_frames
          << ",\"max_points\":" << lb.max_points
          << ",\"max_observations\":" << lb.max_observations
          << ",\"max_solver_passes\":"
          << (config.dense_local_adjustment ? 2 : 1)
          << ",\"submitted\":" << stats.submitted
          << ",\"applied\":" << stats.applied << ",\"busy\":" << stats.busy
          << ",\"stale_rejected\":" << stats.stale_rejected
          << ",\"skipped\":" << stats.skipped
          << ",\"maximum_active_frames\":" << actual.active_frames
          << ",\"maximum_fixed_frames\":" << actual.fixed_frames
          << ",\"maximum_ordinary_frames\":" << actual.ordinary_frames
          << ",\"maximum_points\":" << actual.points
          << ",\"maximum_observations\":" << actual.observations
          << ",\"maximum_scanned_frames\":" << actual.scanned_frames
          << ",\"maximum_scanned_observations\":" << actual.scanned_observations
          << ",\"maximum_iterations\":" << actual.iterations << "}";
  summary << ",\"local_ba_neighborhood\":{\"mode\":\""
          << LocalBaNeighborhoodName(config.historical_ba
                                     ? LocalBaNeighborhood::kCovisibility
                                     : lb.neighborhood)
          << "\",\"candidate_frame_limit\":" << kLocalBaCandidateFrameLimit
          << ",\"candidate_scan_limit\":" << kLocalBaCandidateScanLimit
          << ",\"construction_scan_limit\":" << lb.max_observations
          << ",\"maximum_candidate_frames\":" << actual.candidate_frames
          << ",\"maximum_candidate_scans\":" << actual.candidate_scans
          << ",\"maximum_active_scans\":" << actual.active_scans
          << ",\"maximum_historical_scans\":" << actual.historical_scans
          << ",\"maximum_historical_frames\":"
          << stats.maximum_historical_frames
          << ",\"maximum_historical_observations\":"
          << actual.historical_observations
          << ",\"maximum_historical_shared_points\":"
          << actual.historical_shared_points
          << ",\"maximum_selection_ms\":" << actual.selection_ms
          << ",\"submitted_historical_observations\":"
          << stats.submitted_historical_observations
          << ",\"submitted_historical_shared_points\":"
          << stats.submitted_historical_shared_points
          << ",\"submitted_no_historical_constraint\":"
          << stats.submitted_no_historical_constraint
          << ",\"submitted_candidate_scan_truncated\":"
          << stats.submitted_candidate_scan_truncated << "}";
  const auto& schedule = c.local_ba_schedule_statistics;
  const size_t pending = schedule.requested - schedule.submitted -
                         schedule.superseded - schedule.skipped -
                         schedule.cancelled;
  summary << ",\"local_ba_schedule\":{\"enabled\":"
          << (config.defer_local_ba ? "true" : "false")
          << ",\"requested\":" << schedule.requested
          << ",\"submitted\":" << schedule.submitted
          << ",\"superseded\":" << schedule.superseded
          << ",\"skipped\":" << schedule.skipped
          << ",\"cancelled\":" << schedule.cancelled
          << ",\"deferred\":" << schedule.deferred << ",\"pending\":" << pending
          << ",\"drain_ms\":" << schedule.drain_ms << "}";
  if (c.geometry) {
    summary << ",\"source_calibration_fingerprint\":\""
            << c.geometry->physicalModel()->fingerprint()
            << "\",\"working_calibration_fingerprint\":\""
            << c.geometry->workingModel()->fingerprint()
            << "\",\"left_image_geometry_id\":\"" << c.geometry->left().id()
            << "\",\"right_image_geometry_id\":\"" << c.geometry->right().id()
            << "\",\"left_coordinate_domain\":\""
            << (raw ? "raw_sensor_pixel" : "rectified_pixel")
            << "\",\"right_coordinate_domain\":\""
            << (raw ? "raw_sensor_pixel" : "rectified_pixel") << "\"";
  }
  summary
      << ",\"completed\":true,\"frames\":" << c.frames
      << ",\"keyframes\":" << c.keyframes << ",\"landmarks\":" << c.landmarks
      << ",\"elapsed_s\":" << c.seconds
      << ",\"features\":" << EffectiveFeatureTarget(config)
      << ",\"support_diagnostics\":"
      << (config.support_diagnostics ? "true" : "false")
      << ",\"keyframe_gap\":" << config.keyframe_gap
      << ",\"ba_window\":" << config.ba_window
      << ",\"ba_iterations\":" << EffectiveLocalBaIterations(config)
      << ",\"rolling_shutter\":" << (config.rolling_shutter.value_or(false) ? "true" : "false")
      << ",\"track_ray_check\":" << (config.track_ray_check.value_or(false) ? "true" : "false")
      << ",\"track_ray_use_imu\":" << (config.track_ray_use_imu ? "true" : "false")
      << ",\"image_rate_hz\":" << config.image_rate_hz
      << ",\"mono_stationary_start\":" << (config.mono_stationary_start ? "true" : "false")
      << ",\"track_outliers\":" << (config.track_outliers ? "true" : "false")
      << ",\"mono_map_matching\":" << (config.MonoMapMatching() ? "true" : "false")
      << ",\"spatial_keyframes\":" << (config.SpatialKeyframes() ? "true" : "false")
      << ",\"track_ray_window_s\":" << config.track_ray_window_s
      << ",\"track_ray_threshold_deg\":" << config.track_ray_threshold_deg
      << ",\"temporal_orb_check\":" << (config.temporal_orb_check ? "true" : "false")
      << ",\"temporal_orb_max_hamming\":" << config.temporal_orb_max_hamming
      << ",\"global_iterations\":" << config.global_iterations
      << ",\"ordinary_refine_ms\":" << c.ordinary_refine_ms
      << ",\"final_loop_refinement_committed\":"
      << (c.final_loop_refinement_committed ? "true" : "false")
      << ",\"local_ba\":" << (config.bundle_adjustment ? "true" : "false")
      << ",\"local_map_tracking\":"
      << (config.local_map_tracking ? "true" : "false")
      << ",\"local_map_observations\":" << c.local_map_observations
      << ",\"loop_closures\":" << global_accepted
      << ",\"async_loop_closure\":" << (loops ? "true" : "false")
      << ",\"loop_model\":\"" << LoopModelName(ResolveLoopModel(config)) << '"'
      << ",\"compare_loop_models\":" << (config.compare_loop_models ? "true" : "false")
      << ",\"async_history\":" << (config.async_history ? "true" : "false")
      << ",\"metric_loop_verified\":" << vi.verified
      << ",\"metric_loop_accepted\":" << vi.accepted
      << ",\"metric_loop_dropped\":" << vi.dropped
      << ",\"vi_final_policy\":\"" << config.ViFinalPolicy() << '"'
      << ",\"vi_revisits\":" << (config.online_vislam && config.vi_revisits ? "true" : "false")
      << ",\"vi_final_executed\":" << (c.vi_final_executed ? "true" : "false")
      << ",\"vi_final_ground_height_m\":" << c.vi_final_ground_height_m
      << ",\"realtime_priority\":"
      << (config.realtime_priority.value_or(false) ? "true" : "false")
      << ",\"async_loop_keyframe_stride\":"
      << config.async_loop_keyframe_stride.value_or(1)
      << ",\"async_loop_max_queue_wait_ms\":"
      << config.async_loop_max_queue_wait_ms.value_or(0.0)
      << ",\"async_pgo_time_ms\":" << config.async_pgo_time_ms
      << ",\"profile_frontend\":"
      << (config.profile_frontend ? "true" : "false")
      << ",\"vi_relative_covariance\":"
      << (config.vi_relative_covariance ? "true" : "false")
      << ",\"record_optimization_stages\":"
      << (config.record_optimization_stages ? "true" : "false")
      << ",\"record_online_odometry\":"
      << (config.record_online_odometry ? "true" : "false")
      << ",\"async_queued_tasks\":" << (vi.submitted + async_stats.enqueued)
      << ",\"async_processed_tasks\":" << (vi.processed + async_stats.processed)
      << ",\"async_applied_corrections\":"
      << global_accepted
      << ",\"async_epoch\":" << (c.async_session ? c.async_session->epoch() : vi.epoch)
      << ",\"global_loop_closures_accepted\":" << global_accepted
      << ",\"loop_vocabulary_version\":\""
      << (loops ? LoopVocabulary::Version() : "disabled")
      << "\",\"loop_vocabulary_sha256\":\""
      << (c.async_session ? c.async_session->vocabulary_sha256()
                          : c.metric_loops ? LoopVocabularySha256(config.loop_vocabulary) : "") << '"'
      << ",\"temporal_cycle\":{\"enabled\":"
      << (config.stereo_temporal_cycle ? "true" : "false")
      << ",\"right_tracks_attempted\":" << c.cycle_stats.right_tracks_attempted
      << ",\"right_tracks_valid\":" << c.cycle_stats.right_tracks_valid
      << ",\"unassessable_checks\":" << c.cycle_stats.unassessable_checks
      << ",\"measurement_checks\":" << c.cycle_stats.measurement_checks
      << ",\"rejection_events\":" << c.cycle_stats.rejection_events << '}'
      << ",\"keyframe_lifecycle\":{\"enabled\":"
      << (c.keyframe_lifecycle_evaluation ? "true" : "false")
      << ",\"rows\":" << c.keyframe_lifecycle_statistics.rows
      << ",\"evaluated\":" << c.keyframe_lifecycle_statistics.evaluated
      << ",\"protected\":"
      << c.keyframe_lifecycle_statistics.protected_candidates
      << ",\"insufficient\":" << c.keyframe_lifecycle_statistics.insufficient
      << ",\"retired\":" << c.keyframe_lifecycle_statistics.retired
      << ",\"reclaimed_observations\":"
      << c.keyframe_lifecycle_statistics.reclaimed_observations
      << ",\"reclaimed_observation_bytes\":"
      << c.keyframe_lifecycle_statistics.reclaimed_observation_bytes << '}'
      << ",\"memory\":{\"relocalizer_bytes\":" << c.relocalizer_bytes << '}'
      << ",\"dense_local_ba\":"
      << (config.dense_local_adjustment ? "true" : "false")
      << ",\"map_replayed\":" << (c.map_replayed ? "true" : "false")
      << ",\"anchor_tracking\":" << (config.anchor_tracking ? "true" : "false")
      << ",\"multiview\":"
      << (config.multiview_triangulation ? "true" : "false")
      << ",\"model_multiview\":" << (config.model_multiview ? "true" : "false")
      << ",\"cross_keyframe_landmarks\":"
      << (config.cross_keyframe_landmarks.value_or(false) ? "true" : "false")
      << ",\"stereo_depth_filter\":"
      << (config.stereo_depth_filter.value_or(false) ? "true" : "false")
      << ",\"weak_depth_rescue\":"
      << (config.weak_depth_rescue.value_or(false) ? "true" : "false")
      << ",\"cross_keyframe_association\":"
      << (config.cross_keyframe_association ? "true" : "false")
      << ",\"recent_full_states\":" << config.recent_full_states
      << ",\"mono_scale_window_s\":" << config.mono_scale_window_s
      << ",\"vehicle_motion\":" << (config.vehicle_motion ? "true" : "false")
      << ",\"vehicle_ground\":" << (config.vehicle_ground ? "true" : "false");
  if (config.vehicle_velocity) {
    const auto& v = *config.vehicle_velocity;
    const auto& f = v.forward_imu;
    const auto& p = v.axle_imu_m;
    summary << ",\"vehicle_velocity\":{\"forward_imu\":[" << f.x() << ',' << f.y()
            << ',' << f.z() << "],\"axle_imu_m\":[" << p.x() << ',' << p.y() << ','
            << p.z() << "],\"sigma_mps\":" << v.sigma_mps << '}';
  }
  summary << ",\"mono_fast_init\":" << (config.mono_fast_init ? "true" : "false")
      << ",\"vislam_window_hz\":" << config.vislam_window_hz
      << ",\"online_calibration\":" << (config.online_calibration ? "true" : "false")
      << ",\"estimate_time_offset\":" << (config.estimate_time_offset ? "true" : "false")
      << ",\"estimate_extrinsic_rotation\":" << (config.EstimateRotation() ? "true" : "false")
      << ",\"estimate_extrinsic_translation\":" << (config.EstimateTranslation() ? "true" : "false")
      << ",\"calibration_update_hz\":" << config.calibration_update_hz
      << ",\"gyro_noise_scale\":" << config.gyro_noise_scale
      << ",\"accel_noise_scale\":" << config.imu_noise_scale
      << ",\"gyro_walk_scale\":" << config.gyro_walk_scale
      << ",\"accel_walk_scale\":" << config.accel_walk_scale
      << ",\"multiview_history_noise\":";
  WriteImuScale(summary, config.multiview_history_noise);
  if (config.multiview_weak_history_noise) {
    summary << ",\"multiview_weak_history_noise\":";
    WriteImuScale(summary, *config.multiview_weak_history_noise);
  }
  summary << ",\"multiview_refinement_noise\":";
  WriteImuScale(summary, config.multiview_refinement_noise);
  if (config.multiview_camera_rotation_sigma_rad > 0.)
    summary << ",\"multiview_camera_rotation_sigma_rad\":"
            << config.multiview_camera_rotation_sigma_rad;
  summary << ",\"multiview_gyro_rotation_sigma_rad\":" << config.multiview_gyro_rotation_sigma_rad
      << ",\"multiview_gyro_response_sigma\":" << config.multiview_gyro_response_sigma
      << ",\"multiview_right_yaw_sigma_rad\":" << config.multiview_right_yaw_sigma_rad
      << ",\"time_offset_prior_sigma\":" << config.time_offset_prior_sigma
      << ",\"camera_imu_offset_s\":" << config.camera_imu_offset_s
      << ",\"historical_ba\":" << (config.historical_ba ? "true" : "false")
      << ",\"online_vislam\":" << (config.online_vislam ? "true" : "false")
      << ",\"gnss_mode\":\"" << GnssModeName(config.gnss_mode) << '"'
      << ",\"gnss_joint_viba\":" << (config.gnss_joint_viba ? "true" : "false")
      << ",\"deterministic_vi_replay\":" << (config.deterministic_vi_replay ? "true" : "false")
      << ",\"gravity_aligned\":" << (c.gravity_aligned ? "true" : "false")
      << ",\"odometry_gravity_aligned\":"
      << (c.gravity_aligned && config.UsesGravityOdometry() ? "true" : "false")
      << ",\"imu_metric_scale\":" << c.imu_metric_scale
      << ",\"online_preintegration\":"
      << (!config.online_vislam ? "\"disabled\""
          : *config.online_vislam == PreintegrationMethod::kTangent
              ? "\"tangent\""
              : "\"midpoint\"")
      << ",\"inertial_ba\":" << (config.inertial_adjustment ? "true" : "false")
      << ",\"inertial_initialization\":"
      << (config.inertial_initialization ? "true" : "false")
      << ",\"inertial_stationary\":"
      << (config.inertial_stationary ? "true" : "false")
      << ",\"inertial_rounds\":" << config.inertial_rounds
      << ",\"inertial_solver\":\"" << config.inertial_solver << '\"'
      << ",\"multiview_odometry\":" << (config.multiview_odometry ? "true" : "false");
  if (!config.auxiliary_cameras.empty()) {
    const auto mode = config.auxiliary_mode;
    summary << ",\"auxiliary_mode\":\""
        << (mode == AuxiliaryMode::kTemporal ? "temporal" :
            mode == AuxiliaryMode::kShared ? "shared" : "combined")
        << "\",\"auxiliary_cameras\":[";
    for (size_t j = 0; j < config.auxiliary_cameras.size(); ++j)
      summary << (j ? "," : "") << config.auxiliary_cameras[j];
    summary << "]";
  }
  summary
      << ",\"synchronized_replay_mapping\":"
      << (c.synchronized_replay_mapping ? "true" : "false")
      << ",\"stereo_pitch_calibration\":"
      << (config.stereo_pitch_calibration ? "true" : "false")
      << ",\"visual_sigma_px\":" << config.visual_sigma
      << ",\"photometric_stereo\":"
      << (config.photometric_stereo ? "true" : "false")
      << ",\"photometric_bundle\":"
      << (config.photometric_bundle ? "true" : "false")
      << ",\"inertial_stride\":" << config.inertial_stride
      << ",\"gravity_magnitude_m_s2\":" << config.gravity_magnitude
      << ",\"gravity_prior_sigma_m_s2\":" << config.gravity_sigma
      << ",\"constant_inertial_bias\":"
      << (config.constant_inertial_bias ? "true" : "false")
      << ",\"stereo_baseline_m\":" << c.camera.baseline << "}\n";
  summary.flush();
  if (!summary) throw std::runtime_error("Cannot finish run manifest");
}
}  // namespace keyframe
