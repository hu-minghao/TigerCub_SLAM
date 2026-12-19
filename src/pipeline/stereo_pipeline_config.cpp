#include "tiger_vslam/stereo_pipeline_config.h"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/map_export.h"

namespace keyframe {
int EffectiveFeatureTarget(const StereoConfig& config) {
  if (!config.realtime_priority.value_or(false))
    return config.features.value_or(1200);
  const bool raw = config.image_mode == StereoImageMode::kRawModel;
  return config.features.value_or(raw ? 160 : 250);
}

std::optional<std::chrono::steady_clock::time_point> MakeFrontendDeadline(
    std::chrono::steady_clock::time_point started, double soft_time_ms) {
  using Clock = std::chrono::steady_clock;
  if (!std::isfinite(soft_time_ms) || soft_time_ms < 0)
    throw std::invalid_argument("Invalid frontend time budget");
  if (soft_time_ms == 0) return std::nullopt;
  const auto available = Clock::time_point::max() - started;
  if (soft_time_ms >=
      std::chrono::duration<double, std::milli>(available).count())
    return Clock::time_point::max();
  return started + std::chrono::duration_cast<Clock::duration>(
                       std::chrono::duration<double, std::milli>(soft_time_ms));
}
int EffectiveLocalBaIterations(const StereoConfig& config) {
  const bool raw_monocular =
      config.monocular && config.image_mode == StereoImageMode::kRawModel;
  return config.ba_iterations.value_or(raw_monocular ? 16 : 8);
}
StereoConfig LoadBackendConfig(const std::filesystem::path& path,
                               StereoConfig requested) {
  try {
    const auto yaml = YAML::LoadFile(path.string());
    if (!yaml.IsMap())
      throw std::invalid_argument("Expected use_imu: true or false");
    bool has_switch = false, has_method = false, has_history = false;
    bool has_recent = false, has_rate = false;
    std::unordered_set<std::string> mapping_keys, calibration_keys;
    for (const auto& item : yaml) {
      const auto key = item.first.as<std::string>();
      if (key == "cross_keyframe_landmarks" || key == "stereo_depth_filter" ||
          key == "weak_depth_rescue") {
        if (!mapping_keys.insert(key).second)
          throw std::invalid_argument("Duplicate mapping key " + key);
        continue;
      }
      if (key == "gyro_noise_scale" || key == "accel_noise_scale" ||
          key == "gyro_walk_scale" || key == "accel_walk_scale" ||
          key == "online_calibration" || key == "estimate_time_offset" ||
          key == "estimate_extrinsic_rotation" ||
          key == "estimate_extrinsic_translation" || key == "time_offset" ||
          key == "time_offset_prior_sigma" || key == "calibration_update_hz") {
        if (!calibration_keys.insert(key).second)
          throw std::invalid_argument("Duplicate calibration key " + key);
        continue;
      }
      if (key == "use_imu" && !has_switch)
        has_switch = true;
      else if (key == "preintegration" && !has_method)
        has_method = true;
      else if (key == "historical_ba" && !has_history)
        has_history = true;
      else if (key == "recent_full_states" && !has_recent)
        has_recent = true;
      else if (key == "vislam_window_hz" && !has_rate)
        has_rate = true;
      else
        throw std::invalid_argument("Unknown or duplicate backend key " + key);
    }
    const auto boolean = [&](const char* key, bool fallback) {
      if (!yaml[key]) return fallback;
      const auto value = yaml[key].Scalar();
      if (value == "true" || value == "1") return true;
      if (value == "false" || value == "0") return false;
      throw std::invalid_argument(std::string("Expected boolean for ") + key);
    };
    // Parse even overridden keys so invalid YAML cannot be hidden by CLI flags.
    const auto mapping = [&](const char* key, std::optional<bool>& option) {
      if (!mapping_keys.count(key)) return;
      const bool configured = boolean(key, false);
      if (!option.has_value()) option = configured;
    };
    mapping("cross_keyframe_landmarks", requested.cross_keyframe_landmarks);
    mapping("stereo_depth_filter", requested.stereo_depth_filter);
    mapping("weak_depth_rescue", requested.weak_depth_rescue);
    if (!has_switch || !yaml["use_imu"].IsScalar())
      throw std::invalid_argument("Expected use_imu: true or false");
    const auto enabled = yaml["use_imu"].Scalar();
    if (enabled != "true" && enabled != "false" && enabled != "1" &&
        enabled != "0")
      throw std::invalid_argument("Expected use_imu: true or false");
    if (has_method && !yaml["preintegration"].IsScalar())
      throw std::invalid_argument("Expected preintegration: tangent or midpoint");
    const auto method = has_method ? yaml["preintegration"].Scalar() : "tangent";
    if (method != "tangent" && method != "midpoint")
      throw std::invalid_argument("Expected preintegration: tangent or midpoint");
    if (has_history) {
      const auto value = yaml["historical_ba"].Scalar();
      if (value != "true" && value != "false" && value != "1" && value != "0")
        throw std::invalid_argument("Expected historical_ba: true or false");
      requested.historical_ba = value == "true" || value == "1";
    }
    if (has_recent) {
      const auto count = yaml["recent_full_states"].as<int>(-1);
      if (count != 0 && count < 2)
        throw std::invalid_argument("Expected recent_full_states: 0 or >= 2");
      requested.recent_full_states = count;
    }
    if (has_rate) {
      requested.vislam_window_hz = yaml["vislam_window_hz"].as<int>(-1);
      if (requested.vislam_window_hz < 0)
        throw std::invalid_argument(
            "Expected vislam_window_hz: 0 or positive integer");
    }
    if (enabled == "false" || enabled == "0") {
      if (!calibration_keys.empty())
        throw std::invalid_argument("Calibration settings require use_imu: true");
      if (requested.vislam_window_hz)
        throw std::invalid_argument("vislam_window_hz requires use_imu: true");
      if (requested.recent_full_states)
        throw std::invalid_argument(
            "recent_full_states requires use_imu: true");
      if (requested.historical_ba)
        throw std::invalid_argument("historical_ba requires use_imu: true");
      if (requested.online_vislam || requested.inertial_adjustment ||
          requested.inertial_initialization || requested.inertial_stationary ||
          requested.camera_imu_offset_s != 0 ||
          !requested.estimate_time_offset || requested.estimate_imu_extrinsics)
        throw std::invalid_argument("use_imu: false conflicts with IMU options");
      return requested;
    }
    requested.online_calibration =
        boolean("online_calibration", requested.online_calibration);
    const bool estimate_time = boolean("estimate_time_offset", true);
    requested.estimate_time_offset &= estimate_time;
    requested.estimate_extrinsic_rotation = boolean(
        "estimate_extrinsic_rotation", requested.estimate_extrinsic_rotation);
    requested.estimate_extrinsic_translation =
        boolean("estimate_extrinsic_translation",
                requested.estimate_extrinsic_translation);
    const auto number = [&](const char* key, double fallback) {
      if (!yaml[key]) return fallback;
      const double v = yaml[key].as<double>(NAN);
      if (!std::isfinite(v))
        throw std::invalid_argument(std::string("Expected number for ") + key);
      return v;
    };
    requested.gyro_noise_scale =
        number("gyro_noise_scale", requested.gyro_noise_scale);
    requested.imu_noise_scale =
        number("accel_noise_scale", requested.imu_noise_scale);
    requested.gyro_walk_scale =
        number("gyro_walk_scale", requested.gyro_walk_scale);
    requested.accel_walk_scale =
        number("accel_walk_scale", requested.accel_walk_scale);
    requested.camera_imu_offset_s =
        number("time_offset", requested.camera_imu_offset_s);
    requested.time_offset_prior_sigma =
        number("time_offset_prior_sigma", requested.time_offset_prior_sigma);
    requested.calibration_update_hz =
        number("calibration_update_hz", requested.calibration_update_hz);
    const auto selected = method == "tangent" ? PreintegrationMethod::kTangent
                                              : PreintegrationMethod::kMidpoint;
    if (has_method && requested.online_vislam &&
        requested.online_vislam != selected)
      throw std::invalid_argument("Conflicting preintegration options");
    requested.online_vislam = requested.online_vislam.value_or(selected);
    return requested;
  } catch (const YAML::Exception& e) {
    throw std::invalid_argument("Cannot read backend config " + path.string() +
                                ": " + e.what());
  }
}

StereoConfig ValidateStereoPipelineConfig(const StereoConfig& requested) {
  StereoConfig config = requested;
  config.ba_iterations = EffectiveLocalBaIterations(config);
  if (config.temporal_orb_max_hamming < 0 ||
      config.temporal_orb_max_hamming > kTemporalOrbDescriptorBits)
    throw std::invalid_argument("--lk-orb-threshold must be between 0 and 256");
  const bool live = IsLiveStereoMapping(config);
  if (!std::isfinite(config.camera_imu_offset_s) ||
      std::abs(config.camera_imu_offset_s) > 1.)
    throw std::invalid_argument("Invalid camera to IMU time offset");
  if (!config.online_vislam &&
      (config.camera_imu_offset_s != 0 || !config.estimate_time_offset ||
       config.EstimateRotation() || config.EstimateTranslation() ||
       config.online_calibration))
    throw std::invalid_argument("IMU calibration options require --vislam");
  if (!std::isfinite(config.time_offset_prior_sigma) ||
      config.time_offset_prior_sigma <= 0)
    throw std::invalid_argument("time_offset_prior_sigma must be positive");
  if (!std::isfinite(config.calibration_update_hz) ||
      config.calibration_update_hz <= 0)
    throw std::invalid_argument("calibration_update_hz must be positive");
  if (config.online_calibration && !config.EstimateRotation() &&
      !config.EstimateTranslation() && !config.estimate_time_offset)
    throw std::invalid_argument("online_calibration requires a free parameter");
  for (const double scale : {config.imu_noise_scale, config.gyro_noise_scale,
                             config.gyro_walk_scale, config.accel_walk_scale})
    if (!std::isfinite(scale) || scale <= 0)
      throw std::invalid_argument("Invalid IMU noise scale");
  if (!std::isfinite(config.vislam_solve_budget_ms) ||
      config.vislam_solve_budget_ms < 0)
    throw std::invalid_argument("Invalid VISLAM solve budget");
  if (config.vislam_window_hz < 0 ||
      (config.vislam_window_hz && !config.online_vislam))
    throw std::invalid_argument(
        "Invalid vislam_window_hz for selected backend");
  if (config.recent_full_states &&
      (!config.online_vislam || config.recent_full_states < 2))
    throw std::invalid_argument(
        "recent_full_states requires online VISLAM and at least two full states");
  if (config.historical_ba &&
      (!config.online_vislam || !config.bundle_adjustment ||
       config.dense_local_adjustment || *config.ba_iterations <= 0))
    throw std::invalid_argument(
        "historical_ba requires online VISLAM and enabled sparse BA with positive iterations");
  if (config.online_vislam && config.ba_window < 2)
    throw std::invalid_argument("--vislam requires at least two keyframes");
  if (config.online_vislam && config.ba_window == 10) config.ba_window = 40;
  if (config.online_vislam && (!live || config.monocular))
    throw std::invalid_argument("--vislam requires live stereo mapping");
  if (config.online_vislam && config.inertial_adjustment &&
      (config.inertial_stride != 1 || config.constant_inertial_bias ||
       config.gravity_sigma != 0 || config.inertial_rounds < 1))
    throw std::invalid_argument(
        "VISLAM final BA requires per-frame biases, stride 1 and fixed gravity");
  if (config.monocular) {
    if (!live ||
        !config.long_term_fallback_input.empty() ||
        config.inertial_adjustment || config.inertial_initialization ||
        config.inertial_stationary || config.constant_inertial_bias ||
        config.save_map || config.save_long_term_map ||
        config.record_online_odometry ||
        config.support_diagnostics || config.reclaim_retired_payloads ||
        config.stereo_temporal_cycle || config.photometric_stereo ||
        config.photometric_bundle || config.multiview_triangulation ||
        config.model_multiview || config.cross_keyframe_association ||
        config.cross_keyframe_landmarks.value_or(false))
      throw std::invalid_argument(
          "Monocular mapping requires live input and options without stereo "
          "measurements, metric odometry or map persistence");
    config.anchor_tracking = false;
    config.local_map_tracking = false;
  }
  config.cross_keyframe_landmarks = config.cross_keyframe_landmarks.value_or(
      live && !config.monocular && !config.reclaim_retired_payloads);
  config.stereo_depth_filter = config.stereo_depth_filter.value_or(
      config.online_vislam.has_value() || *config.cross_keyframe_landmarks);
  config.weak_depth_rescue = config.weak_depth_rescue.value_or(
      config.online_vislam.has_value() && *config.stereo_depth_filter);
  if (*config.stereo_depth_filter && (!live || config.monocular))
    throw std::invalid_argument("stereo_depth_filter requires live stereo mapping");
  if (*config.weak_depth_rescue && !*config.stereo_depth_filter)
    throw std::invalid_argument("weak_depth_rescue requires stereo_depth_filter");
  const bool supports_priority = live && !config.dense_local_adjustment;
  const bool priority = config.realtime_priority.value_or(supports_priority);
  if (priority && !supports_priority)
    throw std::invalid_argument(
        "--realtime-priority requires live mapping and sparse local BA");
  config.realtime_priority = priority;
  config.async_loop_keyframe_stride =
      config.async_loop_keyframe_stride.value_or(priority && !config.monocular
                                                     ? 2 : 1);
  if (*config.async_loop_keyframe_stride <= 0)
    throw std::invalid_argument(
        "--async-loop-keyframe-stride must be positive");
  const double queue_wait_ms =
      config.async_loop_max_queue_wait_ms.value_or(priority ? 300.0 : 0.0);
  config.async_loop_max_queue_wait_ms = queue_wait_ms;
  if (config.online_vislam) config.defer_local_ba = false;
  if (live && !config.online_vislam && config.bundle_adjustment &&
      !config.dense_local_adjustment)
    config.defer_local_ba = true;
  if (!std::isfinite(queue_wait_ms) || queue_wait_ms < 0)
    throw std::invalid_argument(
        "--async-loop-max-queue-wait-ms must be finite and nonnegative");
  if (!std::isfinite(config.async_pgo_time_ms) || config.async_pgo_time_ms < 0)
    throw std::invalid_argument(
        "--async-pgo-time-ms must be finite and nonnegative");
  if (config.image_mode != StereoImageMode::kRectified &&
      config.image_mode != StereoImageMode::kRawModel)
    throw std::invalid_argument("Invalid stereo image mode");
  try {
    ObservationNoise noise(config.pixel_noise,
                           config.image_mode == StereoImageMode::kRawModel
                               ? "raw_sensor_pixel"
                               : "rectified_pixel");
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("Invalid pixel noise: ") +
                                e.what());
  }
  const auto& budget = config.tracking_budget;
  if (budget.max_frames < 2 || budget.max_points < 30 ||
      budget.max_observations < 30 || budget.max_local_candidates <= 0 ||
      budget.max_local_additions <= 0 || budget.max_recovery_entries <= 0 ||
      budget.pose_iterations <= 0 || budget.pose_refine_iterations <= 0 ||
      !std::isfinite(budget.soft_time_ms) || budget.soft_time_ms < 0)
    throw std::invalid_argument("Invalid tracking budget");
  const auto& local = config.local_ba_budget;
  if (local.fixed_frames < 0 || local.max_points < 30 ||
      local.max_observations < 60)
    throw std::invalid_argument("Invalid local BA budget");
  LocalBaNeighborhoodName(local.neighborhood);
  if (local.neighborhood != LocalBaNeighborhood::kLegacy &&
      (!config.bundle_adjustment || config.dense_local_adjustment ||
       !config.map_input.empty()))
    throw std::invalid_argument(
        "--ba-neighborhood requires background local BA and no --refine-map");
  if (config.defer_local_ba &&
      (!config.bundle_adjustment || config.dense_local_adjustment ||
       !config.map_input.empty()))
    throw std::invalid_argument(
        "--defer-local-ba requires background local BA and no --refine-map");
  if (config.image_mode == StereoImageMode::kRawModel &&
      (config.multiview_triangulation || config.photometric_bundle ||
       config.dense_local_adjustment ||
       config.inertial_initialization || config.inertial_stationary ||
       config.constant_inertial_bias || config.support_diagnostics ||
       !config.map_input.empty() || config.save_map))
    throw std::invalid_argument("Unsupported option in raw image mode");
  if (config.model_multiview && config.multiview_triangulation)
    throw std::invalid_argument(
        "--model-multiview cannot be combined with --multiview");
  if ((*config.cross_keyframe_landmarks || config.cross_keyframe_association ||
       config.model_multiview) &&
      !live)
    throw std::invalid_argument(
        "Local landmark maintenance requires live mapping");
  if (config.reclaim_retired_payloads) {
    if (!config.keyframe_lifecycle_apply_tracking ||
        !config.keyframe_lifecycle_apply_local_ba ||
        local.neighborhood == LocalBaNeighborhood::kLegacy ||
        config.photometric_bundle || config.inertial_adjustment || !live ||
        config.save_map || config.multiview_triangulation ||
        config.model_multiview || *config.cross_keyframe_landmarks ||
        config.cross_keyframe_association)
      throw std::invalid_argument(
          "Keyframe payload reclamation requires tracking and local BA "
          "retirement, a sparse neighborhood, and no full-map consumers");
    config.keyframe_lifecycle_evaluation = true;
  }
  if (!config.long_term_map_input.empty() && !config.map_input.empty())
    throw std::invalid_argument(
        "--long-term-map-input is mutually exclusive with --map-input");
  if (config.support_diagnostics && !config.map_input.empty())
    throw std::invalid_argument(
        "Support diagnostics are unavailable with --refine-map");
  if (config.stereo_temporal_cycle && !config.map_input.empty())
    throw std::invalid_argument(
        "Stereo cycle is unavailable with --refine-map");
  if (config.record_online_odometry && !config.map_input.empty())
    throw std::invalid_argument(
        "Online odometry is unavailable with --refine-map");
  if (live) {
    if (!LoopVocabulary::Available())
      throw std::runtime_error(
          "Live stereo mapping requires FBoW 0.0.1 for asynchronous loop "
          "closure");
    if (config.loop_vocabulary.empty()) {
      const char* configured = std::getenv("VSLAM_LOOP_VOCABULARY");
      config.loop_vocabulary =
          configured && *configured ? configured : kDefaultMapVocabularyPath;
    }
    LoopVocabulary vocabulary(config.loop_vocabulary);
  }
  return config;
}
}  // namespace keyframe
