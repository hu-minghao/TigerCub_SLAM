#include "tiger_vslam/stereo_pipeline_config.h"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/map_export.h"

namespace keyframe {
const char* GnssModeName(GnssMode mode) {
  switch (mode) {
    case GnssMode::kOff: return "off";
    case GnssMode::kFix: return "fix";
    case GnssMode::kRaw: return "raw";
  }
  throw std::invalid_argument("Invalid GNSS mode");
}
GnssMode ParseGnssMode(const std::string& name) {
  for (auto mode : {GnssMode::kOff, GnssMode::kFix, GnssMode::kRaw})
    if (name == GnssModeName(mode)) return mode;
  throw std::invalid_argument("Expected gnss_mode off, fix or raw");
}

const char* LoopModelName(LoopModel model) {
  switch (model) {
    case LoopModel::kAuto: return "auto";
    case LoopModel::kOff: return "off";
    case LoopModel::kSim3: return "sim3";
    case LoopModel::kSE3: return "se3";
    case LoopModel::kGravity4DoF: return "4dof";
  }
  throw std::invalid_argument("Invalid loop model");
}

LoopModel ParseLoopModel(const std::string& name) {
  for (auto model : {LoopModel::kAuto, LoopModel::kOff, LoopModel::kSim3,
                     LoopModel::kSE3, LoopModel::kGravity4DoF})
    if (name == LoopModelName(model)) return model;
  throw std::invalid_argument("Expected loop model auto, off, sim3, se3 or 4dof");
}

LoopModel ResolveLoopModel(const StereoConfig& config) {
  const auto requested = config.loop_model.value_or(LoopModel::kAuto);
  if (requested == LoopModel::kOff) return requested;
  if (!IsLiveStereoMapping(config)) {
    if (requested == LoopModel::kAuto) return LoopModel::kOff;
    throw std::invalid_argument("Online loops require live mapping");
  }
  const auto standard = config.online_vislam ? LoopModel::kGravity4DoF
                      : config.monocular ? LoopModel::kSim3 : LoopModel::kSE3;
  if (requested == LoopModel::kAuto || requested == standard) return standard;
  if (config.online_vislam && requested == LoopModel::kSE3) return requested;
  throw std::invalid_argument(config.online_vislam
      ? "VISLAM loops require metric 4dof or se3"
      : config.monocular ? "Monocular VSLAM loops require sim3"
                         : "Stereo VSLAM loops require se3");
}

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
    bool has_recent = false, has_rate = false, has_fast_init = false;
    std::unordered_set<std::string> mapping_keys, calibration_keys;
    for (const auto& item : yaml) {
      const auto key = item.first.as<std::string>();
      if (key == "gnss_mode" || key == "loop_model" ||
          key == "cross_keyframe_landmarks" || key == "stereo_depth_filter" ||
          key == "rolling_shutter" || key == "track_ray_check" ||
          key == "track_outliers" || key == "image_rate_hz" ||
          key == "mono_map_matching" || key == "spatial_keyframes" ||
          key == "weak_depth_rescue") {
        if (!mapping_keys.insert(key).second)
          throw std::invalid_argument("Duplicate mapping key " + key);
        continue;
      }
      if (key == "gyro_noise_scale" || key == "accel_noise_scale" ||
          key == "gyro_walk_scale" || key == "accel_walk_scale" ||
          key == "online_calibration" || key == "estimate_time_offset" ||
          key == "gravity_aligned_odometry" || key == "gnss_joint_viba" ||
          key == "deterministic_vi_replay" || key == "vehicle_motion" ||
          key == "vehicle_velocity" || key == "vehicle_ground" ||
          key == "stereo_pitch_calibration" || key == "multiview_odometry" ||
          key == "async_history" || key == "mono_scale_window_s" ||
          key == "mono_stationary_start" || key == "gravity_magnitude" ||
          key == "multiview_history_noise" || key == "multiview_weak_history_noise" ||
          key == "multiview_refinement_noise" ||
          key == "multiview_gyro_rotation_sigma_rad" ||
          key == "multiview_gyro_response_sigma" ||
          key == "multiview_right_yaw_sigma_rad" ||
          key == "multiview_camera_rotation_sigma_rad" ||
          key == "estimate_extrinsic_rotation" ||
          key == "estimate_extrinsic_translation" || key == "time_offset" ||
          key == "time_offset_prior_sigma" || key == "calibration_update_hz" ||
          key == "mono_scale_excitation_floor" ||
          key == "mono_scale_residual_factor") {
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
      else if (key == "mono_fast_init" && !has_fast_init)
        has_fast_init = true;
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
    if (mapping_keys.count("gnss_mode"))
      requested.gnss_mode = ParseGnssMode(yaml["gnss_mode"].Scalar());
    if (mapping_keys.count("loop_model")) {
      const auto model = ParseLoopModel(yaml["loop_model"].Scalar());
      if (!requested.loop_model) requested.loop_model = model;
    }
    mapping("rolling_shutter", requested.rolling_shutter);
    mapping("track_ray_check", requested.track_ray_check);
    requested.track_outliers = boolean("track_outliers", requested.track_outliers);
    if (mapping_keys.count("image_rate_hz")) {
      requested.image_rate_hz = yaml["image_rate_hz"].as<double>(-1.);
      if (!std::isfinite(requested.image_rate_hz) || requested.image_rate_hz < 0)
        throw std::invalid_argument("image_rate_hz must be finite and nonnegative");
    }
    mapping("cross_keyframe_landmarks", requested.cross_keyframe_landmarks);
    mapping("stereo_depth_filter", requested.stereo_depth_filter);
    mapping("weak_depth_rescue", requested.weak_depth_rescue);
    mapping("mono_map_matching", requested.mono_map_matching);
    mapping("spatial_keyframes", requested.spatial_keyframes);
    requested.mono_fast_init = boolean("mono_fast_init", requested.mono_fast_init);
    requested.mono_stationary_start =
        boolean("mono_stationary_start", requested.mono_stationary_start);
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
    requested.gravity_aligned_odometry =
        boolean("gravity_aligned_odometry", requested.gravity_aligned_odometry);
    requested.gnss_joint_viba =
        boolean("gnss_joint_viba", requested.gnss_joint_viba);
    requested.deterministic_vi_replay =
        boolean("deterministic_vi_replay", requested.deterministic_vi_replay);
    requested.vehicle_motion = boolean("vehicle_motion", requested.vehicle_motion);
    requested.vehicle_ground = boolean("vehicle_ground", requested.vehicle_ground);
    if (const auto mount = yaml["vehicle_velocity"]) {
      if (!mount.IsMap())
        throw std::invalid_argument("vehicle_velocity must be a mapping");
      auto& model = requested.vehicle_velocity.emplace();
      std::unordered_set<std::string> seen;
      for (const auto& entry : mount) {
        const auto key = entry.first.as<std::string>();
        if (!seen.insert(key).second)
          throw std::invalid_argument("Duplicate vehicle_velocity." + key);
        if (key == "sigma_mps") {
          model.sigma_mps = entry.second.as<double>(NAN);
        } else {
          if ((key != "forward_imu" && key != "axle_imu_m") ||
              !entry.second.IsSequence() || entry.second.size() != 3)
            throw std::invalid_argument("Invalid vehicle_velocity." + key);
          auto& x = key == "forward_imu" ? model.forward_imu : model.axle_imu_m;
          for (int i = 0; i < 3; ++i) x[i] = entry.second[i].as<double>(NAN);
        }
      }
    }
    requested.async_history = boolean("async_history", requested.async_history);
    requested.multiview_odometry =
        boolean("multiview_odometry", requested.multiview_odometry);
    requested.stereo_pitch_calibration =
        boolean("stereo_pitch_calibration", requested.stereo_pitch_calibration);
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
    requested.mono_scale_window_s =
        number("mono_scale_window_s", requested.mono_scale_window_s);
    requested.gravity_magnitude = number("gravity_magnitude", requested.gravity_magnitude);
    requested.gyro_noise_scale =
        number("gyro_noise_scale", requested.gyro_noise_scale);
    requested.imu_noise_scale =
        number("accel_noise_scale", requested.imu_noise_scale);
    requested.gyro_walk_scale =
        number("gyro_walk_scale", requested.gyro_walk_scale);
    requested.accel_walk_scale =
        number("accel_walk_scale", requested.accel_walk_scale);
    const auto load_noise = [&](const char* name, ImuNoiseScale& value) {
      const auto node = yaml[name];
      if (!node) return;
      if (!node.IsMap() || !node.size())
        throw std::invalid_argument(std::string("Expected noise map for ") + name);
      std::unordered_set<std::string> seen;
      for (const auto& entry : node) {
        const auto key = entry.first.as<std::string>();
        const double v = entry.second.as<double>();
        if (!seen.insert(key).second || !std::isfinite(v) || v <= 0.)
          throw std::invalid_argument(std::string("Invalid ") + name + "." + key);
        if (key == "gyro") value.gyro = v;
        else if (key == "accel") value.accel = v;
        else if (key == "gyro_walk") value.gyro_walk = v;
        else if (key == "accel_walk") value.accel_walk = v;
        else throw std::invalid_argument(std::string("Unknown ") + name + "." + key);
      }
    };
    load_noise("multiview_history_noise", requested.multiview_history_noise);
    if (calibration_keys.count("multiview_weak_history_noise")) {
      auto weak = requested.multiview_history_noise;
      load_noise("multiview_weak_history_noise", weak);
      requested.multiview_weak_history_noise = weak;
    }
    load_noise("multiview_refinement_noise", requested.multiview_refinement_noise);
    requested.multiview_gyro_rotation_sigma_rad =
        number("multiview_gyro_rotation_sigma_rad", requested.multiview_gyro_rotation_sigma_rad);
    requested.multiview_gyro_response_sigma =
        number("multiview_gyro_response_sigma", requested.multiview_gyro_response_sigma);
    requested.multiview_camera_rotation_sigma_rad =
        number("multiview_camera_rotation_sigma_rad", requested.multiview_camera_rotation_sigma_rad);
    requested.multiview_right_yaw_sigma_rad =
        number("multiview_right_yaw_sigma_rad", requested.multiview_right_yaw_sigma_rad);
    requested.camera_imu_offset_s =
        number("time_offset", requested.camera_imu_offset_s);
    requested.time_offset_prior_sigma =
        number("time_offset_prior_sigma", requested.time_offset_prior_sigma);
    requested.calibration_update_hz =
        number("calibration_update_hz", requested.calibration_update_hz);
    requested.mono_scale_excitation_floor =
        number("mono_scale_excitation_floor",
               requested.mono_scale_excitation_floor);
    requested.mono_scale_residual_factor =
        number("mono_scale_residual_factor",
               requested.mono_scale_residual_factor);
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
  if (config.vi_map.empty() && (config.vi_map_readonly || config.vi_map_full_search ||
                              config.vi_map_fast_match || config.vi_map_l3 ||
                              !config.vi_map_xfeat.empty() || !config.vi_map_lighterglue.empty() ||
                              !config.vi_map_retrieval.empty() || config.vi_map_hz))
    throw std::invalid_argument("VI map option requires --vi-map");
  if (config.vi_map_fast_match && config.vi_map_lighterglue.empty())
    throw std::invalid_argument("--vi-map-fast-match requires --vi-map-lighterglue");
  if (!config.vi_map_lighterglue.empty() && config.vi_map_xfeat.empty())
    throw std::invalid_argument("--vi-map-lighterglue requires --vi-map-xfeat");
  if (!(config.ViMapQueryHz() >= 1. && config.ViMapQueryHz() <= 10.))
    throw std::invalid_argument("VI map query rate must be between 1 and 10 Hz");
  if (!config.vi_map.empty() &&
      (!config.online_vislam || !IsLiveStereoMapping(config) ||
       !config.long_term_fallback_input.empty() || config.save_map ||
       config.save_long_term_map))
    throw std::invalid_argument("--vi-map requires live VISLAM without a legacy archive");
  if (config.gnss_mode != GnssMode::kOff &&
      (!config.online_vislam || !IsLiveStereoMapping(config)))
    throw std::invalid_argument("GNSS requires online metric VI odometry");
  if (config.gnss_mode == GnssMode::kOff && !config.gnss_dir.empty())
    throw std::invalid_argument("--gnss-dir requires --gnss fix or --gnss raw");
  if (config.gnss_mode == GnssMode::kOff && config.estimate_gnss_extrinsic)
    throw std::invalid_argument("GNSS extrinsic options require --gvins or --gnss fix|raw");
  if (config.gnss_mode == GnssMode::kOff && config.gnss_joint_viba)
    throw std::invalid_argument("--gnss-joint requires --gvins or --gnss fix|raw");
  config.rolling_shutter = config.rolling_shutter.value_or(false);
  config.track_ray_check = config.track_ray_check.value_or(
      *config.rolling_shutter || config.track_outliers);
  if (config.track_outliers && (!*config.track_ray_check || !config.track_ray_use_imu))
    throw std::invalid_argument("track_outliers requires gyro-based track_ray_check");
  if (!std::isfinite(config.image_rate_hz) || config.image_rate_hz < 0)
    throw std::invalid_argument("image_rate_hz must be finite and nonnegative");
  const double delay = config.rolling_shutter_row_delay_s.value_or(1e-6);
  const double offset = config.rolling_shutter_time_offset_s.value_or(0.);
  if (!(delay > 0 && delay <= .01) || !(std::abs(offset) <= 1.))
    throw std::invalid_argument("Invalid rolling shutter row delay or time offset");
  if (!(config.track_ray_threshold_deg > 0 && config.track_ray_threshold_deg <= 180) ||
      !(config.track_ray_window_s > 0 && config.track_ray_window_s <= 10))
    throw std::invalid_argument("Invalid track ray threshold or time window");
  config.loop_model = ResolveLoopModel(config);
  if (config.compare_loop_models) {
    if (!config.online_vislam || config.loop_model == LoopModel::kOff)
      throw std::invalid_argument("--compare-loop-models requires enabled VI loops");
    config.record_online_odometry = true;
  }
  if (!config.auxiliary_cameras.empty()) {
    std::unordered_set<int> ids;
    for (int id : config.auxiliary_cameras)
      if (id < 2 || !ids.insert(id).second)
        throw std::invalid_argument("Expected unique --aux-camera IDs starting at 2");
    if (config.monocular || !config.multiview_odometry ||
        config.image_mode != StereoImageMode::kRawModel || config.online_calibration ||
        !config.map_input.empty() || !config.long_term_map_input.empty())
      throw std::invalid_argument(
          "Auxiliary tracks require raw stereo multiview VI with fixed calibration and fresh input");
  } else if (config.auxiliary_mode != AuxiliaryMode::kCombined) {
    throw std::invalid_argument("--aux-mode requires --aux-camera");
  }
  if (config.async_history && !config.multiview_odometry)
    throw std::invalid_argument("async_history requires multiview_odometry");
  if (config.vehicle_motion && !config.online_vislam)
    throw std::invalid_argument("vehicle_motion requires online VISLAM");
  if (config.vehicle_ground &&
      (!config.vehicle_motion || !config.monocular || !config.multiview_odometry))
    throw std::invalid_argument("vehicle_ground requires monocular vehicle VI with history");
  if (config.vehicle_velocity) {
    auto& v = *config.vehicle_velocity;
    if (!config.vehicle_motion ||
        !v.forward_imu.allFinite() || !v.axle_imu_m.allFinite() ||
        !std::isfinite(v.forward_imu.norm()) || v.forward_imu.norm() < 1.e-6 ||
        !(v.sigma_mps > 0.) || !std::isfinite(v.sigma_mps))
      throw std::invalid_argument(
          "vehicle_velocity requires vehicle_motion, a nonzero "
          "forward_imu vector, a finite axle_imu_m and positive sigma_mps");
    v.forward_imu.normalize();
  }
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
  if (!std::isfinite(config.mono_scale_excitation_floor) ||
      config.mono_scale_excitation_floor < 0. ||
      config.mono_scale_excitation_floor > .2 ||
      !std::isfinite(config.mono_scale_residual_factor) ||
      config.mono_scale_residual_factor < 0. ||
      config.mono_scale_residual_factor > 10.)
    throw std::invalid_argument("Invalid monocular scale acceptance thresholds");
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
  if (config.vi_relative_covariance && !config.online_vislam)
    throw std::invalid_argument("--vi-relative-covariance requires online VISLAM");
  if (config.multiview_weak_history_noise &&
      (!config.monocular || !config.multiview_odometry))
    throw std::invalid_argument(
        "multiview_weak_history_noise requires monocular multiview_odometry");
  for (const auto& n : {config.multiview_history_noise,
                         config.multiview_weak_history_noise.value_or(ImuNoiseScale{}),
                         config.multiview_refinement_noise})
    for (double scale : {n.gyro, n.accel, n.gyro_walk, n.accel_walk})
      if (!std::isfinite(scale) || scale <= 0.)
        throw std::invalid_argument("Invalid multiview IMU noise scale");
  const double rotation_sigma = config.multiview_gyro_rotation_sigma_rad;
  if (!std::isfinite(rotation_sigma) || rotation_sigma < 0. || rotation_sigma > .01 ||
      (rotation_sigma > 0. && (!config.multiview_odometry || config.online_calibration)))
    throw std::invalid_argument(
        "multiview_gyro_rotation_sigma_rad requires multiview_odometry, fixed "
        "camera-IMU calibration and a prior in [0,0.01]");
  const double response = config.multiview_gyro_response_sigma;
  if (!std::isfinite(response) || response < 0. || response > .01)
    throw std::invalid_argument("Invalid multiview_gyro_response_sigma");
  const double camera_sigma = config.multiview_camera_rotation_sigma_rad;
  if (!std::isfinite(camera_sigma) || camera_sigma < 0. || camera_sigma > .01 ||
      (camera_sigma > 0. && (config.monocular || !config.multiview_odometry ||
                             config.image_mode != StereoImageMode::kRawModel ||
                             config.online_calibration)))
    throw std::invalid_argument(
        "multiview_camera_rotation_sigma_rad requires raw stereo multiview VI, "
        "fixed camera-IMU calibration and a prior in [0,0.01] rad");
  const double yaw = config.multiview_right_yaw_sigma_rad;
  if (!std::isfinite(yaw) || yaw < 0. || yaw > .001 ||
      (yaw > 0. && (!config.online_vislam || config.monocular ||
                    config.image_mode != StereoImageMode::kRectified)))
    throw std::invalid_argument(
        "multiview_right_yaw_sigma_rad requires rectified stereo VISLAM and a prior in [0,0.001]");
  if (!config.multiview_odometry && !config.multiview_history_noise.IsIdentity())
    throw std::invalid_argument(
        "multiview_history_noise requires multiview_odometry");
  // An accuracy profile may also run online-only without a final solve.
  if ((response > 0. || !config.multiview_refinement_noise.IsIdentity()) &&
      !config.online_vislam)
    throw std::invalid_argument("Multiview calibration requires online VISLAM");
  if (config.multiview_odometry && !config.online_vislam)
    throw std::invalid_argument("multiview_odometry requires online VISLAM");
  if (config.stereo_pitch_calibration &&
      (!config.online_vislam || config.monocular ||
       config.image_mode != StereoImageMode::kRectified))
    throw std::invalid_argument(
        "stereo_pitch_calibration requires rectified stereo VISLAM");
  if ((config.inertial_solver == "staged" || config.inertial_solver == "multiview") &&
      (!config.online_vislam || !config.inertial_adjustment))
    throw std::invalid_argument(config.inertial_solver + " requires online VISLAM and --imu");
  if (config.online_vislam && config.ba_window < 2)
    throw std::invalid_argument("--vislam requires at least two keyframes");
  if (config.online_vislam && config.ba_window == 10)
    config.ba_window = config.monocular ? 8 : 40;
  if (config.online_vislam && !live)
    throw std::invalid_argument("--vislam requires live stereo mapping");
  if (config.online_vislam && config.inertial_adjustment &&
      (config.inertial_stride != 1 || config.constant_inertial_bias ||
       config.gravity_sigma != 0 || config.inertial_rounds < 1))
    throw std::invalid_argument(
        "VISLAM final BA requires per-frame biases, stride 1 and fixed gravity");
  if (config.mono_scale_window_s != 0. &&
      (!config.monocular || !config.online_vislam ||
       !std::isfinite(config.mono_scale_window_s) ||
       config.mono_scale_window_s < 2. || config.mono_scale_window_s > 12.))
    throw std::invalid_argument(
        "mono_scale_window_s requires monocular VI and a duration of 2 to 12 seconds");
  if (config.mono_fast_init && (!config.monocular || !config.online_vislam))
    throw std::invalid_argument("mono_fast_init requires monocular VI");
  if (config.mono_map_matching.value_or(false) && (!config.monocular || !config.online_vislam))
    throw std::invalid_argument("mono_map_matching requires monocular VI");
  if (config.spatial_keyframes.value_or(false) && !config.online_vislam)
    throw std::invalid_argument("spatial_keyframes requires online VISLAM");
  if (config.mono_stationary_start && (!config.monocular || !config.online_vislam))
    throw std::invalid_argument("mono_stationary_start requires monocular VI");
  if (!(config.gravity_magnitude >= 9.7 && config.gravity_magnitude <= 9.9))
    throw std::invalid_argument("Invalid gravity_magnitude in m/s^2");
  if (config.monocular) {
    if (config.online_vislam && config.historical_ba)
      throw std::invalid_argument("Monocular VI requires a single VI window");
    if (!live ||
        !config.long_term_fallback_input.empty() ||
        (config.inertial_adjustment && !config.online_vislam) ||
        config.inertial_initialization ||
        config.inertial_stationary || config.constant_inertial_bias ||
        config.save_map || config.save_long_term_map ||
        (config.record_online_odometry && !config.online_vislam) ||
        config.support_diagnostics || config.reclaim_retired_payloads ||
        config.stereo_temporal_cycle || config.photometric_stereo ||
        config.photometric_bundle || config.multiview_triangulation ||
        config.model_multiview || config.cross_keyframe_association ||
        config.cross_keyframe_landmarks.value_or(false))
      throw std::invalid_argument(
          "Monocular mapping requires live input and options without stereo "
          "measurements, standalone inertial processing or legacy map persistence");
    config.anchor_tracking = false;
    config.local_map_tracking = false;
  }
  config.cross_keyframe_landmarks = config.cross_keyframe_landmarks.value_or(
      live && !config.monocular && !config.reclaim_retired_payloads);
  config.stereo_depth_filter = config.stereo_depth_filter.value_or(
      (!config.monocular && config.online_vislam.has_value()) || *config.cross_keyframe_landmarks);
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
  if (priority && config.online_vislam && config.monocular) {
    // Bound both temporal births and map recovery, including host rows.
    auto& tracking = config.tracking_budget;
    tracking.max_observations = std::min(tracking.max_observations,
                                         config.features.value_or(180));
    tracking.max_local_additions = std::min(tracking.max_local_additions, 40);
    auto& local = config.local_ba_budget;
    local.max_observations = std::min(local.max_observations, 2000);
    local.max_points = std::min(local.max_points, 300);
  }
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
  if (live && config.loop_model != LoopModel::kOff) {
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
