#include "tiger_vslam/stereo_pipeline_config.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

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
StereoConfig ValidateStereoPipelineConfig(const StereoConfig& requested) {
  StereoConfig config = requested;
  config.ba_iterations = EffectiveLocalBaIterations(config);
  if (config.temporal_orb_max_hamming < 0 ||
      config.temporal_orb_max_hamming > kTemporalOrbDescriptorBits)
    throw std::invalid_argument("--lk-orb-threshold must be between 0 and 256");
  if (!std::isfinite(config.track_ray_threshold_deg) ||
      config.track_ray_threshold_deg <= 0 ||
      config.track_ray_threshold_deg > 10 ||
      !std::isfinite(config.track_ray_window_s) ||
      config.track_ray_window_s <= 0 || config.track_ray_window_s > 2)
    throw std::invalid_argument("Invalid track ray outlier filter options");
  const bool live = IsLiveStereoMapping(config);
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
  if (live && config.bundle_adjustment && !config.dense_local_adjustment)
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
       config.dense_local_adjustment || config.inertial_adjustment ||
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
