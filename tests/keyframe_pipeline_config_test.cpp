#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tiger_vslam/map_export.h"
#include "tiger_vslam/runtime_controller.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/stereo_run_summary.h"
using namespace keyframe;
namespace {
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template <class Error = std::invalid_argument, class F>
void Reject(F action, const std::string& reason) {
  try {
    action();
  } catch (const Error& e) {
    Check(std::string(e.what()).find(reason) != std::string::npos,
          "unexpected rejection reason");
    return;
  }
  throw std::runtime_error("unsupported combination was accepted");
}
template <class Error = std::invalid_argument>
void Cli(std::vector<std::string> args, const std::string& reason) {
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  Reject<Error>([&] { RunEuroc(argv.size(), argv.data()); }, reason);
}
void RejectPipelineEntryPoints(const std::filesystem::path& output,
                               const StereoConfig& config, const char* reason) {
  Reject([&] { ProcessEuroc("missing", output, config); }, reason);
#ifdef VSLAM_WITH_QT_GUI
  Reject([&] { RuntimeController controller("missing", output, config); },
         reason);
#endif
}
}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "output root required");
    const auto deadline_start = std::chrono::steady_clock::now();
    Check(!MakeFrontendDeadline(deadline_start, 0) &&
              *MakeFrontendDeadline(deadline_start, 1) ==
                  deadline_start + std::chrono::milliseconds(1) &&
              *MakeFrontendDeadline(deadline_start,
                                    std::numeric_limits<double>::max()) ==
                  std::chrono::steady_clock::time_point::max(),
          "disabled/normal/saturated deadline calculation");
    const std::filesystem::path output = argv[1];
    const auto profile = output.string() + ".rate.yaml";
    std::ofstream(profile) << "use_imu: true\nimage_rate_hz: 20\ntrack_outliers: true\n";
    const auto limited = ValidateStereoPipelineConfig(LoadBackendConfig(profile, {}));
    Check(limited.image_rate_hz == 20 && limited.track_outliers &&
              *limited.track_ray_check, "image rate and track screening");
    for (const auto* invalid : {"-1", ".nan", ".inf", "fast", "10\nimage_rate_hz: 20"}) {
      std::ofstream(profile) << "use_imu: true\nimage_rate_hz: " << invalid << "\n";
      Reject([&] { LoadBackendConfig(profile, {}); }, "image_rate_hz");
    }
    std::filesystem::remove(profile);
    Check(!std::filesystem::exists(output), "rejection output must not exist");
    Cli({"tiger_vslam", "--lk-orb-threshold", "257"},
        "--lk-orb-threshold must be between 0 and 256");
    Cli({"tiger_vslam", "--vi-map", "one", "--vi-map", "two"},
        "Specify --vi-map only once");
    Cli({"tiger_vslam", "--vi-map-readonly"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map-xfeat", "a.onnx"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map-full-search"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map-l3", "auto"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map-l3", "off"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map-l3", "force"}, "Expected --vi-map-l3 auto or off");
    Cli({"tiger_vslam", "--vi-map-l3", "off", "--vi-map-l3", "auto"},
        "Specify --vi-map-l3 only once");
    Cli({"tiger_vslam", "--vi-map-fast-match"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map", "a.vimap", "--vi-map-fast-match"},
        "requires --vi-map-lighterglue");
    Cli({"tiger_vslam", "--vi-map-lighterglue", "glue.onnx"}, "requires --vi-map");
    Cli({"tiger_vslam", "--vi-map", "a.vimap", "--vi-map-lighterglue", "glue.onnx"},
        "requires --vi-map-xfeat");
    Cli({"tiger_vslam", "--vi-map", "a.vimap", "--vi-map-lighterglue", "glue.onnx",
         "--vi-map-lighterglue", "other.onnx"}, "Specify --vi-map-lighterglue only once");
    Cli({"tiger_vslam", "--vi-map", "site.bin"}, "requires live VISLAM");
    Cli({"tiger_vslam", "--vislam", "--vi-map", "site.bin", "--save-map"},
        "requires live VISLAM");
    StereoConfig vi;
    vi.vi_relative_covariance = true;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "requires online VISLAM");
    vi.vi_relative_covariance = false;
    vi.estimate_imu_extrinsics = true;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "require --vislam");
    vi.online_vislam = PreintegrationMethod::kTangent;
    auto history = vi;
    history.multiview_odometry = true;
    Check(ValidateStereoPipelineConfig(history).multiview_odometry,
          "Rectified VI should allow multiview odometry");
    history.multiview_history_noise.accel = 0.;
    Reject([&] { ValidateStereoPipelineConfig(history); }, "noise scale");
    history.multiview_history_noise.accel = 3.;
    history.multiview_refinement_noise.accel_walk = -1.;
    Reject([&] { ValidateStereoPipelineConfig(history); }, "noise scale");
    history.multiview_refinement_noise.accel_walk = .45;
    history.multiview_gyro_response_sigma = .001;
    Check(ValidateStereoPipelineConfig(history).multiview_gyro_response_sigma == .001,
          "Online-only run should allow an offline calibration preset");
    history.multiview_right_yaw_sigma_rad = .002;
    Reject([&] { ValidateStereoPipelineConfig(history); }, "right_yaw_sigma_rad");
    history.multiview_right_yaw_sigma_rad = .000075;
    Check(ValidateStereoPipelineConfig(history).multiview_right_yaw_sigma_rad > 0.,
          "Rectified stereo should accept a small right yaw prior");
    history.monocular = true;
    Reject([&] { ValidateStereoPipelineConfig(history); }, "right_yaw_sigma_rad");
    history.monocular = false;
    history.multiview_right_yaw_sigma_rad = 0.;
    history.multiview_odometry = false;
    Reject([&] { ValidateStereoPipelineConfig(history); }, "requires multiview_odometry");
    history.multiview_odometry = true;
    history.image_mode = StereoImageMode::kRawModel;
    Check(ValidateStereoPipelineConfig(history).multiview_odometry,
          "Raw pixel history should retain the working camera model");
    auto rotating = history;
    std::ofstream(profile) << "use_imu: true\nmultiview_odometry: true\n"
                              "multiview_camera_rotation_sigma_rad: 0.004\n";
    rotating = LoadBackendConfig(profile, rotating);
    std::filesystem::remove(profile);
    Check(ValidateStereoPipelineConfig(rotating).multiview_camera_rotation_sigma_rad == .004,
          "Raw stereo accepts a camera rotation prior");
    rotating.auxiliary_cameras = {2, 3};
    Check(ValidateStereoPipelineConfig(rotating).auxiliary_cameras.size() == 2,
          "Auxiliary cameras must share the raw rig calibration mode");
    rotating.auxiliary_cameras.clear();
    for (const auto sigma : {-.01, .02, std::numeric_limits<double>::infinity()}) {
      rotating.multiview_camera_rotation_sigma_rad = sigma;
      Reject([&] { ValidateStereoPipelineConfig(rotating); }, "camera_rotation_sigma_rad");
    }
    rotating.multiview_camera_rotation_sigma_rad = .004;
    rotating.monocular = true;
    Reject([&] { ValidateStereoPipelineConfig(rotating); }, "camera_rotation_sigma_rad");
    rotating.monocular = false;
    rotating.image_mode = StereoImageMode::kRectified;
    Reject([&] { ValidateStereoPipelineConfig(rotating); }, "camera_rotation_sigma_rad");
    Cli({"tiger_vslam", "--rig-rotation-sigma-deg", "0.3deg"}, "rotation-sigma-deg");
    history.multiview_weak_history_noise = ImuNoiseScale{};
    Reject([&] { ValidateStereoPipelineConfig(history); }, "monocular");
    history.monocular = true;
    history.multiview_weak_history_noise->gyro_walk = 0.;
    Reject([&] { ValidateStereoPipelineConfig(history); }, "noise scale");
    auto pitch = vi;
    pitch.stereo_pitch_calibration = true;
    Check(ValidateStereoPipelineConfig(pitch).stereo_pitch_calibration,
          "Pinhole stereo VI should allow pitch calibration");
    pitch.monocular = true;
    Reject([&] { ValidateStereoPipelineConfig(pitch); }, "rectified stereo");
    pitch.monocular = false;
    pitch.image_mode = StereoImageMode::kRawModel;
    Reject([&] { ValidateStereoPipelineConfig(pitch); }, "rectified stereo");
    auto mapping = vi;
    mapping.cross_keyframe_landmarks = false;
    const auto filtered = ValidateStereoPipelineConfig(mapping);
    Check(filtered.stereo_depth_filter == true &&
              filtered.weak_depth_rescue == true &&
              filtered.cross_keyframe_landmarks == false,
          "VI rescue must work independently of temporal triangulation");
    mapping.cross_keyframe_landmarks = true;
    mapping.stereo_depth_filter = false;
    const auto unfiltered = ValidateStereoPipelineConfig(mapping);
    Check(unfiltered.weak_depth_rescue == false &&
              unfiltered.cross_keyframe_landmarks == true,
          "disabling the depth gate disabled temporal triangulation");
    mapping.weak_depth_rescue = true;
    Reject([&] { ValidateStereoPipelineConfig(mapping); }, "stereo_depth_filter");
    vi.ba_window = 1;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "two keyframes");
    vi.ba_window = 3;
    vi.defer_local_ba = true;
    Check(!ValidateStereoPipelineConfig(vi).defer_local_ba,
          "VISLAM must not submit a second visual local solve");
    auto compact = vi;
    compact.recent_full_states = 6;
    Check(ValidateStereoPipelineConfig(compact).recent_full_states == 6,
          "VI full-state target lost");
    compact.recent_full_states = 1;
    Reject([&] { ValidateStereoPipelineConfig(compact); }, "recent_full_states");
    auto wide = vi;
    wide.ba_window = 10;
    Check(ValidateStereoPipelineConfig(wide).ba_window == 40,
          "VISLAM must promote the legacy ten-keyframe default");
    vi.imu_noise_scale = 0;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "IMU noise scale");
    vi.imu_noise_scale = 10;
    vi.vislam_solve_budget_ms = -1;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "solve budget");
    vi.vislam_solve_budget_ms = 0;
    vi.monocular = true;
    const auto mono_vi = ValidateStereoPipelineConfig(vi);
    Check(mono_vi.online_vislam && mono_vi.monocular &&
              !mono_vi.mono_fast_init &&
              !*mono_vi.stereo_depth_filter && !*mono_vi.cross_keyframe_landmarks,
          "Monocular VI must not synthesize stereo measurements");
    auto batch = vi;
    batch.inertial_solver = "staged";
    Reject([&] { ValidateStereoPipelineConfig(batch); }, "staged requires");
    batch.inertial_adjustment = true;
    Check(ValidateStereoPipelineConfig(batch).inertial_adjustment,
          "Calibrated monocular VI should share final inertial BA");
    batch.inertial_solver = "multiview";
    Check(ValidateStereoPipelineConfig(batch).inertial_solver == "multiview",
          "Calibrated pinhole VI should support multiview inertial BA");
    auto invalid_batch = batch;
    invalid_batch.inertial_adjustment = false;
    Reject([&] { ValidateStereoPipelineConfig(invalid_batch); },
           "multiview requires");
    invalid_batch = batch;
    invalid_batch.monocular = false;
    invalid_batch.image_mode = StereoImageMode::kRawModel;
    Check(ValidateStereoPipelineConfig(invalid_batch).inertial_solver == "multiview",
          "Raw stereo should support multiview BA");
    batch.online_vislam.reset();
    batch.estimate_imu_extrinsics = false;
    Reject([&] { ValidateStereoPipelineConfig(batch); }, "multiview requires");
    batch.inertial_solver = "auto";
    Reject([&] { ValidateStereoPipelineConfig(batch); }, "Monocular");
    vi.mono_fast_init = true;
    Check(ValidateStereoPipelineConfig(vi).mono_fast_init,
          "Monocular VI should allow early initialization");
    auto drive = vi;
    Check(ValidateStereoPipelineConfig(drive).gnss_mode == GnssMode::kOff,
          "A VIO run must never consume an unrequested GNSS stream");
    drive.gnss_mode = ParseGnssMode("fix");
    Check(ValidateStereoPipelineConfig(drive).gnss_mode == GnssMode::kFix &&
          ParseGnssMode("raw") == GnssMode::kRaw, "GNSS input selection");
    Reject([&] { ParseGnssMode("rtk"); }, "gnss_mode");
    StereoConfig no_imu;
    no_imu.gnss_mode = GnssMode::kFix;
    Reject([&] { ValidateStereoPipelineConfig(no_imu); }, "GNSS");
    no_imu.gnss_mode = GnssMode::kOff;
    no_imu.gnss_dir = "gnss0";
    Reject([&] { ValidateStereoPipelineConfig(no_imu); }, "gnss-dir");
    drive.gnss_mode = GnssMode::kOff;
    Check(ValidateStereoPipelineConfig(drive).mono_scale_window_s == 0.,
          "Default VIO must keep the existing scale bootstrap");
    drive.mono_scale_window_s = 6.;
    Check(ValidateStereoPipelineConfig(drive).mono_scale_window_s == 6.,
          "Moving starts should allow a longer scale observation");
    drive.mono_scale_window_s = -1.;
    Reject([&] { ValidateStereoPipelineConfig(drive); }, "mono_scale_window_s");
    drive.mono_scale_window_s = 6.;
    drive.mono_fast_init = false;
    drive.monocular = false;
    Reject([&] { ValidateStereoPipelineConfig(drive); }, "mono_scale_window_s");
    vi.image_mode = StereoImageMode::kRawModel;
    Check(ValidateStereoPipelineConfig(vi).monocular,
          "Raw monocular VI should support calibrated bearings");
    vi.image_mode = StereoImageMode::kRectified;
    vi.monocular = false;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "monocular VI");
    vi.mono_fast_init = false;
    vi.inertial_adjustment = true;
    vi.inertial_stride = 2;
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "stride 1");
    vi.inertial_stride = 1;
    vi.inertial_adjustment = false;
    vi.camera_imu_offset_s = std::numeric_limits<double>::quiet_NaN();
    Reject([&] { ValidateStereoPipelineConfig(vi); }, "IMU time offset");
    if (LoopVocabulary::Available() &&
        std::filesystem::is_regular_file(kDefaultMapVocabularyPath)) {
      StereoConfig mono;
      mono.monocular = true;
      const auto resolved_mono = ValidateStereoPipelineConfig(mono);
      Check(resolved_mono.cross_keyframe_landmarks == false &&
                !resolved_mono.anchor_tracking && resolved_mono.ba_iterations == 8,
            "monocular defaults must not enable stereo matching");
      auto mono_fallback = mono;
      mono_fallback.long_term_fallback_input = "existing_stereo_map.bin";
      Reject([&] { ValidateStereoPipelineConfig(mono_fallback); }, "Monocular");
      mono.image_mode = StereoImageMode::kRawModel;
      const auto raw_mono = ValidateStereoPipelineConfig(mono);
      Check(raw_mono.monocular && raw_mono.image_mode == StereoImageMode::kRawModel &&
                raw_mono.cross_keyframe_landmarks == false &&
                raw_mono.async_loop_keyframe_stride == 1 &&
                raw_mono.ba_iterations == 16,
            "raw monocular must use the shared live mapping and loop path");
      mono.ba_iterations = 8;
      Check(ValidateStereoPipelineConfig(mono).ba_iterations == 8,
            "explicit local BA iterations must override the raw mono default");
      for (auto mode :
           {StereoImageMode::kRectified, StereoImageMode::kRawModel}) {
        StereoConfig requested;
        requested.image_mode = mode;
        requested.loop_vocabulary = kDefaultMapVocabularyPath;
        const auto resolved = ValidateStereoPipelineConfig(requested);
        Check(
            IsLiveStereoMapping(resolved) &&
                !resolved.loop_vocabulary.empty() && resolved.defer_local_ba &&
                resolved.cross_keyframe_landmarks == true &&
                resolved.stereo_depth_filter == true &&
                resolved.weak_depth_rescue == false &&
                resolved.async_loop_keyframe_stride == 2 &&
                resolved.async_loop_max_queue_wait_ms == 300,
            "live stereo must enable loop closure and cross-keyframe creation");
        const auto validated_again = ValidateStereoPipelineConfig(resolved);
        Check(validated_again.async_loop_keyframe_stride == 2 &&
                  validated_again.async_loop_max_queue_wait_ms == 300 &&
                  validated_again.cross_keyframe_landmarks == true,
              "validating defaults twice must preserve the loop budget");
        auto disabled = requested;
        disabled.cross_keyframe_landmarks = false;
        Check(ValidateStereoPipelineConfig(disabled).cross_keyframe_landmarks ==
                  false,
              "explicit cross-keyframe opt-out was ignored");
        requested.long_term_map_input = "existing_map.bin";
        requested.loop_vocabulary = "unused_loop_vocabulary.fbow";
        const auto localization = ValidateStereoPipelineConfig(requested);
        Check(!IsLiveStereoMapping(localization) &&
                  localization.cross_keyframe_landmarks == false,
              "localization-only must not enable live mapping maintenance");
      }
    }
    StereoConfig reclaim;
    reclaim.reclaim_retired_payloads = true;
    Reject([&] { ValidateStereoPipelineConfig(reclaim); },
           "payload reclamation");
    reclaim.keyframe_lifecycle_apply_tracking = true;
    reclaim.keyframe_lifecycle_apply_local_ba = true;
    reclaim.local_ba_budget.neighborhood = LocalBaNeighborhood::kTemporal;
    const auto reclaimed = ValidateStereoPipelineConfig(reclaim);
    Check(reclaimed.reclaim_retired_payloads &&
              reclaimed.cross_keyframe_landmarks == false,
          "safe payload reclamation configuration was rejected");
    for (const std::string option : {"--global-ba", "--global-ba-passes",
                                     "--global-ba-time-ms", "--joint-ba"}) {
      for (const std::string image_mode : {"rectified", "raw"})
        Cli<std::runtime_error>({"euroc", "--image-mode", image_mode, option,
                                 "--output", output.string()},
                                "Unknown EuRoC option: " + option);
    }
    for (auto mode :
         {LocalBaNeighborhood::kTemporal, LocalBaNeighborhood::kCovisibility}) {
      for (bool raw : {false, true})
        for (bool defer : {false, true}) {
          StereoConfig valid;
          valid.local_ba_budget.neighborhood = mode;
          valid.image_mode =
              raw ? StereoImageMode::kRawModel : StereoImageMode::kRectified;
          valid.defer_local_ba = defer;
          Check(ValidateStereoPipelineConfig(valid)
                        .local_ba_budget.neighborhood == mode,
                "neighborhood and scheduling must be independent");
        }
      for (int option = 0; option < 3; ++option) {
        StereoConfig invalid;
        invalid.local_ba_budget.neighborhood = mode;
        if (option == 0) invalid.bundle_adjustment = false;
        if (option == 1) invalid.dense_local_adjustment = true;
        if (option == 2) invalid.map_input = "missing.bin";
        Reject([&] { ValidateStereoPipelineConfig(invalid); },
               "--ba-neighborhood");
        RejectPipelineEntryPoints(output, invalid, "--ba-neighborhood");
      }
    }
    StereoConfig invalid_neighborhood;
    invalid_neighborhood.local_ba_budget.neighborhood =
        static_cast<LocalBaNeighborhood>(99);
    Reject([&] { ValidateStereoPipelineConfig(invalid_neighborhood); },
           "--ba-neighborhood");
    for (const std::string mode : {"temporal", "covisibility"}) {
      for (const std::string option : {"--no-ba", "--dense-local-ba"})
        Cli({"euroc", "--ba-neighborhood", mode, option, "--output",
             output.string()},
            "--ba-neighborhood");
      Cli({"euroc", "--ba-neighborhood", mode, "--refine-map", "missing.bin",
           "--output", output.string()},
          "--ba-neighborhood");
    }
    Cli({"euroc", "--ba-neighborhood", "unknown"}, "--ba-neighborhood");
    Cli({"euroc", "--ba-neighborhood"}, "--ba-neighborhood");
    Check(ValidateStereoPipelineConfig(StereoConfig{}).defer_local_ba,
          "Default live mapping must use deferred local BA");
    Check(EffectiveFeatureTarget(
              ValidateStereoPipelineConfig(StereoConfig{})) == 250,
          "Default rectified mapping must use the 50 ms feature target");
    StereoConfig raw_priority;
    raw_priority.image_mode = StereoImageMode::kRawModel;
    Check(EffectiveFeatureTarget(ValidateStereoPipelineConfig(raw_priority)) ==
              160,
          "Default raw mapping must use the 50 ms feature target");
    raw_priority.features = 1200;
    Check(EffectiveFeatureTarget(ValidateStereoPipelineConfig(raw_priority)) ==
              1200,
          "Explicit feature targets must override the realtime default");
    StereoConfig no_priority;
    no_priority.realtime_priority = false;
    Check(ValidateStereoPipelineConfig(no_priority).defer_local_ba,
          "Live sparse BA must stay deferred even without frontend priority");
    StereoConfig legacy;
    legacy.dense_local_adjustment = true;
    Check(!ValidateStereoPipelineConfig(legacy).defer_local_ba,
          "Explicit dense local BA must remain available with automatic "
          "priority");
    legacy.realtime_priority = true;
    Reject([&] { ValidateStereoPipelineConfig(legacy); },
           "--realtime-priority");
    StereoConfig scheduled;
    scheduled.defer_local_ba = true;
    Check(ValidateStereoPipelineConfig(scheduled).defer_local_ba,
          "deferred local BA flag lost during validation");
    scheduled.image_mode = StereoImageMode::kRawModel;
    Check(ValidateStereoPipelineConfig(scheduled).defer_local_ba,
          "raw background local BA scheduling must be supported");
    for (int mode = 0; mode < 3; ++mode) {
      StereoConfig invalid;
      invalid.defer_local_ba = true;
      if (mode == 0) invalid.bundle_adjustment = false;
      if (mode == 1) invalid.dense_local_adjustment = true;
      if (mode == 2) invalid.map_input = "missing.bin";
      Reject([&] { ValidateStereoPipelineConfig(invalid); },
             "--defer-local-ba");
      RejectPipelineEntryPoints(output, invalid, "--defer-local-ba");
    }
    for (const std::string option : {"--no-ba", "--dense-local-ba"})
      Cli({"euroc", "--defer-local-ba", option, "--output", output.string()},
          "--defer-local-ba");
    Cli({"euroc", "--defer-local-ba", "--refine-map", "missing.bin", "--output",
         output.string()},
        "--defer-local-ba");
    const std::vector<bool StereoConfig::*> unsupported{
        &StereoConfig::multiview_triangulation,
        &StereoConfig::photometric_bundle,
        &StereoConfig::dense_local_adjustment,
        &StereoConfig::inertial_initialization,
        &StereoConfig::inertial_stationary,
        &StereoConfig::constant_inertial_bias,
        &StereoConfig::support_diagnostics,
        &StereoConfig::save_map};
    for (int i = 0; i < 4; ++i) {
      StereoConfig invalid;
      if (i == 0) invalid.pixel_noise.left.sigma_u = 0;
      if (i == 1) invalid.pixel_noise.right.correlation = 1;
      if (i == 2)
        invalid.pixel_noise.inlier_confidence =
            std::numeric_limits<double>::quiet_NaN();
      if (i == 3) invalid.pixel_noise.left.sigma_v = -1;
      Reject([&] { ValidateStereoPipelineConfig(invalid); }, "noise");
      RejectPipelineEntryPoints(output, invalid, "noise");
    }
    StereoConfig invalid_local_budget;
    invalid_local_budget.local_ba_budget.max_points = 29;
    Reject([&] { ValidateStereoPipelineConfig(invalid_local_budget); },
           "budget");
    StereoConfig minimum_local;
    minimum_local.local_ba_budget = {0, 30, 60};
    Check(ValidateStereoPipelineConfig(minimum_local)
                  .local_ba_budget.fixed_frames == 0,
          "zero fixed boundary budget rejected");
    for (int i = 0; i < 3; ++i) {
      StereoConfig invalid;
      if (i == 0) invalid.local_ba_budget.max_points = 29;
      if (i == 1) invalid.local_ba_budget.max_observations = 59;
      if (i == 2) invalid.local_ba_budget.fixed_frames = -1;
      Reject([&] { ValidateStereoPipelineConfig(invalid); }, "budget");
    }
    Cli({"euroc", "--local-ba-max-points", "29"}, "budget");
    Cli({"euroc", "--local-ba-max-observations", "59"}, "budget");
    Cli({"euroc", "--local-ba-fixed-frames", "-1"}, "budget");
    Cli({"euroc", "--local-ba-max-points", "30", "--local-ba-max-observations",
         "60", "--local-ba-fixed-frames", "0", "--image-mode", "raw",
         "--save-map"},
        "raw");
    Cli({"euroc", "--tracking-map-frames", "1"}, "budget");
    Cli({"euroc", "--tracking-map-points", "29"}, "budget");
    Cli({"euroc", "--tracking-max-observations", "29"}, "budget");
    Cli({"euroc", "--tracking-local-candidates", "0"}, "budget");
    Cli({"euroc", "--tracking-local-additions", "0"}, "budget");
    Cli({"euroc", "--tracking-recovery-entries", "0"}, "budget");
    Cli({"euroc", "--tracking-pose-iterations", "0"}, "budget");
    Cli({"euroc", "--tracking-refine-iterations", "0"}, "budget");
    Cli({"euroc", "--frontend-budget-ms", "-1"}, "budget");
    Cli({"euroc", "--left-pixel-noise", "0", "1", "0"}, "noise");
    Cli({"euroc", "--right-pixel-noise", "1", "1", "1"}, "noise");
    Cli({"euroc", "--inlier-confidence", "1"}, "noise");
    Cli({"euroc", "--left-pixel-noise", "2", "3", ".2", "--right-pixel-noise",
         "4", "5", "-.3", "--inlier-confidence", ".9", "--image-mode", "raw",
         "--save-map"},
        "raw");
    std::ostringstream help;
    auto* saved = std::cout.rdbuf(help.rdbuf());
    char app[] = "euroc", flag[] = "--help";
    char* help_argv[] = {app, flag};
    const int help_result = RunEuroc(2, help_argv);
    std::cout.rdbuf(saved);
    Check(
        help_result == 0 &&
            help.str().find("--left-pixel-noise SU SV RHO") !=
                std::string::npos &&
            help.str().find("--right-pixel-noise SU SV RHO") !=
                std::string::npos &&
            help.str().find("--inlier-confidence P") != std::string::npos &&
            help.str().find("--defer-local-ba") != std::string::npos &&
            help.str().find("--global-ba") == std::string::npos &&
            help.str().find("--ba-neighborhood legacy|temporal|covisibility") !=
                std::string::npos,
        "noise CLI help");
    StereoConfig raw;
    raw.image_mode = StereoImageMode::kRawModel;
    raw.stereo_temporal_cycle = raw.photometric_stereo = true;
    raw.profile_frontend = raw.record_online_odometry = true;
    raw.local_map_tracking = true;
    for (int i = 0; i < 9; ++i) {
      auto invalid = raw;
      auto& b = invalid.tracking_budget;
      if (i == 0) b.max_frames = 1;
      if (i == 1) b.max_points = 29;
      if (i == 2) b.max_observations = 29;
      if (i == 3) b.max_local_candidates = 0;
      if (i == 4) b.max_local_additions = 0;
      if (i == 5) b.max_recovery_entries = 0;
      if (i == 6) b.pose_iterations = 0;
      if (i == 7) b.pose_refine_iterations = 0;
      if (i == 8) b.soft_time_ms = std::numeric_limits<double>::infinity();
      Reject([&] { ValidateStereoPipelineConfig(invalid); }, "budget");
    }
    auto model_multiview = raw;
    model_multiview.model_multiview = true;
    Check(ValidateStereoPipelineConfig(model_multiview).model_multiview,
          "raw model-aware multiview must be accepted");
    StereoConfig conflicting_multiview;
    conflicting_multiview.model_multiview = true;
    conflicting_multiview.multiview_triangulation = true;
    Reject([&] { ValidateStereoPipelineConfig(conflicting_multiview); },
           "--model-multiview");
    Cli({"euroc", "--model-multiview", "--multiview", "--output",
         output.string()},
        "--model-multiview");
    Cli({"euroc", "--model-multiview", "--refine-map", "missing.bin",
         "--output", output.string()},
        "requires live mapping");
    Check(ValidateStereoPipelineConfig(raw).bundle_adjustment,
          "ordinary raw BA must remain enabled");
    for (auto member : unsupported) {
      auto config = raw;
      config.*member = true;
      Reject([&] { ValidateStereoPipelineConfig(config); }, "raw");
      RejectPipelineEntryPoints(output, config, "raw");
    }
    auto archive = raw;
    archive.map_input = "legacy.bin";
    Reject([&] { ProcessEuroc("missing", output, archive); }, "raw");
    Cli({"euroc", "--image-mode", "bad"}, "--image-mode");
    for (const auto& args : std::vector<std::vector<std::string>>{
             {"euroc", "--image-mode", "raw"},
             {"euroc", "--image-mode", "raw", "--gui"},
             {"euroc", "--image-mode", "raw", "--defer-local-ba"}}) {
      auto values = args;
      std::vector<char*> cli;
      for (auto& value : values) cli.push_back(value.data());
      bool invalid_configuration = false;
      try {
        RunEuroc(cli.size(), cli.data());
      } catch (const std::runtime_error& e) {
        invalid_configuration =
            std::string(e.what()) == "Invalid EuRoC configuration";
      }
      Check(invalid_configuration,
            "raw CLI must reach ordinary missing-dataset validation");
    }
    Cli({"euroc", "--image-mode", "raw", "--no-gui", "--save-map"}, "raw");
    StereoConfig rectified;
    rectified.photometric_bundle = true;
    rectified.local_map_tracking = rectified.multiview_triangulation = true;
    rectified.save_map = true;
    Check(ValidateStereoPipelineConfig(rectified).save_map,
          "rectified options changed");
    Check(!std::filesystem::exists(output), "rejection created output");
    const auto manifest_dir =
        std::filesystem::path(output.string() + "-noise-manifest");
    std::filesystem::create_directories(manifest_dir);
    StereoRunSummaryContext context;
    context.config.pixel_noise.left = {1.2345678901234567, 2.5, .25};
    context.config.pixel_noise.right = {3.5, 4.5, -.125};
    context.config.pixel_noise.inlier_confidence = .9;
    struct Comma : std::numpunct<char> {
      char do_decimal_point() const override { return ','; }
    };
    const auto previous_locale = std::locale();
    std::locale::global(std::locale(previous_locale, new Comma));
    WriteStereoRunSummary(manifest_dir, context);
    std::locale::global(previous_locale);
    cv::FileStorage json((manifest_dir / "run.json").string(),
                         cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    Check(json.isOpened(), "manifest invalid JSON under nonclassic locale");
    ObservationNoise expected(context.config.pixel_noise, "rectified_pixel");
    Check(std::string(json["noise_version"]) == expected.version(),
          "manifest noise version");
    Check(int(json["local_ba_budget"]["fixed_frames"]) == 8 &&
              int(json["local_ba_budget"]["max_points"]) == 6000 &&
              int(json["local_ba_budget"]["max_observations"]) == 24000,
          "manifest local BA defaults");
    Check(std::string(json["local_ba_neighborhood"]["mode"]) == "legacy" &&
              int(json["local_ba_neighborhood"]["construction_scan_limit"]) ==
                  24000,
          "default neighborhood must be traceable without profiling");
    auto noise = json["pixel_noise"];
    Check(double(noise["left"]["sigma_u"]) ==
                  context.config.pixel_noise.left.sigma_u &&
              double(noise["inlier_confidence"]) == .9,
          "manifest loses noise precision/config");
    Check(std::abs(double(noise["left"]["covariance"][0][0]) -
                   expected.BaseCovariance(false)(0, 0)) < 1e-15,
          "manifest covariance");
    Check(std::string(noise["stages"][0]) == "main_pose_tracking" &&
              std::string(noise["stages"][1]) == "window_ba" &&
              std::string(noise["stages"][2]) == "joint_ba" &&
              std::string(noise["stages"][3]) == "local_map_refinement",
          "manifest stage scope");
    Check(noise["exclusions"].size() == 4 &&
              int(json["tracking_budget"]["max_frames"]) == 64 &&
              int(json["tracking_budget"]["max_local_additions"]) == 200 &&
              int(json["tracking_budget"]["max_recovery_entries"]) == 20,
          "manifest exclusions");
    context.config.local_ba_budget.max_observations = 90;
    context.map_replayed = true;
    context.config.map_input = "legacy.bin";
    context.config.local_map_tracking = true;
    const auto replay_dir = manifest_dir / "replay";
    std::filesystem::create_directories(replay_dir);
    WriteStereoRunSummary(replay_dir, context);
    cv::FileStorage replay(
        (replay_dir / "run.json").string(),
        cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    Check(int(replay["local_ba_budget"]["max_observations"]) == 90,
          "manifest ignored explicit local BA observation budget");
    const auto replay_noise = replay["pixel_noise"];
    Check(replay.isOpened() && int(replay["map_replayed"]) == 1 &&
              double(replay_noise["left"]["sigma_u"]) ==
                  context.config.pixel_noise.left.sigma_u &&
              double(replay_noise["right"]["sigma_v"]) == 4.5,
          "replay manifest lost configured nondefault noise");
    Check(replay_noise["stages"].size() == 3 &&
              replay_noise["exclusions"].size() == 5 &&
              std::string(replay_noise["exclusions"][4]) ==
                  "legacy_archive_local_map_refinement",
          "legacy archive refinement incorrectly claims configured whitening");
    context.local_ba_statistics.maximum.selection_ms =
        std::numeric_limits<double>::infinity();
    Reject([&] { WriteStereoRunSummary(manifest_dir, context); }, "finite");
    context.local_ba_statistics.maximum.selection_ms = 0;
    context.local_ba_schedule_statistics.drain_ms =
        std::numeric_limits<double>::infinity();
    Reject([&] { WriteStereoRunSummary(manifest_dir, context); }, "finite");
    context.local_ba_schedule_statistics.drain_ms = 0;
    context.seconds = std::numeric_limits<double>::quiet_NaN();
    Reject([&] { WriteStereoRunSummary(manifest_dir, context); }, "finite");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
