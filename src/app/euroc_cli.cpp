#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <thread>

#include "../map/vi_map_session.h"
#include "tiger_vslam/gnss_replay.h"
#include "tiger_vslam/local_ba_neighborhood.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/run_logging.h"
#include "tiger_vslam/stereo_input.h"
#ifdef VSLAM_WITH_QT_GUI
#include "tiger_vslam/runtime_window.h"
#endif
#include "tiger_vslam/stereo_pipeline_config.h"
namespace keyframe {
namespace {
// Direct launches can bypass run_vislam_accuracy.sh. Set a process default
// here, before Qt and the tracking workers start. The library never changes
// its caller's OpenCL settings. Even CPU Mat ORB can enumerate GPU devices.
const char* ConfigureOpenClRuntime(const StereoConfig& config, bool offline,
                                   bool check_only) {
  if (const char* runtime = std::getenv("OPENCV_OPENCL_RUNTIME"))
    return std::string(runtime) == "disabled" ? "disabled" : "configured";
  if (std::getenv("OPENCV_OPENCL_DEVICE")) return "configured";
  if (!config.online_vislam || !config.monocular || !config.async_history ||
      !config.realtime_priority.value_or(false) || offline)
    return "default";
  if (!check_only) {
#ifdef _WIN32
    const int status = _putenv_s("OPENCV_OPENCL_RUNTIME", "disabled");
#else
    const int status = setenv("OPENCV_OPENCL_RUNTIME", "disabled", 0);
#endif
    if (status != 0)
      throw std::runtime_error("Cannot configure the OpenCV OpenCL runtime");
  }
  return "disabled";
}

void WriteLiveFrame(const std::filesystem::path& directory,
                    std::ostream& records, const StereoImages& images,
                    const StereoFrame& frame, const FrameDiagnostics& diagnostics) {
  if (!cv::imwrite((directory / (std::to_string(frame.id) + ".pgm")).string(),
                   images.left))
    throw std::runtime_error("Cannot write live preview image");
  records << "{\"frame\":" << frame.id
          << ",\"timestamp_ns\":" << frame.timestamp << ",\"xyz\":";
  if (diagnostics.online_pose &&
      diagnostics.online_pose->map_from_body.translation.allFinite()) {
    const auto& xyz = diagnostics.online_pose->map_from_body.translation;
    records << '[' << xyz.x() << ',' << xyz.y() << ',' << xyz.z() << ']';
  } else {
    records << "null";
  }
  records << ",\"tracks\":[";
  bool first = true;
  for (const auto& observation : frame.observations) {
    const auto& pixel = observation.pixel;
    if (!observation.binding || !std::isfinite(pixel.x) || !std::isfinite(pixel.y))
      continue;
    if (!first) records << ',';
    records << '[' << observation.binding->track << ',' << pixel.x << ','
            << pixel.y << ']';
    first = false;
  }
  records << "]}\n" << std::flush;
  if (!records) throw std::runtime_error("Cannot write live preview tracks");
}
}  // namespace

int RunEuroc(int argc, char** argv) {
  std::filesystem::path dataset, output = "results/extras/keyframe_euroc";
  StereoConfig config;
  std::optional<double> accel_noise_override;
  std::optional<GnssMode> gnss;
  bool gnss_joint = false;
  bool calibrate_camera_imu = false;
  bool gvins = false;
  std::optional<std::string> gnss_map;
  std::filesystem::path rtk_reference;
  std::optional<std::filesystem::path> backend_config;
  std::optional<bool> gui, async_history, track_outliers, vehicle_ground;
  std::optional<double> image_rate_hz;
  StereoFolderInput folders;
  std::filesystem::path calibration, imu_root;
  bool mode_explicit = false, auto_mode = false;
  bool autoplay = false, offline_imu = false, exit_on_finish = false;
  bool check_config = false;
  std::optional<double> offset_override, rig_rotation_sigma;
  bool live_preview = false;
  bool monocular = false;
  LogLevel log_level = LogLevel::kInfo;
  int pose_every = kDefaultPoseInterval;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("Missing argument for " + arg);
      return argv[i];
    };
    if (arg == "--help") {
      std::cout
          << "TigerVSLAM stereo inputs\n"
             "  --euroc-dir MAV0_DIR --output DIR [--config FILE]\n"
             "  --config FILE  Backend YAML with use_imu and optional preintegration\n"
             "  --gvins                             Use fix or raw from gnss0/sensor.yaml\n"
      "  --gnss-joint                        Fuse GNSS in the main VI window and its marginal prior\n"
             "  --calibrate-camera-imu              Estimate camera/IMU extrinsics and time online\n"
             "  --gnss off|fix|raw [--gnss-dir DIR]  Global VI localization (default MAV0/gnss0)\n"
             "  --estimate-gnss-extrinsic | --fixed-gnss-extrinsic  Override antenna lever arm estimation\n"
             "  --gnss-map auto|osm|offline|FILE   GUI ground map (auto uses online tiles if missing)\n"
             "  --check-config  Validate options and backend YAML without starting playback\n"
             "  --vi-map FILE  Create or reuse a metric VI map and update it on success\n"
             "  --vi-map-readonly  Localize against an existing VI map without writing it\n"
             "  --vi-map-xfeat FILE  Use XFeat ONNX features for the VI map\n"
             "  --vi-map-retrieval FILE  Add a whole-image ONNX descriptor to the VI map\n"
             "  --vi-map-lighterglue FILE  Retry difficult XFeat matches with LighterGlue ONNX\n"
             "  --vi-map-fast-match  Reduce LighterGlue input and try one more view on failure\n"
             "  --vi-map-full-search  Disable the projected local search shortcut\n"
             "  --vi-map-l3 auto|off  Recover weak queries with 3D submap alignment (default auto)\n"
             "  --vi-map-hz RATE  Limit queries to 1-10 Hz (1 with retrieval or LighterGlue, else 4)\n"
             "  --calibration FILE --left-dir DIR --right-dir DIR "
             "(--timestamps CSV | --fps FPS) --output DIR\n"
             "  --imu-root DIR  Folder VISLAM with --timestamps and DIR/imu0/{sensor.yaml,data.csv}\n"
             "  --log-level debug|info|warning|error|off\n"
             "  --pose-every N  Log a pose every N frames (default 20, "
             "0 disables)\n"
             "  --autoplay  Start playback when the --gui window opens\n"
             "  --exit-on-finish  Close the --gui window when playback finishes\n"
             "  --live-preview  Save live images and tracks (folder input "
             "with --fps and --no-gui)\n"
             "Options: --image-mode auto|rectified|raw "
             "--left-pixel-noise SU SV RHO "
             "--right-pixel-noise SU SV RHO --inlier-confidence P "
             "--features N --keyframe-gap N --ba-window N "
             "--tracking-map-frames N --tracking-map-points N "
             "--tracking-max-observations N --tracking-local-candidates N "
             "--tracking-local-additions N --tracking-recovery-entries N "
             "--tracking-pose-iterations N --tracking-refine-iterations N "
             "--frontend-budget-ms MS "
             "--local-ba-max-points N --local-ba-max-observations N "
             "--local-ba-fixed-frames N "
             "--ba-neighborhood legacy|temporal|covisibility "
             "--ba-iterations N --global-iterations N --max-frames N "
             "--no-ba --defer-local-ba --realtime-priority "
             "--no-realtime-priority "
             "--gui --no-gui --rtk-reference TUM_FILE "
             "--monocular  Monocular frontend (EuRoC cam0, metric with VI)\n"
             "  --rolling-shutter | --no-rolling-shutter  Gyro row correction\n"
             "  --rs-row-delay-us US --rs-time-offset-ms MS  Prepared image timing\n"
             "  --track-ray-check | --no-track-ray-check  Temporal ray filter\n"
             "  --track-ray-imu | --no-track-ray-imu  Gyro or visual rotation\n"
             "  --track-ray-threshold-deg DEG --track-ray-window-s SEC\n"
             "  --image-rate-hz HZ  Limit camera inputs on sensor time (0 keeps all)\n"
             "  --track-outliers | --no-track-outliers  Screen gyro-compensated tracks before PnP\n"
             "  --vehicle-ground | --no-vehicle-ground  Monocular VI road support\n"
             "  --baseline --dense-local-ba "
             "--anchor-tracking --lk-orb-check --no-lk-orb-check --lk-orb-threshold BITS "
             "--multiview --model-multiview --photometric-stereo "
             "--photometric-ba "
             "--stereo-cycle --local-map --aux-camera ID [--aux-mode combined|temporal|shared] "
             "--rig-rotation-sigma-deg DEG "
             "--cross-keyframe-landmarks --no-cross-keyframe-landmarks "
             "--stereo-depth-filter --no-stereo-depth-filter "
             "--weak-depth-rescue --no-weak-depth-rescue "
             "--cross-keyframe-association "
             "--loop-model auto|off|sim3|se3|4dof --compare-loop-models --no-revisits "
             "--mono-map-matching|--no-mono-map-matching "
             "--spatial-keyframes|--no-spatial-keyframes "
             "--history-mode async|sync "
             "--async-loop-keyframe-stride N "
             "--async-loop-max-queue-wait-ms MS --async-pgo-time-ms MS "
             "--no-landmark-quality "
             "--long-term-map-input FILE --long-term-fallback FILE "
             "--long-term-keyframes N "
             "--long-term-cache-mb MB --reclaim-retired-payloads "
             "--async-correction-fast-path "
             "--no-async-correction-fast-path "
             "--async-correction-targeted-observers "
             "--no-async-correction-targeted-observers "
             "--frontend-threads N --backend-threads N --cv-threads N "
             "--loop-features N "
             "--map-vocabulary FILE "
             "--profile-frontend "
             "--record-online-odometry --record-optimization-stages "
             "--loop-vocabulary FILE "
             "--save-map --save-long-term-map --refine-map FILE --vislam|--vislam-midpoint "
             "--vislam-solve-budget-ms MS --offline-imu --vi-relative-covariance "
             "--imu-offset-s SEC --fixed-imu-offset --estimate-imu-extrinsics --imu "
             "--imu-constant-bias "
             "--visual-sigma PIXELS --imu-stride N --gravity-sigma M_S2 "
             "--imu-noise-scale FACTOR "
             "--imu-init --imu-stationary --imu-rounds N --final-policy auto|always|on-loop "
             "--imu-solver auto|sparse|jacobi|cluster|staged|multiview "
             "--support-diagnostics\n";
      return 0;
    }
    if (arg == "--baseline") {
      config.rolling_shutter = false;
      config.track_ray_check = false;
      config.realtime_priority = false;
      config.anchor_tracking = false;
      config.multiview_triangulation = false;
      if (!config.cross_keyframe_landmarks.has_value())
        config.cross_keyframe_landmarks = false;
      config.model_multiview = false;
      config.photometric_stereo = false;
      config.photometric_bundle = false;
      config.dense_local_adjustment = false;
      config.inertial_adjustment = false;
      config.constant_inertial_bias = false;
      config.inertial_initialization = false;
      config.inertial_stationary = false;
      config.async_loop_keyframe_stride.reset();
      config.async_loop_max_queue_wait_ms.reset();
      config.async_pgo_time_ms = 0;
      config.async_correction_fast_path = true;
      config.async_correction_targeted_observers = true;
      config.frontend_threads = 4;
      config.backend_threads = 2;
      config.loop_features = 2000;
      config.profile_frontend = false;
      config.vi_relative_covariance = false;
      config.record_online_odometry = false;
      config.map_vocabulary.clear();
      config.stereo_temporal_cycle = false;
      config.local_map_tracking = false;
    } else if (arg == "--config") {
      if (backend_config)
        throw std::invalid_argument("Specify --config only once");
      backend_config = value();
    } else if (arg == "--check-config")
      check_config = true;
    else if (arg == "--euroc-dir")
      dataset = value();
    else if (arg == "--imu-root")
      imu_root = value();
    else if (arg == "--left-dir")
      folders.left = value();
    else if (arg == "--right-dir")
      folders.right = value();
    else if (arg == "--timestamps")
      folders.timestamps = value();
    else if (arg == "--fps")
      folders.fps = std::stod(value());
    else if (arg == "--calibration")
      calibration = value();
    else if (arg == "--log-level")
      log_level = ParseLogLevel(value());
    else if (arg == "--pose-every") {
      const auto interval = value();
      const auto* end = interval.data() + interval.size();
      const auto parsed = std::from_chars(interval.data(), end, pose_every);
      if (parsed.ec != std::errc{} || parsed.ptr != end || pose_every < 0)
        throw std::invalid_argument(
            "--pose-every expects a non-negative integer");
    } else if (arg == "--image-mode") {
      const auto mode = value();
      auto_mode = mode == "auto";
      mode_explicit = !auto_mode;
      if (mode == "rectified")
        config.image_mode = StereoImageMode::kRectified;
      else if (mode == "raw")
        config.image_mode = StereoImageMode::kRawModel;
      else if (!auto_mode)
        throw std::invalid_argument("Invalid --image-mode: " + mode);
    } else if (arg == "--left-pixel-noise" || arg == "--right-pixel-noise") {
      auto& noise = arg == "--left-pixel-noise" ? config.pixel_noise.left
                                                : config.pixel_noise.right;
      noise.sigma_u = std::stod(value());
      noise.sigma_v = std::stod(value());
      noise.correlation = std::stod(value());
    } else if (arg == "--inlier-confidence")
      config.pixel_noise.inlier_confidence = std::stod(value());
    else if (arg == "--output")
      output = value();
    else if (arg == "--max-frames")
      config.max_frames = std::stoi(value());
    else if (arg == "--tracking-map-frames")
      config.tracking_budget.max_frames = std::stoi(value());
    else if (arg == "--tracking-map-points")
      config.tracking_budget.max_points = std::stoi(value());
    else if (arg == "--tracking-max-observations")
      config.tracking_budget.max_observations = std::stoi(value());
    else if (arg == "--tracking-local-candidates")
      config.tracking_budget.max_local_candidates = std::stoi(value());
    else if (arg == "--tracking-local-additions")
      config.tracking_budget.max_local_additions = std::stoi(value());
    else if (arg == "--tracking-recovery-entries")
      config.tracking_budget.max_recovery_entries = std::stoi(value());
    else if (arg == "--tracking-pose-iterations")
      config.tracking_budget.pose_iterations = std::stoi(value());
    else if (arg == "--tracking-refine-iterations")
      config.tracking_budget.pose_refine_iterations = std::stoi(value());
    else if (arg == "--frontend-budget-ms")
      config.tracking_budget.soft_time_ms = std::stod(value());
    else if (arg == "--local-ba-max-points")
      config.local_ba_budget.max_points = std::stoi(value());
    else if (arg == "--local-ba-max-observations")
      config.local_ba_budget.max_observations = std::stoi(value());
    else if (arg == "--local-ba-fixed-frames")
      config.local_ba_budget.fixed_frames = std::stoi(value());
    else if (arg == "--ba-neighborhood") {
      if (i + 1 >= argc)
        throw std::invalid_argument("Missing argument for --ba-neighborhood");
      config.local_ba_budget.neighborhood = ParseLocalBaNeighborhood(value());
    } else if (arg == "--features") {
      config.features = std::stoi(value());
    } else if (arg == "--keyframe-gap") {
      config.keyframe_gap = std::stoi(value());
    } else if (arg == "--ba-window") {
      config.ba_window = std::stoi(value());
    } else if (arg == "--ba-iterations") {
      config.ba_iterations = std::stoi(value());
    } else if (arg == "--global-iterations")
      config.global_iterations = std::stoi(value());
    else if (arg == "--no-ba") {
      config.bundle_adjustment = false;
    } else if (arg == "--realtime-priority")
      config.realtime_priority = true;
    else if (arg == "--no-realtime-priority")
      config.realtime_priority = false;
    else if (arg == "--defer-local-ba")
      config.defer_local_ba = true;
    else if (arg == "--no-global-ba" || arg == "--no-joint-ba") {
      // Compatibility with scripts that explicitly disabled final BA.
    } else if (arg == "--dense-local-ba")
      config.dense_local_adjustment = true;
    else if (arg == "--vi-map" || arg == "--vi-map-xfeat" || arg == "--vi-map-retrieval" ||
             arg == "--vi-map-lighterglue") {
      auto& path = arg == "--vi-map" ? config.vi_map :
                   arg == "--vi-map-xfeat" ? config.vi_map_xfeat :
                   arg == "--vi-map-lighterglue" ? config.vi_map_lighterglue :
                   config.vi_map_retrieval;
      if (!path.empty()) throw std::invalid_argument("Specify " + arg + " only once");
      path = value();
      if (path.empty()) throw std::invalid_argument(arg + " requires a file");
    } else if (arg == "--vi-map-l3") {
      if (config.vi_map_l3) throw std::invalid_argument("Specify --vi-map-l3 only once");
      const auto mode = value();
      if (mode != "auto" && mode != "off")
        throw std::invalid_argument("Expected --vi-map-l3 auto or off");
      config.vi_map_l3 = mode == "auto";
    } else if (arg == "--vi-map-hz") {
      if (config.vi_map_hz) throw std::invalid_argument("Specify --vi-map-hz only once");
      const auto rate = value();
      size_t end = 0;
      config.vi_map_hz = std::stod(rate, &end);
      if (end != rate.size()) throw std::invalid_argument("Invalid --vi-map-hz");
    } else if (arg == "--vi-map-readonly")
      config.vi_map_readonly = true;
    else if (arg == "--vi-map-fast-match")
      config.vi_map_fast_match = true;
    else if (arg == "--vi-map-full-search")
      config.vi_map_full_search = true;
    else if (arg == "--save-map")
      config.save_map = true;
    else if (arg == "--save-long-term-map")
      config.save_long_term_map = true;
    else if (arg == "--lk-orb-check")
      config.temporal_orb_check = true;
    else if (arg == "--no-lk-orb-check")
      config.temporal_orb_check = false;
    else if (arg == "--lk-orb-threshold")
      config.temporal_orb_max_hamming = std::stoi(value());
    else if (arg == "--anchor-tracking")
      config.anchor_tracking = true;
    else if (arg == "--multiview")
      config.multiview_triangulation = true;
    else if (arg == "--model-multiview")
      config.model_multiview = true;
    else if (arg == "--photometric-stereo")
      config.photometric_stereo = true;
    else if (arg == "--photometric-ba")
      config.photometric_bundle = true;
    else if (arg == "--loop-model")
      config.loop_model = ParseLoopModel(value());
    else if (arg == "--compare-loop-models")
      config.compare_loop_models = true;
    else if (arg == "--no-revisits")
      config.vi_revisits = false;
    else if (arg == "--mono-map-matching" || arg == "--no-mono-map-matching")
      config.mono_map_matching = arg == "--mono-map-matching";
    else if (arg == "--spatial-keyframes" || arg == "--no-spatial-keyframes")
      config.spatial_keyframes = arg == "--spatial-keyframes";
    else if (arg == "--history-mode") {
      const auto mode = value();
      if (mode != "async" && mode != "sync")
        throw std::invalid_argument("Expected --history-mode async or sync");
      async_history = mode == "async";
    } else if (arg == "--async-loop-keyframe-stride")
      config.async_loop_keyframe_stride = std::stoi(value());
    else if (arg == "--async-loop-max-queue-wait-ms")
      config.async_loop_max_queue_wait_ms = std::stod(value());
    else if (arg == "--async-pgo-time-ms")
      config.async_pgo_time_ms = std::stod(value());
    else if (arg == "--async-correction-fast-path")
      config.async_correction_fast_path = true;
    else if (arg == "--no-async-correction-fast-path")
      config.async_correction_fast_path = false;
    else if (arg == "--async-correction-targeted-observers")
      config.async_correction_targeted_observers = true;
    else if (arg == "--no-async-correction-targeted-observers")
      config.async_correction_targeted_observers = false;
    else if (arg == "--cv-threads")
      config.cv_threads = std::stoi(value());
    else if (arg == "--frontend-threads")
      config.frontend_threads = std::stoi(value());
    else if (arg == "--backend-threads")
      config.backend_threads = std::stoi(value());
    else if (arg == "--loop-features")
      config.loop_features = std::stoi(value());
    else if (arg == "--profile-frontend")
      config.profile_frontend = true;
    else if (arg == "--vi-relative-covariance")
      config.vi_relative_covariance = true;
    else if (arg == "--record-optimization-stages")
      config.record_optimization_stages = true;
    else if (arg == "--record-online-odometry")
      config.record_online_odometry = true;
    else if (arg == "--loop-vocabulary")
      config.loop_vocabulary = value();
    else if (arg == "--map-vocabulary")
      config.map_vocabulary = value();
    else if (arg == "--long-term-map-input")
      config.long_term_map_input = value();
    else if (arg == "--long-term-fallback")
      config.long_term_fallback_input = value();
    else if (arg == "--long-term-keyframes")
      config.long_term_keyframes = std::stoul(value());
    else if (arg == "--long-term-cache-mb")
      config.long_term_cache_bytes =
          static_cast<size_t>(std::stod(value()) * 1024 * 1024);
    else if (arg == "--rig-rotation-sigma-deg") {
      const auto degrees = value();
      size_t end = 0;
      rig_rotation_sigma = std::stod(degrees, &end) * (std::acos(-1.) / 180.);
      if (end != degrees.size())
        throw std::invalid_argument("Invalid --rig-rotation-sigma-deg");
    } else if (arg == "--aux-camera") {
      const std::string id = value();
      size_t end = 0;
      config.auxiliary_cameras.push_back(std::stoi(id, &end));
      if (end != id.size()) throw std::invalid_argument("Invalid auxiliary camera ID");
    } else if (arg == "--aux-mode") {
      const auto mode = value();
      if (mode == "combined") config.auxiliary_mode = AuxiliaryMode::kCombined;
      else if (mode == "temporal") config.auxiliary_mode = AuxiliaryMode::kTemporal;
      else if (mode == "shared") config.auxiliary_mode = AuxiliaryMode::kShared;
      else throw std::invalid_argument("Invalid --aux-mode");
    } else if (arg == "--stereo-cycle")
      config.stereo_temporal_cycle = true;
    else if (arg == "--stereo-depth-filter" || arg == "--no-stereo-depth-filter")
      config.stereo_depth_filter = arg == "--stereo-depth-filter";
    else if (arg == "--weak-depth-rescue" || arg == "--no-weak-depth-rescue")
      config.weak_depth_rescue = arg == "--weak-depth-rescue";
    else if (arg == "--cross-keyframe-landmarks")
      config.cross_keyframe_landmarks = true;
    else if (arg == "--no-cross-keyframe-landmarks")
      config.cross_keyframe_landmarks = false;
    else if (arg == "--cross-keyframe-association")
      config.cross_keyframe_association = true;
    else if (arg == "--local-map")
      config.local_map_tracking = true;
    else if (arg == "--support-diagnostics")
      config.support_diagnostics = true;
    else if (arg == "--no-landmark-quality")
      config.landmark_quality = false;
    else if (arg == "--keyframe-lifecycle-eval")
      config.keyframe_lifecycle_evaluation = true;
    else if (arg == "--keyframe-lifecycle-apply-tracking")
      config.keyframe_lifecycle_evaluation =
          config.keyframe_lifecycle_apply_tracking = true;
    else if (arg == "--keyframe-lifecycle-apply-local-ba")
      config.keyframe_lifecycle_evaluation =
          config.keyframe_lifecycle_apply_local_ba = true;
    else if (arg == "--reclaim-retired-payloads")
      config.reclaim_retired_payloads = true;
    else if (arg == "--gvins")
      gvins = true;
    else if (arg == "--gnss-joint")
      gnss_joint = true;
    else if (arg == "--gnss")
      gnss = ParseGnssMode(value());
    else if (arg == "--gnss-dir")
      config.gnss_dir = value();
    else if (arg == "--estimate-gnss-extrinsic" || arg == "--fixed-gnss-extrinsic") {
      if (config.estimate_gnss_extrinsic.has_value())
        throw std::invalid_argument("Choose one GNSS extrinsic option");
      config.estimate_gnss_extrinsic = arg == "--estimate-gnss-extrinsic";
    }
    else if (arg == "--gnss-map")
      gnss_map = value();
    else if (arg == "--rtk-reference")
      rtk_reference = value();
    else if (arg == "--vislam")
      config.online_vislam = PreintegrationMethod::kTangent;
    else if (arg == "--vislam-midpoint")
      config.online_vislam = PreintegrationMethod::kMidpoint;
    else if (arg == "--image-rate-hz") {
      const auto rate = value();
      size_t used = 0;
      image_rate_hz = std::stod(rate, &used);
      if (used != rate.size()) throw std::invalid_argument("Invalid --image-rate-hz");
    }
    else if (arg == "--track-outliers" || arg == "--no-track-outliers")
      track_outliers = arg == "--track-outliers";
    else if (arg == "--vehicle-ground" || arg == "--no-vehicle-ground")
      vehicle_ground = arg == "--vehicle-ground";
    else if (arg == "--rolling-shutter" || arg == "--no-rolling-shutter")
      config.rolling_shutter = arg == "--rolling-shutter";
    else if (arg == "--rs-row-delay-us")
      config.rolling_shutter_row_delay_s = std::stod(value()) * 1e-6;
    else if (arg == "--rs-time-offset-ms")
      config.rolling_shutter_time_offset_s = std::stod(value()) * 1e-3;
    else if (arg == "--track-ray-check" || arg == "--no-track-ray-check")
      config.track_ray_check = arg == "--track-ray-check";
    else if (arg == "--track-ray-imu" || arg == "--no-track-ray-imu")
      config.track_ray_use_imu = arg == "--track-ray-imu";
    else if (arg == "--track-ray-threshold-deg")
      config.track_ray_threshold_deg = std::stod(value());
    else if (arg == "--track-ray-window-s")
      config.track_ray_window_s = std::stod(value());
    else if (arg == "--offline-imu")
      offline_imu = true;
    else if (arg == "--vislam-solve-budget-ms")
      config.vislam_solve_budget_ms = std::stod(value());
    else if (arg == "--imu-offset-s")
      offset_override = std::stod(value());
    else if (arg == "--fixed-imu-offset")
      config.estimate_time_offset = false;
    else if (arg == "--calibrate-camera-imu")
      calibrate_camera_imu = true;
    else if (arg == "--estimate-imu-extrinsics")
      config.estimate_imu_extrinsics = true;
    else if (arg == "--imu")
      config.inertial_adjustment = true;
    else if (arg == "--imu-constant-bias") {
      config.constant_inertial_bias = true;
      config.inertial_adjustment = true;
    } else if (arg == "--visual-sigma")
      config.visual_sigma = std::stod(value());
    else if (arg == "--imu-init") {
      config.inertial_initialization = true;
      config.inertial_adjustment = true;
    } else if (arg == "--imu-stationary") {
      config.inertial_stationary = true;
      config.inertial_adjustment = true;
    } else if (arg == "--imu-rounds")
      config.inertial_rounds = std::stoi(value());
    else if (arg == "--final-policy") {
      const auto choice = value();
      if (choice == "always") config.vi_final_mode = ViFinalMode::kAlways;
      else if (choice == "auto") config.vi_final_mode = ViFinalMode::kAuto;
      else if (choice == "on-loop") config.vi_final_mode = ViFinalMode::kOnLoop;
      else throw std::invalid_argument("Expected --final-policy auto, always or on-loop");
    } else if (arg == "--imu-solver")
      config.inertial_solver = value();
    else if (arg == "--imu-stride")
      config.inertial_stride = std::stoi(value());
    else if (arg == "--gravity-sigma")
      config.gravity_sigma = std::stod(value());
    else if (arg == "--imu-noise-scale")
      accel_noise_override = std::stod(value());
    else if (arg == "--refine-map")
      config.map_input = value();
    else if (arg == "--gui")
      gui = true;
    else if (arg == "--no-gui")
      gui = false;
    else if (arg == "--autoplay")
      autoplay = true;
    else if (arg == "--exit-on-finish")
      exit_on_finish = true;
    else if (arg == "--live-preview")
      live_preview = true;
    else if (arg == "--monocular")
      monocular = true;
    else
      throw std::runtime_error("Unknown EuRoC option: " + arg);
  }
  if (autoplay && !gui.value_or(false))
    throw std::invalid_argument("--autoplay requires --gui");
  if (exit_on_finish && !gui.value_or(false))
    throw std::invalid_argument("--exit-on-finish requires --gui");
  const bool folder_mode = !calibration.empty() || !folders.left.empty() ||
                           !folders.right.empty() ||
                           !folders.timestamps.empty() || folders.fps != 0;
  if (!imu_root.empty() && !folder_mode)
    throw std::invalid_argument("--imu-root is for stereo folders only");
  if (live_preview &&
      (!folder_mode || !std::isfinite(folders.fps) || folders.fps < 1 ||
       gui != false || !config.map_input.empty()))
    throw std::invalid_argument(
        "--live-preview requires --no-gui and stereo folders with --fps >= 1");
  std::shared_ptr<const StereoSequence> sequence;
  if (folder_mode) {
    if (!dataset.empty() || calibration.empty() || folders.left.empty() ||
        folders.right.empty())
      throw std::invalid_argument(
          "Use --calibration, --left-dir and --right-dir together");
    const auto rig = LoadStereoCalibration(calibration);
    if (mode_explicit && rig.image_mode != config.image_mode)
      throw std::invalid_argument(
          "--image-mode conflicts with the calibration");
    config.image_mode = rig.image_mode;
    sequence =
        std::make_shared<const StereoSequence>(OpenStereoFolders(folders, rig));
  }
  if (monocular) {
    if (folder_mode || dataset.empty())
      throw std::invalid_argument("--monocular requires --euroc-dir MAV0_DIR");
    config.monocular = true;
  }
  const bool fixed_offset = !config.estimate_time_offset;
  if (backend_config) config = LoadBackendConfig(*backend_config, config);
  if (rig_rotation_sigma)
    config.multiview_camera_rotation_sigma_rad = *rig_rotation_sigma;
  if (calibrate_camera_imu) {
    config.online_calibration = true;
    config.estimate_time_offset = !fixed_offset;
    config.estimate_extrinsic_rotation = true;
    config.estimate_extrinsic_translation = true;
    if (config.multiview_gyro_rotation_sigma_rad > 0.) {
      std::clog << "[TigerVSLAM INFO] Holding gyro axis calibration fixed "
                   "while estimating camera-to-IMU rotation\n";
      config.multiview_gyro_rotation_sigma_rad = 0.;
    }
  }
  if (gnss) config.gnss_mode = *gnss;
  if (gnss_joint) config.gnss_joint_viba = true;
  if (folder_mode) {
    if (!imu_root.empty() && !config.online_vislam)
      throw std::invalid_argument("--imu-root requires online VISLAM");
    if (config.online_vislam &&
        (imu_root.empty() || folders.timestamps.empty() || folders.fps != 0))
      throw std::invalid_argument(
          "Folder VISLAM requires --imu-root and --timestamps without --fps");
    dataset = imu_root;
  } else if (!dataset.empty() && !mode_explicit &&
             (auto_mode || config.online_vislam)) {
    config.image_mode = DetectEurocImageMode(dataset, monocular);
  }
  if (gvins) {
    if (gnss) throw std::invalid_argument("Choose --gvins or --gnss MODE");
    config.gnss_mode = GnssReplay::DetectMode(
        config.gnss_dir.empty() ? dataset / "gnss0" : config.gnss_dir);
  }
  if (async_history) config.async_history = *async_history;
  if (image_rate_hz) config.image_rate_hz = *image_rate_hz;
  if (track_outliers) config.track_outliers = *track_outliers;
  if (vehicle_ground) config.vehicle_ground = *vehicle_ground;
  if (accel_noise_override) config.imu_noise_scale = *accel_noise_override;
  if (offset_override) config.camera_imu_offset_s = *offset_override;
  config = ValidateStereoPipelineConfig(config);
  if (!config.vi_revisits && !config.online_vislam)
    throw std::invalid_argument("--no-revisits requires online VISLAM");
  if (!rtk_reference.empty()) {
    if (!gui.value_or(folder_mode) || !config.online_vislam || config.gnss_mode != GnssMode::kOff ||
        !(config.monocular || config.multiview_odometry))
      throw std::invalid_argument("--rtk-reference needs a VI map in --gui without GNSS fusion");
    if (std::filesystem::is_directory(rtk_reference)) rtk_reference /= "rtk_trj.txt";
    if (!std::filesystem::is_regular_file(rtk_reference))
      throw std::invalid_argument("Cannot read RTK position reference " + rtk_reference.string());
  }
  if (gnss_map) {
    if (!gui.value_or(folder_mode) || config.gnss_mode == GnssMode::kOff)
      throw std::invalid_argument("--gnss-map requires --gui and GNSS positioning");
    if (*gnss_map != "auto" && *gnss_map != "osm" && *gnss_map != "offline" &&
        !std::filesystem::is_regular_file(*gnss_map))
      throw std::invalid_argument("Expected --gnss-map auto|osm|offline or a GeoJSON file");
  }
  if (offline_imu && gui.value_or(folder_mode))
    throw std::invalid_argument("--offline-imu requires --no-gui");
  if (offline_imu && !config.online_vislam)
    throw std::invalid_argument("--offline-imu requires online VISLAM");
  const int feature_target = EffectiveFeatureTarget(config);
  if ((!sequence && dataset.empty()) || feature_target < 100 ||
      feature_target > 5000 || config.keyframe_gap < 1 ||
      config.ba_window < 2 || EffectiveLocalBaIterations(config) < 1 ||
      config.global_iterations < 1 || config.max_frames < 0 ||
      config.frontend_threads < 1 || config.frontend_threads > 8 ||
      config.backend_threads < 1 || config.backend_threads > 4 ||
      config.loop_features < 500 || config.loop_features > 5000 ||
      !std::isfinite(config.visual_sigma) || config.visual_sigma < .05 ||
      config.visual_sigma > 5 || config.inertial_stride < 1 ||
      config.inertial_stride > 40 || !std::isfinite(config.gravity_sigma) ||
      config.gravity_sigma < 0 || config.gravity_sigma > .2 ||
      config.inertial_rounds < 1 || config.inertial_rounds > 20 ||
      (config.inertial_solver != "auto" && config.inertial_solver != "sparse" &&
       config.inertial_solver != "staged" &&
       config.inertial_solver != "multiview" &&
       config.inertial_solver != "jacobi" &&
       config.inertial_solver != "cluster"))
    throw std::runtime_error("Invalid EuRoC configuration");
  if (config.support_diagnostics && !config.map_input.empty())
    throw std::runtime_error(
        "Support diagnostics are unavailable with --refine-map");
  if (config.stereo_temporal_cycle && !config.map_input.empty())
    throw std::runtime_error("Stereo cycle is unavailable with --refine-map");
  if (config.record_online_odometry && !config.map_input.empty())
    throw std::runtime_error(
        "Online odometry is unavailable with --refine-map");
#ifndef VSLAM_WITH_QT_GUI
  if (gui.value_or(false))
    throw std::runtime_error("TigerVSLAM was built without Qt. Use --no-gui.");
#endif
  const char* opencl_runtime =
      ConfigureOpenClRuntime(config, offline_imu, check_config);
  if (check_config) {
    prior::CheckInputs(config, output);
    GnssSettings receiver;
    if (config.gnss_mode != GnssMode::kOff)
      receiver = GnssReplay::Check(
          config.gnss_dir.empty() ? dataset / "gnss0" : config.gnss_dir,
          config.gnss_mode, config.estimate_gnss_extrinsic);
    std::cout << "Configuration OK"
              << " camera=" << (config.monocular ? "mono" : "stereo")
              << " image_mode="
              << (config.image_mode == StereoImageMode::kRawModel ? "raw"
                                                                 : "rectified")
              << " multiview_odometry="
              << (config.multiview_odometry ? "true" : "false")
              << " imu_solver="
              << (config.inertial_adjustment ? config.inertial_solver : "off")
              << " loop_model=" << LoopModelName(*config.loop_model)
              << " async_history=" << (config.async_history ? "true" : "false")
              << " compare_loop_models=" << (config.compare_loop_models ? "true" : "false")
              << " gnss_mode=" << GnssModeName(config.gnss_mode)
              << " gnss_joint_viba=" << (config.gnss_joint_viba ? "true" : "false")
              << " accel_noise_scale=" << config.imu_noise_scale
              << " estimate_lever_arm=" << (receiver.estimate_lever_arm ? "true" : "false")
              << " multiview_camera_rotation_sigma_rad=" << config.multiview_camera_rotation_sigma_rad
              << " online_calibration=" << (config.online_calibration ? "true" : "false")
              << " estimate_extrinsic_rotation=" << (config.EstimateRotation() ? "true" : "false")
              << " estimate_extrinsic_translation=" << (config.EstimateTranslation() ? "true" : "false")
              << " estimate_time_offset=" << (config.estimate_time_offset ? "true" : "false")
              << " gravity_aligned_odometry=" << (config.UsesGravityOdometry() ? "true" : "false")
              << " deterministic_vi_replay=" << (config.deterministic_vi_replay ? "true" : "false")
              << " online_vislam=" << (config.online_vislam ? "true" : "false")
              << " online_preintegration="
              << (!config.online_vislam ? "disabled"
                  : *config.online_vislam == PreintegrationMethod::kTangent
                      ? "tangent" : "midpoint")
              << " rolling_shutter=" << (*config.rolling_shutter ? "true" : "false")
              << " track_ray_check=" << (*config.track_ray_check ? "true" : "false")
              << " image_rate_hz=" << config.image_rate_hz
              << " track_outliers=" << (config.track_outliers ? "true" : "false")
              << " vehicle_motion=" << (config.vehicle_motion ? "true" : "false")
              << " vehicle_ground=" << (config.vehicle_ground ? "true" : "false")
              << " vehicle_velocity=" << (config.vehicle_velocity ? "true" : "false")
              << " imu_offset_s=" << config.camera_imu_offset_s
              << " mono_stationary_start=" << (config.mono_stationary_start ? "true" : "false")
              << " gravity_magnitude=" << config.gravity_magnitude
              << " vi_final_policy=" << config.ViFinalPolicy()
              << " vi_revisits=" << (config.vi_revisits ? "true" : "false")
              << " mono_map_matching=" << (config.MonoMapMatching() ? "true" : "false")
              << " spatial_keyframes=" << (config.SpatialKeyframes() ? "true" : "false")
              << " opencv_opencl_runtime=" << opencl_runtime
              << " vi_map=" << (config.vi_map.empty() ? "off" :
                                      config.vi_map_readonly ? "readonly" : "update")
              << " vi_map_features=" << (config.vi_map_xfeat.empty() ? "orb" : "xfeat")
              << " vi_map_retrieval=" << (config.vi_map_retrieval.empty() ? "off" : "onnx")
              << " vi_map_matcher=" << (config.vi_map_lighterglue.empty() ? "mutual" : "lighterglue")
              << " vi_map_fast_match=" << (config.vi_map_fast_match ? "on" : "off")
              << " vi_map_search=" << (config.vi_map_full_search ? "full" : "adaptive")
              << " vi_map_l3=" << (config.ViMapSubmaps() ? "auto" : "off")
              << " vi_map_hz=" << (config.vi_map.empty() ? 0. : config.ViMapQueryHz())
              << '\n';
    return 0;
  }
#ifdef VSLAM_WITH_QT_GUI
  if (gui.value_or(folder_mode))
    return RunStereoWindow(argc, argv, dataset, output, config, sequence,
                           log_level, pose_every, autoplay, exit_on_finish,
                           gnss_map.value_or("auto"), rtk_reference);
#endif
  PipelineHooks hooks;
  hooks.offline_imu = offline_imu;
  std::ofstream records;
  const auto preview_directory = output / "live";
  if (live_preview) {
    std::filesystem::create_directories(preview_directory);
    records.open(preview_directory / "frames.jsonl");
    if (!records) throw std::runtime_error("Cannot open live preview tracks");
    using Clock = std::chrono::steady_clock;
    const auto interval = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / folders.fps));
    hooks.before_frame = [next = Clock::now(), interval]() mutable {
      std::this_thread::sleep_until(next);
      next = Clock::now() + interval;
    };
    hooks.frame_images = [&](const StereoImages& images, const StereoFrame& frame,
                             const FrameDiagnostics& diagnostics) {
      WriteLiveFrame(preview_directory, records, images, frame, diagnostics);
    };
  }
  RunLoggedStereo(sequence.get(), dataset, output, config, log_level,
                  pose_every, std::move(hooks));
  return 0;
}
}  // namespace keyframe
