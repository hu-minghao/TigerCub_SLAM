#ifndef TIGER_VSLAM_EUROC_H_
#define TIGER_VSLAM_EUROC_H_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <optional>
#include <string>
#include <vector>

#include "tiger_vslam/camera_model.h"
#include "tiger_vslam/observation_noise.h"
#include "tiger_vslam/temporal_orb_appearance.h"
#include "tiger_vslam/tracking_budget.h"

namespace keyframe {
class FeatureParallelExecutor;
class StereoModelContext;
class RollingShutterModel;
struct RollingShutterSpec;
class ImageGeometry;
class ObservationBinding;
class StereoFactorFactory;
class LocalMapSnapshot;
using Vector3 = Eigen::Vector3d;
using Matrix3 = Eigen::Matrix3d;
struct Camera {
  double fx = 0, fy = 0, cx = 0, cy = 0, baseline = 0;
  cv::Mat Matrix() const;
};
struct CameraPose {
  Matrix3 rotation = Matrix3::Identity();  // World to rectified left camera.
  Vector3 translation = Vector3::Zero();
  Vector3 Center() const { return -rotation.transpose() * translation; }
  Vector3 Transform(const Vector3& point) const {
    return rotation * point + translation;
  }
};
CameraPose Compose(const CameraPose& a, const CameraPose& b);
CameraPose Inverse(const CameraPose& pose);
struct Observation {
  int point = -1;
  cv::Point2f pixel;
  float right = -1;
  float right_y = -1;  // Model pixel factors use the true right image row.
  float weight = 1;    // Bounded square-root information from patch alignment.
  std::shared_ptr<const ObservationBinding> binding = {};
};
struct Landmark {
  Vector3 position = Vector3::Zero();
  // Multiplier on the robust objective, independent of patch whitening.
  float depth_information = 1.f;
};
namespace inertial { struct GroundPath; }
// Independent lower-image tracks, expressed at the IMU centre in the
// body XY plane. Retain the measured velocity, never the fitted state.
struct GroundVelocity {
  Eigen::Vector2d metres_per_second;
  double sigma;
  std::shared_ptr<const inertial::GroundPath> path = {};
};
struct AuxiliaryFrame;
struct StereoFrame {
  int id = 0;
  int64_t timestamp = 0;
  CameraPose pose;
  std::vector<Observation> observations;
  bool keyframe = false;
  int anchor = 0;
  CameraPose from_anchor;
  std::string status = "tracking";
  bool local_ba_retired = false;
  std::optional<GroundVelocity> ground_velocity;
  // Independent, immutable image tracks. Never counted as primary stereo inliers.
  std::shared_ptr<const AuxiliaryFrame> auxiliary = {};
};
// A tracked but not-yet-triangulated feature candidate. Track ids persist
// across frames; the local mapping backend promotes them once it has enough
// baseline between keyframes.
struct MonoCandidate {
  uint64_t track = 0;
  cv::Point2f pixel{0, 0};
};
struct StereoSeed {
  Observation measurement;
  Vector3 position = Vector3::Zero();  // Left-camera coordinates, no global ID.
};
enum class StereoImageMode { kRectified, kRawModel };
enum class PreintegrationMethod { kTangent, kMidpoint };
enum class ViFinalMode { kAlways, kOnLoop, kAuto };
// Multipliers of the calibrated densities, applied before propagating the
// complete joint covariance. In particular a bias walk is not white noise.
struct ImuNoiseScale {
  double gyro = 1., accel = 1., gyro_walk = 1., accel_walk = 1.;
  bool IsIdentity() const {
    return gyro == 1. && accel == 1. && gyro_walk == 1. && accel_walk == 1.;
  }
};
enum class LoopModel { kAuto, kOff, kSim3, kSE3, kGravity4DoF };
enum class GnssMode { kOff, kFix, kRaw };
enum class AuxiliaryMode { kCombined, kTemporal, kShared };

// In calibrated IMU axes, metres from the IMU origin to a rolling axle.
// This is deliberately independent of both camera and GNSS extrinsics.
struct VehicleVelocity {
  Vector3 forward_imu = Vector3::Zero();
  Vector3 axle_imu_m = Vector3::Zero();
  double sigma_mps = 0.;
};

struct StereoConfig {
  TrackingBudget tracking_budget;
  LocalBaBudget local_ba_budget;
  std::optional<int> features;
  int keyframe_gap = 5;
  int ba_window = 10;
  std::optional<int> ba_iterations;
  int global_iterations = 30;
  int max_frames = 0;
  bool bundle_adjustment = true;
  bool defer_local_ba = false;
  std::optional<bool> realtime_priority;
  bool dense_local_adjustment = false;
  bool save_map = false;
  bool save_long_term_map = false;
  // Metric, gravity-aligned place map. The existing visual archives use
  // different coordinate frames and cannot be opened through this path.
  std::filesystem::path vi_map, vi_map_xfeat, vi_map_retrieval, vi_map_lighterglue;
  std::optional<double> vi_map_hz;
  bool vi_map_readonly = false;
  bool vi_map_full_search = false;
  bool vi_map_fast_match = false;
  std::optional<bool> vi_map_l3;
  bool ViMapSubmaps() const { return !vi_map.empty() && vi_map_l3.value_or(true); }
  double ViMapQueryHz() const {
    return vi_map_hz.value_or(vi_map_retrieval.empty() && vi_map_lighterglue.empty() ? 4. : 1.);
  }
  bool anchor_tracking = true;
  bool temporal_orb_check = false;
  int temporal_orb_max_hamming = kDefaultTemporalOrbHamming;
  bool multiview_triangulation = false;
  std::vector<int> auxiliary_cameras = {};
  AuxiliaryMode auxiliary_mode = AuxiliaryMode::kCombined;
  bool photometric_stereo = false;
  bool photometric_bundle = false;
  std::optional<LoopModel> loop_model;
  bool compare_loop_models = false;
  // Independent of the pose graph. Archived patches and full-sequence
  // image searches may also recover correspondences across visits.
  bool vi_revisits = true;
  std::optional<int> async_loop_keyframe_stride;
  std::optional<double> async_loop_max_queue_wait_ms;
  double async_pgo_time_ms = 0;
  bool async_correction_fast_path = true;
  bool async_correction_targeted_observers = true;
  int frontend_threads = 4;
  int backend_threads = 2;
  int cv_threads = 4;
  int loop_features = 2000;
  std::string map_vocabulary;
  bool profile_frontend = false;
  bool vi_relative_covariance = false;
  bool record_online_odometry = false;
  bool record_optimization_stages = false;
  bool local_map_tracking = false;
  // Independent of loop detection and of the legacy stereo projection pass.
  std::optional<bool> mono_map_matching;
  bool MonoMapMatching() const {
    // Keep the other VI profiles opt-in. A road sequence can start in
    // motion and need not have a verified rest-to-motion scale estimate.
    return monocular && online_vislam &&
           mono_map_matching.value_or(vehicle_ground && mono_stationary_start);
  }
  // Keep the selection policy independently switchable for the same matcher.
  std::optional<bool> spatial_keyframes;
  bool SpatialKeyframes() const {
    return online_vislam && spatial_keyframes.value_or(MonoMapMatching());
  }
  bool inertial_adjustment = false;
  ViFinalMode vi_final_mode = ViFinalMode::kAlways;
  const char* ViFinalPolicy() const {
    if (!inertial_adjustment || !online_vislam) return "off";
    if (vi_final_mode == ViFinalMode::kAuto) return "auto";
    return vi_final_mode == ViFinalMode::kOnLoop ? "on-loop" : "always";
  }
  bool ShouldRunViFinal(bool confirmed_loop, bool calibrated_ground) const {
    return inertial_adjustment && online_vislam &&
        (vi_final_mode == ViFinalMode::kAlways || confirmed_loop ||
         (vi_final_mode == ViFinalMode::kAuto && calibrated_ground));
  }
  std::optional<PreintegrationMethod> online_vislam;
  GnssMode gnss_mode = GnssMode::kOff;
  std::filesystem::path gnss_dir;  // Default dataset/gnss0 when enabled.
  std::optional<bool> estimate_gnss_extrinsic;  // Override gnss0/sensor.yaml.
  bool gnss_joint_viba = false;
  bool gravity_aligned_odometry = false;  // Opt in for legacy stereo VI.
  // Use exposure boundaries for stereo creation and VI scheduling even if
  // wall-clock playback falls behind. Disabled on latency-first profiles.
  bool deterministic_vi_replay = false;
  bool UsesGravityOdometry() const {
    return monocular || (online_vislam && (multiview_odometry ||
                            gravity_aligned_odometry || !vi_map.empty() ||
                            gnss_mode != GnssMode::kOff));
  }
  double vislam_solve_budget_ms = 0;
  double image_rate_hz = 0;  // Average input rate cap on camera timestamps. 0 keeps all frames.
  int vislam_window_hz = 0;  // Full joint updates per sensor second, 0 = every frame.
  bool historical_ba = false;
  int recent_full_states = 0;  // Zero disables partial VI marginalization.
  // t_imu = t_camera + camera_imu_offset_s.
  double camera_imu_offset_s = 0;
  bool estimate_time_offset = true;
  bool estimate_imu_extrinsics = false;  // Legacy switch enables both.
  bool estimate_extrinsic_rotation = false;
  bool estimate_extrinsic_translation = false;
  bool online_calibration = false;
  double time_offset_prior_sigma = .003;  // seconds
  double calibration_update_hz = 2.;
  bool EstimateRotation() const {
    return estimate_imu_extrinsics || estimate_extrinsic_rotation;
  }
  bool EstimateTranslation() const {
    return estimate_imu_extrinsics || estimate_extrinsic_translation;
  }
  bool constant_inertial_bias = false;
  int inertial_stride = 1;
  int inertial_rounds = 2;
  bool inertial_initialization = false;
  bool inertial_stationary = false;
  double imu_noise_scale = 10.;  // Accelerometer white-noise density.
  double gyro_noise_scale = 1., gyro_walk_scale = 1., accel_walk_scale = 1.;
  bool support_diagnostics = false;
  bool landmark_quality = true;
  bool keyframe_lifecycle_evaluation = false;
  bool keyframe_lifecycle_apply_tracking = false;
  bool keyframe_lifecycle_apply_local_ba = false;
  bool reclaim_retired_payloads = false;
  bool stereo_temporal_cycle = false;
  std::string inertial_solver = "auto";
  StereoNoiseConfig pixel_noise;
  double visual_sigma = .5;
  double gravity_sigma =
      0;  // Zero fixes |g|; nonzero is a soft magnitude prior.
  std::filesystem::path map_input;
  std::filesystem::path long_term_map_input;
  std::filesystem::path long_term_fallback_input;
  size_t long_term_cache_bytes = 128ull * 1024 * 1024;
  size_t long_term_keyframes = 20;
  std::filesystem::path loop_vocabulary;
  StereoImageMode image_mode = StereoImageMode::kRectified;
  // Unset switches can be supplied by the dataset profile.
  std::optional<bool> rolling_shutter, track_ray_check;
  std::optional<double> rolling_shutter_row_delay_s, rolling_shutter_time_offset_s;
  bool track_ray_use_imu = true;
  bool track_outliers = false;  // Gyro-based track screening before pose estimation.
  double track_ray_threshold_deg = 1., track_ray_window_s = .25;
  bool monocular = false;
  bool mono_fast_init = false;
  // Verify a stationary prefix before using its zero velocity and tilt.
  bool mono_stationary_start = false;
  double gravity_magnitude = 9.81;
  // Nonzero requests a longer interval of inertial excitation for moving
  // monocular starts. Zero retains the standard bootstrap and feedback.
  double mono_scale_window_s = 0.;
  // Ground-vehicle motion. Independent of camera type, dataset and GNSS.
  bool vehicle_motion = false;
  bool vehicle_ground = false;  // Estimate camera height from tracked road features.
  std::optional<VehicleVelocity> vehicle_velocity;
  // Unset enables creation in live mapping when keyframe images are retained.
  std::optional<bool> cross_keyframe_landmarks;
  std::optional<bool> stereo_depth_filter;
  std::optional<bool> weak_depth_rescue;
  bool cross_keyframe_association = false;
  bool model_multiview = false;
  bool stereo_pitch_calibration = false;
  bool multiview_odometry = false;  // Causal history of metric image/IMU factors.
  bool async_history = false;
  ImuNoiseScale multiview_history_noise, multiview_refinement_noise;
  // Optional sparse-history model after rejecting a monocular accel seed.
  std::optional<ImuNoiseScale> multiview_weak_history_noise;
  // Residual gyroscope-to-IMU rotation in the causal metric history.
  double multiview_gyro_rotation_sigma_rad = 0.;
  double multiview_gyro_response_sigma = 0.;  // Zero disables batch calibration.
  double multiview_right_yaw_sigma_rad = 0.;  // Rectified right camera only.
  // Per-camera rotation about each optical centre. Zero keeps the raw rig fixed.
  double multiview_camera_rotation_sigma_rad = 0.;
  // Monocular VI scale/gravity acceptance: the projected acceleration
  // sensitivity (metres) must exceed both the floor and this multiple of the
  // acceleration residual. Relax for low-excitation sequences (e.g. TARS
  // worldcode) via the backend YAML.
  double mono_scale_excitation_floor = .04;
  double mono_scale_residual_factor = 3.;
};
struct BundleTiming {
  double build_ms = 0;
  double solve_ms = 0;
  double postprocess_ms = 0;
  bool solver_started = false;
};
struct StereoImages {
  cv::Mat left, right;
  double left_exposure_seconds = 0, right_exposure_seconds = 0;
  // Optional CV_8UC1 camera valid-area masks (255 = usable pixel), same size
  // as the images. Loaded from `mask0.png`/`mask1.png` (mav0) or the
  // `mask0`/`mask1` entries of stereo.yaml. Empty means the whole image is
  // usable.
  cv::Mat left_mask{}, right_mask{};
};
// Lazily builds stereo LK pyramids for one immutable pair of frame images.
class StereoLkPyramids {
 public:
  explicit StereoLkPyramids(const StereoImages& images) : images_(images) {}
  StereoLkPyramids(StereoImages&&) = delete;
  const StereoImages& images() const { return images_; }

 private:
  friend class RawStereoFrontend;
  friend class StereoFrontend;
  friend class RecentMapTracker;
  friend class FrameTracker;
  friend struct TemporalPyramids;

  void BuildLeftIfNeeded();
  void BuildIfNeeded();

  static const cv::Size kWindow;
  static constexpr int kMaxLevel = 4;
  const StereoImages& images_;
  std::vector<cv::Mat> left_, right_;
  // Engaged for motion-verified VI seeding. Use a temporal
  // check only when this exposure also has a measured reference image.
  // The immutable Mat headers share the existing image storage.
  struct SeedReference {
    CameraPose previous_from_current;
    cv::Mat previous, mask;
  };
  std::optional<SeedReference> seed_reference_;
};
struct StereoRigCalibration {
  CameraCalibration left, right;
  Eigen::Matrix4d body_from_left = Eigen::Matrix4d::Identity();
  Eigen::Matrix4d body_from_right = Eigen::Matrix4d::Identity();
  StereoImageMode image_mode = StereoImageMode::kRectified;
  bool monocular = false;
  std::filesystem::path mask_left{}, mask_right{};
  std::shared_ptr<const RollingShutterSpec> rolling_shutter = {};
};

// An indexed, read-only source. Loader calls can overlap between tracking and
// loop detection. Return the same raw measurement whenever an ID is reread.
class StereoSequence {
 public:
  using Loader = std::function<StereoImages(int)>;
  explicit StereoSequence(const std::filesystem::path& directory,
                          StereoImageMode mode = StereoImageMode::kRectified,
                          bool monocular = false);
  StereoSequence(const StereoRigCalibration& calibration,
                 std::vector<int64_t> timestamps, Loader loader);
  StereoImageMode imageMode() const { return image_mode_; }
  bool monocular() const { return physical_model_is_mono_; }
  const std::shared_ptr<const StereoModelContext>& model() const {
    return image_mode_ == StereoImageMode::kRawModel ? physical_model_
                                                     : rectified_model_;
  }
  StereoImages Read(int index) const;
  const std::vector<int64_t>& timestamps() const { return timestamps_; }
  const Camera& camera() const { return camera_; }
  const Matrix3& rectification() const { return rectification_; }
  const std::shared_ptr<const StereoModelContext>& physicalModel() const;
  // Unavailable (null) in raw mode: no virtual rectified camera is created.
  const std::shared_ptr<const StereoModelContext>& rectifiedModel() const;
  const ImageGeometry& leftGeometry() const;
  const ImageGeometry& rightGeometry() const;
  const Eigen::Matrix4d& body_from_camera() const { return body_from_camera_; }
  // Correct the right camera about the rectified baseline and regenerate
  // both image geometries before any observation is published.
  StereoSequence WithRightPitch(double radians) const;
  StereoSequence WithImageRateLimit(double hz) const;
  const auto& rollingShutterSpec() const { return rs_spec_; }
  StereoSequence WithRollingShutter(
      std::shared_ptr<const RollingShutterModel> correction) const;

 private:
  void Configure(const StereoRigCalibration& calibration);
  StereoImageMode image_mode_;
  bool physical_model_is_mono_ = false;
  std::vector<int64_t> timestamps_;
  Loader loader_;
  Camera camera_;
  Matrix3 rectification_;
  Eigen::Matrix4d body_from_camera_ = Eigen::Matrix4d::Identity();
  cv::Mat left_x_, left_y_, right_x_, right_y_;
  std::shared_ptr<const StereoModelContext> physical_model_, rectified_model_;
  std::shared_ptr<const ImageGeometry> left_geometry_, right_geometry_;
  std::filesystem::path mask_left_path_, mask_right_path_;
  cv::Mat left_mask_, right_mask_;
  std::shared_ptr<const RollingShutterSpec> rs_spec_;
  std::shared_ptr<const RollingShutterModel> rs_correction_;
};
using EurocReader = StereoSequence;

struct TemporalFlowResult;
class TemporalCorners;
struct TemporalPyramids;
class StereoFrontend {
 public:
  explicit StereoFrontend(
      const Camera& camera, bool photometric_stereo = false,
      FeatureParallelExecutor* parallel = nullptr,
      std::shared_ptr<const StereoModelContext> raw_context = {})
      : camera_(camera),
        raw_context_(std::move(raw_context)),
        photometric_stereo_(photometric_stereo),
        parallel_(parallel) {}
  std::vector<Observation> Track(const cv::Mat& previous,
                                 const cv::Mat& current,
                                 const std::vector<Observation>& features,
                                 double exposure_gain = 1,
                                 const std::vector<cv::Point2f>& predictions = {},
                                 TemporalFlowResult* candidate_flow = nullptr,
                                 TemporalPyramids* pyramids = nullptr,
                                 const cv::Mat& allowed_mask = {}) const;
  void MatchStereo(const StereoImages& images,
                   std::vector<Observation>& features,
                   bool refine = true) const;
  // verified is the same exposure's stereo result before left anchor
  // alignment. Never pass a previous frame or a projected disparity.
  void MatchStereo(StereoLkPyramids& stereo_flow,
                   std::vector<Observation>& features,
                   bool refine = true,
                   const std::vector<Observation>* verified = nullptr) const;
  std::vector<StereoSeed> PrepareSeeds(const StereoImages& images,
                                       const StereoFrame& frame,
                                       int target) const;
  std::vector<StereoSeed> PrepareSeeds(StereoLkPyramids& stereo_flow,
                                       const StereoFrame& frame,
                                       int target) const;
  const Camera& camera() const { return camera_; }
  // Frontend-owned candidate tracks (unmapped features). Tracked every frame;
  // handed to local mapping at keyframes for delayed triangulation.
  void TrackMonoCandidates(const StereoImages& previous,
                           const StereoImages& current,
                           const std::vector<Observation>& mapped,
                           OrbAppearanceChecks* appearance = nullptr,
                           std::vector<cv::Point2f>* drifted = nullptr,
                           int max_hamming = kDefaultTemporalOrbHamming,
                           const TemporalFlowResult* candidate_flow = nullptr);
  size_t RedetectDriftedCorners(const cv::Mat& image,
                               const std::vector<Observation>& mapped,
                               const std::vector<cv::Point2f>& drifted,
                               size_t candidate_limit,
                               const cv::Mat& allowed_mask = {});
  void RefillMonoCandidates(const cv::Mat& image,
                            const std::vector<Observation>& mapped,
                            int target,
                            const cv::Mat& allowed_mask = {});
  void RefillTemporalCandidates(const cv::Mat& image,
                                const std::vector<Observation>& mapped,
                                int capacity,
                                const TemporalCorners* prepared = nullptr,
                                const cv::Mat& allowed_mask = {},
                                bool spread_weak_corners = false,
                                bool balance_candidates = false);
  const std::vector<MonoCandidate>& monoCandidates() const {
    return mono_candidates_;
  }

 private:
  Camera camera_;
  std::shared_ptr<const StereoModelContext> raw_context_;
  bool photometric_stereo_ = false;
  FeatureParallelExecutor* parallel_ = nullptr;
  // Also holds replacement tracks awaiting stereo matching when enabled.
  std::vector<MonoCandidate> mono_candidates_;
  TemporalOrbAppearance mono_candidate_appearance_;
  uint64_t next_mono_candidate_ = 1;
};
struct PoseDiagnostics {
  int inputs = 0, ransac_inliers = 0, refined_inliers = 0;
};
class LocalMapSnapshot;
struct SnapshotRequirements;
class JointStereoOptimizer;
struct LocalBaStatistics;
class StereoOptimizer {
 public:
  explicit StereoOptimizer(
      Camera camera, std::shared_ptr<const StereoFactorFactory> factory = {},
      TrackingBudget budget = {});
  bool Track(StereoFrame& frame, const std::vector<Landmark>& points,
             PoseDiagnostics* diagnostics = nullptr) const;
  bool TrackWithSnapshot(StereoFrame& frame, const LocalMapSnapshot& snapshot,
                         PoseDiagnostics* diagnostics = nullptr,
                         bool refine_tracked_pose = false) const;
  bool TrackWithPointLookup(StereoFrame& frame,
                            const std::function<Vector3(int)>& point_lookup,
                            PoseDiagnostics* diagnostics = nullptr) const;
  // Uses the current validated pose as a seed and falls back to full tracking.
  bool RefineTrackedWithPointLookup(
      StereoFrame& frame, const std::function<Vector3(int)>& point_lookup,
      PoseDiagnostics* diagnostics = nullptr) const;
  // Returns true only when pose/point values or retained observations change.
  bool Bundle(std::vector<StereoFrame>& frames, std::vector<Landmark>& points,
              const std::vector<int>& keyframes, int window, int iterations,
              const std::function<void()>& checkpoint = {},
              BundleTiming* timing = nullptr,
              std::optional<std::chrono::steady_clock::time_point> deadline =
                  std::nullopt) const;

  bool BundleLocal(std::vector<StereoFrame>& frames,
                   std::vector<Landmark>& points,
                   const std::vector<int>& keyframes, int window,
                   int iterations, const LocalBaBudget& budget,
                   const JointStereoOptimizer* dense,
                   const std::function<void()>& checkpoint,
                   BundleTiming* timing, LocalBaStatistics* statistics) const;

 private:
  bool TrackUsingPointLookup(StereoFrame& frame,
                             const std::function<Landmark(int)>& point_lookup,
                             PoseDiagnostics* diagnostics,
                             bool refine_tracked_pose) const;
  bool TryRefineTrackedPose(StereoFrame& frame,
                            const std::vector<Landmark>& points,
                            PoseDiagnostics* diagnostics) const;
  Camera camera_;
  std::shared_ptr<const StereoFactorFactory> factory_;
  TrackingBudget budget_;
};
struct RelocalizerExportEntry {
  int frame_id = -1;
  cv::Mat descriptors;
  std::vector<int> point_ids;
};

class Relocalizer {
 public:
  explicit Relocalizer(bool rolling_shutter = false);
  void Remember(const cv::Mat& image, const StereoFrame& frame,
                bool append_observations = false);
  void RefreshPoses(const std::vector<StereoFrame>& frames);
  std::vector<CameraPose> PreparePoses(
      const std::vector<StereoFrame>& frames) const;
  void CommitPoses(std::vector<CameraPose>& poses) noexcept;
  bool Recover(const cv::Mat& image, StereoFrame& frame,
               const std::vector<Landmark>& points,
               const StereoOptimizer& optimizer,
               const std::function<void(StereoFrame&)>& prepare = {}) const;
  bool RecoverWithPointLookup(
      const cv::Mat& image, StereoFrame& frame,
      const std::function<Vector3(int)>& point_lookup,
      const StereoOptimizer& optimizer,
      const std::function<void(StereoFrame&)>& prepare) const;
  SnapshotRequirements Requirements(size_t max_entries,
                                    size_t max_observations,
                                    size_t max_points =
                                        std::numeric_limits<size_t>::max()) const;
  bool Recover(const cv::Mat& image, StereoFrame& frame,
               const LocalMapSnapshot& snapshot,
               const StereoOptimizer& optimizer,
               const std::function<void(StereoFrame&)>& prepare,
               size_t max_entries, FeatureParallelExecutor* parallel = nullptr,
               const cv::Mat& mask = {}) const;
  void ImportEntry(int frame_id, const CameraPose& pose,
                   const cv::Mat& descriptors,
                   const std::vector<int>& point_ids);
  size_t ResidentBytes() const;
  std::vector<RelocalizerExportEntry> ExportEntries() const;

 private:
  friend struct RelocalizerTestPeer;
  const int minimum_matches_;
  bool RecoverWithTracker(
      const cv::Mat& image, StereoFrame& frame,
      const std::function<bool(StereoFrame&)>& track,
      const std::function<void(StereoFrame&)>& prepare) const;
  struct Entry {
    int frame_id = -1;
    CameraPose pose;
    cv::Mat descriptors;
    std::vector<int> point_ids;
  };
  cv::Ptr<cv::ORB> orb_;
  std::vector<Entry> entries_;
};
int RunEuroc(int argc, char** argv);
}  // namespace keyframe
#endif
