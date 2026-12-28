#ifndef TIGER_VSLAM_RUNTIME_DATA_H_
#define TIGER_VSLAM_RUNTIME_DATA_H_

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

#include "tiger_vslam/feature_history.h"
#include "tiger_vslam/prior_map.h"

namespace keyframe {
struct TrajectoryErrorSummary {
  std::optional<double> ate_cm, translation_cm, rotation_deg;
};
struct FinalLoopComparison {
  FinalLoopStatus status = FinalLoopStatus::kPending;
  TrajectoryErrorSummary before, after;
};
struct RuntimePose {
  int64_t timestamp = 0;
  CameraPose pose;
  bool keyframe = false;
  int frame = -1;
};
struct RuntimeBaseline {
  std::vector<RuntimePose> trajectory;
  FinalMapTransform transform;
};
// Copy only poses while the backend owns the drained map.
RuntimeBaseline CaptureRuntimeBaseline(const std::vector<StereoFrame>& frames,
                                       const Matrix3& rectification,
                                       const FinalMapTransform& transform);
struct RuntimeMotion {
  bool pose_valid = false, interval_valid = false;
  Vector3 position = Vector3::Zero(), rpy_degrees = Vector3::Zero();
  double path_m = 0, displacement_m = 0, rotation_degrees = 0;
  double speed_mps = 0;
};
// Physical cam0 in the estimated map. The interval uses image timestamps.
RuntimeMotion SummarizeMotion(const std::vector<RuntimePose>& trajectory);
// Read-only data association derived from shared map points. Frame IDs refer to
// StereoFrame::id so the view can resolve positions from the displayed
// trajectory. Current edges start at the newest frame and end at a keyframe.
struct RuntimeAssociationEdge {
  int from = -1;
  int to = -1;
  int shared = 0;
};
struct RuntimeAssociations {
  std::vector<RuntimeAssociationEdge> keyframe_edges;
  std::vector<RuntimeAssociationEdge> current_edges;
  int keyframe_nodes = 0;
  int current_links = 0;
  int max_shared = 0;
};
RuntimeAssociations BuildRuntimeAssociations(
    const std::vector<StereoFrame>& frames, const std::vector<int>& keyframes,
    size_t max_keyframes = 200, size_t max_edges = 2500,
    size_t max_shared_per_point = 12, size_t max_edges_per_node = 6);
// Latest verified loop with the two left images and their inlier pixel pairs.
struct RuntimeLoopMatch {
  int reference = -1, current = -1;
  cv::Mat reference_image, current_image;
  std::vector<LoopMatchPixel> matches;
  bool valid = false;
};
struct PlotSample {
  double seconds = 0, value = 0;
};
struct RuntimeMetrics {
  double translation_cm = 0, rotation_deg = 0, ate_cm = 0;
  int covered = 0, pairs = 0;
  bool ate_valid = false;
  std::vector<Vector3> truth;  // Aligned into the estimated map; display only.
  std::vector<size_t> truth_segment_starts;
  std::vector<PlotSample> translation_errors, rotation_errors;
  std::vector<PlotSample> translation_rmse, rotation_rmse, ate;
  std::string truth_status;
};
enum class LandmarkObservationRole { kMapOnly, kCurrentMono, kCurrentStereo };
struct RuntimeLandmark {
  Vector3 position;
  std::optional<LandmarkState> state;
  LandmarkObservationRole role;
  std::optional<Vector3> enu = std::nullopt;
};
struct RuntimeGlobalPoint {
  int frame = -1;
  Vector3 position = Vector3::Zero();
  bool coasting = false;
  CameraPose enu_from_odom;
};
struct RuntimePriorPoint {
  int frame;
  uint64_t epoch;
  Vector3 position;
  bool coasting;
};
struct RuntimeReceiverQuality {
  int satellites = 0;
  double position_accuracy_m = 0.;
  int navigation_status = 0, position_mode = 0;
};
struct RuntimeGnssInput {
  GnssEpoch epoch;
  int64_t image_timestamp_ns = 0;
  double coast_after_s = 0.;
  bool has_position = false;
  std::optional<RuntimeReceiverQuality> quality;
};
struct RuntimeGnssPoint {
  int64_t timestamp_ns;
  Vector3 position;
  bool segment_start;
};
struct RuntimeSnapshot {
  int generation = 0, frame = -1, total = 0, input_total = 0, keyframes = 0,
      landmarks = 0;
  int observations = 0, stereo_matches = 0, new_points = 0, tracked = 0;
  PoseDiagnostics pose;
  TrackingState tracking_state = TrackingState::kLost;
  TrackingQuality tracking_quality;
  bool relocalized = false;
  std::string tracking_reason;
  RuntimeAssociations associations;
  int stage_progress = 0, stage_total = 0;
  int64_t timestamp = 0;
  double seconds = 0, frame_ms = 0, compute_fps = 0;
  std::string phase = "ready", tracking_status;
  bool final = false, relative_scale = false;
  StereoImages images;
  std::vector<RuntimeFeature> features;
  std::vector<RuntimePose> trajectory, before_refinement;
  FinalMapTransform final_map_transform;
  std::vector<std::pair<int, int>> loop_edges;
  MappingCorrection correction;
  std::optional<RuntimeBackendDiagnostics> backend;
  // Retained as the last online sample after final batch refinement.
  std::optional<OnlinePoseSample> online_pose = std::nullopt;
  bool live_vi_map = false;
  std::optional<GlobalPose> global_pose = std::nullopt;
  std::shared_ptr<const std::vector<RuntimeGlobalPoint>> global_track;
  std::optional<CameraPose> scene_from_prior;
  std::vector<RuntimePriorPoint> prior_track;
  std::shared_ptr<const RuntimeGnssInput> gnss_input;
  std::shared_ptr<const std::vector<RuntimeGnssPoint>> gnss_track;
  CameraPose body_from_cam0{};
  std::optional<CameraPose> cam0_from_cam1;
  bool rig_calibrated = false;
  double map_meters_per_unit = 1.;
  LoopEvent latest_loop;
  int accepted_loops = 0;
  std::vector<LoopEvent> loop_history;
  RuntimeLoopMatch loop_match;
  std::vector<RuntimeLandmark> map;
  FinalLoopComparison final_loop_comparison;
  RuntimeMetrics metrics;
  // Independent of the map snapshot and terminal trajectory.
  std::shared_ptr<const RuntimeMetrics> online_metrics;
  std::shared_ptr<const RuntimeMetrics> vi_global_metrics;
  std::shared_ptr<const RuntimeMetrics> global_metrics;
  RuntimeMotion motion;
  std::vector<PlotSample> frame_times, inlier_rates;
  StereoImageMode image_mode = StereoImageMode::kRectified;
  // Delivery timestamps are on the host steady clock, never the sensor clock.
  std::chrono::steady_clock::time_point display_posted{}, display_started{}, display_ready{};
  double display_sample_ms = 0.;
};
class RuntimeEvaluator;
class RuntimeRecorder {
 public:
  explicit RuntimeRecorder(const std::filesystem::path& dataset,
                           bool scale_align = false,
                           const std::filesystem::path& rtk = {});
  ~RuntimeRecorder();
  void Start(const EurocReader& reader, int count);
  // VI image-time publications survive coalescing of intermediate images.
  void RecordOdometry(int64_t stamp, const CameraPose& odom_from_body,
                      int frame = -1,
                      const std::optional<GlobalPose>& global = {},
                      const std::optional<CameraPose>& body_from_cam0 = {},
                      double map_meters_per_unit = 1.,
                      const std::shared_ptr<const ViMapUpdate>& vi_map = {},
                      const std::shared_ptr<const PriorMapPose>& prior = {});
  void RecordGnssInput(GnssEpoch epoch, const GnssSettings& settings);
  void OpenReceiverLog(const std::filesystem::path& path);
  std::shared_ptr<RuntimeSnapshot> Frame(DisplayFrame frame);
  std::shared_ptr<RuntimeSnapshot> Frame(
      const StereoImages& images, const std::vector<StereoFrame>& frames,
      const std::vector<Landmark>& points, const std::vector<int>& keyframes,
      const FrameDiagnostics& diagnostics,
      const std::vector<LandmarkDisplaySample>& display = {});
  std::shared_ptr<RuntimeSnapshot> Finish(
      const std::vector<StereoFrame>& frames,
      const std::vector<Landmark>& points, const std::vector<int>& keyframes,
      const std::vector<LandmarkDisplaySample>& display = {},
      RuntimeBaseline baseline = {});
  void RecordFinalLoopComparison(FinalLoopStatus status,
                                 const std::vector<StereoFrame>& before,
                                 const std::vector<StereoFrame>& after);
  std::shared_ptr<RuntimeSnapshot> Loop(const LoopEvent& event);

 private:
  std::shared_ptr<RuntimeSnapshot> BuildFrame(
      const StereoImages& images, const std::vector<StereoFrame>& frames,
      const std::vector<Landmark>& points, const std::vector<int>& keyframes,
      const FrameDiagnostics& diagnostics,
      const std::vector<LandmarkDisplaySample>& display, bool refresh_metrics);
  void Geometry(RuntimeSnapshot& snapshot,
                const std::vector<StereoFrame>& frames,
                const std::vector<Landmark>& points,
                const std::vector<int>& keyframes,
                const std::vector<LandmarkDisplaySample>& display,
                bool refresh_metrics = true);
  void ApplyViMap(RuntimeSnapshot& snapshot,
                  const std::vector<LandmarkDisplaySample>& display);
  RuntimeMetrics EvaluateRtk(const std::vector<RuntimePose>& poses, bool camera,
                             bool terminal = false) const;
  std::unique_ptr<RuntimeEvaluator> evaluator_;
  bool scale_align_ = false;
  FeatureHistory history_;
  Matrix3 rectification_ = Matrix3::Identity();
  std::optional<CameraPose> body_from_cam0_, cam0_from_cam1_;
  StereoImageMode image_mode_ = StereoImageMode::kRectified;
  int total_ = 0, input_total_ = 0;
  int64_t first_ = 0;
  double compute_ms_ = 0;
  std::vector<PlotSample> frame_times_, inlier_rates_;
  std::vector<PlotSample> ate_history_, online_ate_history_;
  std::vector<RuntimePose> online_;
  ViMapTrack vi_map_;
  std::vector<CameraPose> vi_rigs_;
  std::vector<int64_t> vi_sensor_times_;
  double vi_metres_per_unit_ = 1.;
  std::vector<RuntimePose> vi_global_;
  std::vector<PlotSample> vi_global_ate_;
  std::vector<RuntimePose> global_;
  struct GlobalCamera {
    CameraPose enu_from_working;
    double meters_per_unit;
  };
  std::vector<GlobalCamera> global_cameras_;
  std::vector<PlotSample> global_ate_history_;
  std::vector<RuntimeGlobalPoint> global_track_;
  std::optional<CameraPose> scene_from_prior_;
  std::vector<RuntimePriorPoint> prior_track_;
  std::shared_ptr<const RuntimeGnssInput> gnss_input_;
  struct ReceiverLog;
  std::unique_ptr<ReceiverLog> receiver_log_;
  std::vector<RuntimeGnssPoint> pending_gnss_ecef_;
  std::shared_ptr<const std::vector<RuntimeGnssPoint>> gnss_track_;
  std::vector<std::pair<int, int>> loop_edges_;
  LoopEvent latest_loop_;
  std::vector<LoopEvent> loop_history_;
  int accepted_loops_ = 0;
  const EurocReader* reader_ = nullptr;
  RuntimeLoopMatch loop_match_;
  FinalLoopComparison final_loop_comparison_;
  std::vector<RuntimePose> before_final_loop_;
  std::shared_ptr<const DisplayMapSample> evaluated_map_;
  std::shared_ptr<RuntimeSnapshot> last_;
};
}  // namespace keyframe
#endif
