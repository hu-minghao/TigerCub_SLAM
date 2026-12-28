#include "tiger_vslam/online_vislam.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <unordered_set>

#include "../frontend/vi_translation_recovery.h"
#include "vislam_rest_start.h"
#include "vislam_ground_flow.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/imu_odometry.h"
#include "tiger_vslam/imu_playback.h"
#include "tiger_vslam/metric_loop.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/landmark_quality.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/online_odometry.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_graph_correction.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/vislam_calibration.h"
#include "vislam_bootstrap.h"
#include "vislam_history.h"
#include "vislam_gnss.h"
#include "vislam_load.h"
#include "vislam_motion_scale.h"
#include "vislam_refit.h"
#include "vislam_rig.h"
#include "vislam_tracking.h"

namespace keyframe {
using inertial::State;
namespace {
constexpr int64_t kMaxBlindNs = 500000000;
using inertial::kRestartVelocityNs;
using inertial::kMaxRejectedNs;
using inertial::kMonoAccelSigma;

CameraPose Scaled(CameraPose pose, double scale) {
  pose.translation *= scale;
  return pose;
}

State BodyState(const CameraPose& camera_from_local,
                const CameraPose& body_from_camera) {
  const auto pose = Inverse(Compose(body_from_camera, camera_from_local));
  State s;
  s.SetPose(pose.rotation, pose.translation);
  return s;
}

CameraPose CameraFromLocal(const State& s, const CameraPose& body_from_camera) {
  return Inverse(Compose({s.Rotation(), s.Position()}, body_from_camera));
}

}  // namespace

struct OnlineVislam::Impl {
  static constexpr int kMinRefitIntervals = 160;
  struct Input {
    struct Point {
      Vector3 position;
      float depth_information = 1.f;
      bool external = false, single = false, two_view = false;
    };
    LocalMapToken token;
    std::optional<double> metric_scale;
    double scale_update = 1.;
    bool road_refit = false;
    std::optional<double> entry_speed;
    Vector3 scale_pivot = Vector3::Zero();
    std::unordered_map<int, StereoFrame> frames;
    std::unordered_map<int, Point> points;
    std::vector<StereoFrame> fixed;
    std::unordered_set<int> anchors;
    std::vector<std::pair<int, CameraPose>> solved_poses;
    std::vector<VislamPointUpdate> solved_points;
    inertial::RelativeMotionReport relative;
    CameraPose from_body_to_reference;
    const StereoFrame& Latest() const {
      return frames.at(token.reference_frame);
    }
    bool HasMatureSupport(size_t minimum) const {
      size_t count = 0;
      for (const auto& obs : Latest().observations) {
        const auto it = points.find(obs.point);
        if (it != points.end() && !it->second.single && !it->second.two_view &&
            ++count >= minimum)
          return true;
      }
      return count >= minimum;
    }

    void ScaleActive(double ratio) {
      const auto scale_pose = [&](StereoFrame& f) {
        const Vector3 center =
            scale_pivot + ratio * (f.pose.Center() - scale_pivot);
        f.pose.translation = -f.pose.rotation * center;
      };
      for (auto& [id, f] : frames) scale_pose(f);
      for (auto& f : fixed) scale_pose(f);
      for (auto& [id, point] : points)
        point.position = scale_pivot + ratio * (point.position - scale_pivot);
    }
    Vector3 AnchorMap(const LocalMapReadView& map) {
      // The VI trial pivoted about the last publication for continuous
      // odometry. The visual map must instead join at its oldest live
      // camera. Translate only this transaction, never the archived map.
      const auto& oldest = solved_poses.front();
      const Vector3 shift =
          map.frames.at(oldest.first).pose.Center() - oldest.second.Center();
      std::map<int, CameraPose> poses;
      for (auto& [id, pose] : solved_poses) {
        pose.translation -= pose.rotation * shift;
        poses.emplace(id, pose);
        frames.at(id).pose = pose;
      }
      for (auto& point : solved_points) point.position += shift;
      // Ordinary frames already outside the VI window follow their
      // keyframe. Their old relative translation has the old depth scale.
      for (int id = oldest.first + 1; id < token.reference_frame; ++id) {
        const auto& frame = map.frames.at(id);
        if (frame.keyframe || poses.count(id)) continue;
        const auto anchor = poses.find(frame.anchor);
        if (anchor != poses.end())
          poses.emplace(id, Compose(Scaled(frame.from_anchor, scale_update),
                                    anchor->second));
      }
      solved_poses.assign(poses.begin(), poses.end());
      return shift;
    }
  };
  enum class Phase { kIdle, kPrepared, kSolved, kCommitted };
  Phase phase = Phase::kIdle;
  Input input;
  std::shared_ptr<const GnssJointInput> receiver;
  GnssJointFit receiver_fit;
  int gnss_added = 0;
  inertial::GnssScaleGate gnss_scale;
  struct VehicleScale { double ratio; bool road; };
  std::optional<VehicleScale> pending_vehicle_scale;
  double applied_scale = 1.;
  double applied_imu_scale = 1.;
  double applied_road_scale = 1.;
  double gnss_hold_s = 0.;
  ImuData imu;
  std::shared_ptr<const StereoFactorFactory> factory;
  StereoConfig config;
  PreintegrationMethod method;
  inertial::Calibration calibration;
  std::optional<inertial::RigState> committed_rig;
  inertial::RigSchedule schedule;
  int rig_revision = 0;
  bool rig_retry = false;
  std::optional<inertial::BatchSeed> batch_seed;
  std::vector<StereoFrame> startup;
  std::deque<StereoFrame> history;
  std::ofstream log, odometry, relative_log, alignment_log;
  ImuOdometryCallback callback;
  ImuOdometry propagator;
  std::unique_ptr<inertial::MetricHistory> metric_history;
  std::unique_ptr<MetricLoopSession> loops;
  std::ofstream raw_odometry, alternative_odometry;
  CameraPose LoopCorrection() const {
    return loops ? loops->Correction() : CameraPose{};
  }
  inertial::VisualFallback visual_fallback;
  inertial::VehicleGapScale gap_scale;
  std::ofstream gap_log;
  bool TransferGapScale() const {
    return config.vehicle_motion && config.monocular && config.gnss_mode == GnssMode::kOff;
  }
  std::optional<CameraPose> metric_body;
  int64_t metric_time = 0;
  // The same installed, bias-independent rotation is used for all live
  // intervals, optical-flow prediction, recovery and the output propagator.
  Matrix3 GyroResponse() const {
    return metric_history ? metric_history->GyroResponse() : Matrix3::Identity();
  }
  const State& OutputAnchor(const State& fallback) const {
    if (metric_history && metric_history->Anchor())
      return *metric_history->Anchor();
    return fallback;
  }
  void UpdateHistory(const Input& map, const StereoFrame& frame, const State& state,
                     bool stationary, bool bootstrap,
                     const std::function<void()>& checkpoint) {
    if (!metric_history && !loops) return;
    const auto lookup = [&](int id) {
      const auto& p = map.points.at(id);
      return Landmark{local_from_map.Transform(calibration.scale * p.position),
                      p.depth_information};
    };
    const auto* prediction =
        metric_body && frame.timestamp == metric_time ? &*metric_body : nullptr;
    if (metric_history) {
      metric_history->Observe(frame, state, calibration, lookup, stationary,
                              bootstrap, checkpoint, prediction, map.entry_speed);
      const State& output = OutputAnchor(state);
      metric_body = CameraPose{output.Rotation(), output.Position()};
      metric_time = frame.timestamp;
    }
    if (loops && (!bootstrap || config.vehicle_motion)) {
      const auto& output = bootstrap ? state : OutputAnchor(state);
      const auto camera = CameraFromLocal(state, body_from_camera);
      const bool revised = metric_history && !bootstrap;
      const double scale = revised ? metric_history->DepthScale() : 1.;
      loops->Observe(frame, {output.Rotation(), output.Position()},
                     body_from_camera, [&](int id) -> MetricLoopPoints {
        return {scale * camera.Transform(lookup(id).position),
                revised ? metric_history->CameraPoint(id) : std::nullopt};
      }, revised ? &metric_history->Refits() : nullptr, bootstrap);
    }
  }
  OdometryFrame output_frame;
  int64_t last_camera_ns = 0;
  std::optional<CameraPose> rebase;
  bool catch_up = false;
  bool realtime_fisheye = false;
  inertial::MonoAlignmentGate mono_alignment, recent_alignment, short_alignment;
  std::optional<inertial::MonoRestStart> rest_start;
  std::optional<inertial::GroundFlow> ground_flow;
  std::ofstream flow_log;
  inertial::MonoAlignmentGate rest_alignment, recent_rest_alignment;
  inertial::FisheyeLoad load;
  std::optional<CameraPose> short_prediction;
  bool translation_recovered = false;
  size_t history_tracks = 0;
  inertial::TrackingFit tracking;
  std::unordered_set<int> anchors;
  std::unique_ptr<ImuPlayback> playback;
  uint64_t segment = 0;
  bool velocity_ready = false;
  bool bridging = false;
  bool BridgeCovered(bool check_motion = false);
  bool recovering = false;
  bool camera_gap = false;
  int last_gap_frame = -1;
  inertial::MotionScaleGate scale_gate;
  // Private change of coordinates for the fixed pixel hosts. The archived
  // map and its published poses stay untouched. Store the displacement in
  // each camera so a rigid map update also transports this correction.
  std::unordered_map<int, Vector3> boundary_offsets;
  std::optional<inertial::MovingBiasSeed> moving_bias;
  bool imu_gap = false;
  std::optional<int64_t> last_scale_check;
  bool bridge_rebuild = false;
  bool same_visual_map = false;
  bool bridge_output = false;
  int rejections = 0;
  bool weak_rejection = false;
  bool low_support = false;
  struct GateEvidence {
    ViVisualSupport tracks;
    double displacement = 0., angle = 0.;
    int cells = 0;
    bool motion_consistent = false, rescued = false, spread = false;
  } gate_evidence;
  std::unordered_set<int> rejected_tracks;
  size_t retry_checked = 0, retry_removed = 0;
  bool retry_reanchored = false;
  std::optional<int64_t> local_joint_ns;
  bool coast_after_rejection = false;
  int64_t RejectionLimit() const {
    // Two exposures on the low-rate rig are about 207 ms apart.
    return config.mono_scale_window_s > 0. ? 220000000 : kMaxRejectedNs;
  }
  int64_t anchor_ns = 0, bias_epoch_ns = 0;
  int64_t PredictionEnd(int64_t camera_ns) const {
    if (bridge_rebuild && metric_history && metric_history->LastOutput())
      return std::min(camera_ns, *metric_history->LastOutput() + kMaxBlindNs);
    if (!initial_alignment || !velocity_ready || window.frames.empty())
      return camera_ns;
    return std::min(camera_ns, anchor_ns + kMaxBlindNs);
  }
  struct Restart {
    inertial::BiasMatrix covariance;
    int64_t bias_ns = 0;
    std::optional<Vector3> velocity;
    double speed_sigma = 0;
    inertial::BiasMatrix CovarianceAt(int64_t stamp, const ImuNoise& noise) const {
      const double dt = (stamp - bias_ns) * 1.e-9;
      auto diffused = covariance;
      diffused.diagonal().head<3>().array() += dt * noise.gyro_walk * noise.gyro_walk;
      diffused.diagonal().tail<3>().array() +=
          dt * noise.acceleration_walk * noise.acceleration_walk;
      return diffused;
    }
  };
  std::optional<Restart> restart;
  std::string_view gate = "ok";
  int refinement_start = -1;
  bool short_bootstrap = false;
  int refined_at = -1;
  int pending_scale_frame = -1;
  double pending_scale = 0.;
  Vector3 pending_accel_bias = Vector3::Zero();
  int released_keyframe = -1;
  CameraPose body_from_camera, local_from_map;
  std::optional<CameraPose> initial_alignment;
  inertial::VislamWindow window;
  inertial::WindowCadence cadence;
  inertial::GyroHistory gyro_history;
  bool gyro_restored = false;
  bool joint_retry = false;
  bool MetricMonocular() const {
    return config.monocular && (config.gnss_joint_viba || config.vehicle_motion);
  }
  bool CheckVehicleScale() const {
    return config.mono_scale_window_s > 0. && (!metric_history || config.vehicle_motion);
  }
  bool RecentReceiver() const {
    return window.gnss &&
           (timestamp - window.gnss->through_ns) * 1.e-9 <= gnss_hold_s;
  }
  bool ReleaseDepth() const {
    // With too few inertial states, or while coasting without a receiver,
    // freely rescaling every monocular point leaves little metric support.
    return MetricMonocular() && window.frames.size() >= 6 && RecentReceiver();
  }
  const char* SolveCurrent(bool joint, double budget_ms,
                           const std::function<void()>& checkpoint);
  std::vector<ImuSample> samples;
  inertial::ImuEdgeCache prediction;
  size_t promoted_points = 0;
  uint64_t observation_hash = 0;
  std::vector<uint64_t> anchor_groups, mature_groups;
  size_t anchor_current_pixels = 0, mature_current_pixels = 0;
  inertial::VislamWindow::SolveStats solve_stats;
  int64_t timestamp = 0;
  size_t optimized_points = 0, pixel_factors = 0;
  size_t fixed_pixels = 0, rejected_pixels = 0;
  size_t held_out = 0, blocked_points = 0;
  double tilt_check = 0, bias_check = 0;

  Impl(const std::filesystem::path& dataset,
       const std::filesystem::path& output,
       std::shared_ptr<const StereoFactorFactory> factors,
       const StereoConfig& settings, ImuOdometryCallback publish,
       const StereoSequence* reader)
      : imu(dataset),
        factory(std::move(factors)),
        config(settings),
        method(*settings.online_vislam),
        log(output / "vislam.csv"),
        odometry(output / "imu_odometry.csv"),
        callback(std::move(publish)) {
    imu.ScaleNoise(config);
    if (config.mono_stationary_start && config.vehicle_ground) {
      flow_log.open(output / "ground_motion.csv");
      if (!flow_log) throw std::runtime_error("Cannot write ground flow diagnostics");
      flow_log << "frame,timestamp_ns,support,scatter_per_s,height_m,velocity_valid,"
                  "vx_body_mps,vy_body_mps,sigma_mps,batch_height_m\n" << std::setprecision(12);
    }
    if (reader && ResolveLoopModel(config) != LoopModel::kOff) {
      loops = std::make_unique<MetricLoopSession>(*reader, config, output);
      if (settings.record_online_odometry) {
        auto open = [&](std::ofstream& stream, const char* file) {
          stream.open(output / file);
          if (!stream) throw std::runtime_error("Cannot write loop comparison poses");
          stream << "timestamp_ns,odom_from_body_tx,odom_from_body_ty,"
                    "odom_from_body_tz,odom_from_body_qx,odom_from_body_qy,"
                    "odom_from_body_qz,odom_from_body_qw\n" << std::setprecision(16);
        };
        open(raw_odometry, "metric_loop_raw.csv");
        if (settings.compare_loop_models)
          open(alternative_odometry, "metric_loop_alternative.csv");
      }
    }
    if (settings.multiview_odometry) {
      if (!reader) throw std::invalid_argument("Multiview odometry needs a sequence");
      metric_history = std::make_unique<inertial::MetricHistory>(
          *reader, imu, config, output);
      if (TransferGapScale() && settings.record_online_odometry) {
        gap_log.open(output / "visual_gap.csv");
        if (!gap_log) throw std::runtime_error("Cannot write visual gap diagnostics");
        gap_log << "timestamp_ns,tracked,increment_scale\n" << std::setprecision(12);
      }
      if (config.monocular) {
        alignment_log.open(output / "mono_alignment.csv");
        if (!alignment_log)
          throw std::runtime_error("Cannot write monocular alignment diagnostics");
        alignment_log
            << "frame,timestamp_ns,first_frame,poses,candidate_scale,residual_m,"
               "excitation_m,required_m,gravity_norm,accel_bias_norm,accel_rank,"
               "scale_observable,consistent,window\n"
            << std::setprecision(16);
      }
    }
    const auto& cameras = factory->geometry()->workingModel()->rig();
    realtime_fisheye = !config.monocular && config.realtime_priority.value_or(false) &&
        config.image_mode == StereoImageMode::kRawModel &&
        (cameras.left().calibration().projection == CameraProjection::kKannalaBrandt4 ||
         cameras.right().calibration().projection == CameraProjection::kKannalaBrandt4);
    odometry
        << "timestamp_ns,segment,last_update_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,"
           "go_tx,go_ty,go_tz,go_qx,go_qy,go_qz,go_qw,published_steady_ns,vbx,vby,vbz,"
           "inertial_only,scheduled_steady_ns,received_steady_ns,record_steady_ns\n"
        << std::setprecision(16);
    if (!odometry) throw std::runtime_error("Cannot open IMU odometry");
    if (config.vi_relative_covariance) {
      relative_log.open(output / "vi_relative_covariance.csv");
      if (!relative_log) throw std::runtime_error("Cannot open relative covariance log");
      relative_log << "segment,from_id,to_id,from_ns,to_ns,offset_ns,"
                      "tx,ty,tz,qx,qy,qz,qw,valid,translation_rms_m,rotation_rms_rad";
      for (int r = 0; r < 6; ++r)
        for (int c = r; c < 6; ++c) relative_log << ",p" << r << c;
      relative_log << '\n' << std::setprecision(16);
    }
    log << std::setprecision(16);
    const auto& extrinsic = factory->geometry()->workingModel()->bodyFromLeft();
    body_from_camera = {extrinsic.topLeftCorner<3, 3>(),
                        extrinsic.topRightCorner<3, 1>()};
    // Rounded calibration entries must not inject scale/shear into the
    // composition of many relative poses in the asynchronous pose graph.
    body_from_camera.rotation = Eigen::Quaterniond(body_from_camera.rotation)
                                    .normalized()
                                    .toRotationMatrix();
    calibration.body_from_camera = body_from_camera;
    calibration.offset_ns = std::llround(config.camera_imu_offset_s * 1e9);
    log << "timestamp_ns,status,states,has_prior,bgx,bgy,bgz,bax,bay,baz,gx,gy,"
           "gz,zupt,offset_ns,offset_active,rotation_active,translation_active,"
           "accel_active,"
           "tbc_x,tbc_y,tbc_z,qbc_x,qbc_y,qbc_z,qbc_w,metric_scale,scale_"
           "active,keyframes,ordinary,optimized_points,pixel_factors,dropped_"
           "id,"
           "protected_id,prior_states,expired_id,partner_id,shared_points,"
           "parallax_rad,"
           "refined_at,released_keyframe,pose_only,nav_dims,fixed_pixels,"
           "rejected_pixels,weak_axes,tilt_check_rad,bias_check,held_out,"
           "blocked_points,map_revision,geometry_generation,observation_hash,"
           "deferred_pixels,imu_reused,imu_integrated,solver_steps,warm,"
           "early_stop,polished,timed_out,latest_only,joint_retry,catch_up,"
           "ceres_ms,"
           "linear_ms,"
           "marginalization_ms,calibration_revision,calibration_frozen,"
           "calibration_retry,calibration_dims,gate,rejections,restart_prior,"
           "frame_ids,"
           "promoted_points,translation_recovered,gyro_restored,pose_prior,"
           "ba_anchors,tracking_anchors,recovery_pending,bridging,history_"
           "tracks,"
           "checked_tracks,inlier_tracks,remaining_tracks,innovation_m,"
           "innovation_rad,"
           "mature_cells,motion_consistent,consensus_rescue,two_view,two_view_"
           "inliers,mature,mature_inliers,"
           "retry_checked,retry_removed,retry_reanchored,"
           "gnss_added,gnss_live,gnss_retired,gnss_scale_ratio,gnss_scale_"
           "sigma,"
           "gnss_scale_applied,imu_scale_applied,vehicle_velocity_factors,road_scale_applied";
    if (config.MonoMapMatching()) log << ",anchor_current_pixels,mature_current_pixels";
    log << '\n';
    if (!log) throw std::runtime_error("Cannot write VISLAM diagnostics");
  }
  void Record(const char* status, const LocalMapToken& token) {
    log << timestamp << ',' << status << ',' << window.frames.size() << ','
        << bool(window.prior);
    const inertial::Bias bias =
        window.frames.empty() ? inertial::Bias::Zero().eval()
                              : window.frames.back().state.BiasValues().eval();
    for (double v :
         {bias[0], bias[1], bias[2], bias[3], bias[4], bias[5], 0., 0., config.gravity_magnitude})
      log << ',' << v;
    log << ',' << (!bridging && !window.frames.empty() && window.frames.back().stationary)
        << ',' << calibration.offset_ns << ',' << calibration.offset_observable
        << ',' << calibration.rotation_observable << ','
        << calibration.translation_observable << ','
        << calibration.acceleration_observable;
    const Eigen::Quaterniond q(body_from_camera.rotation);
    const auto& t = body_from_camera.translation;
    log << ',' << t.x() << ',' << t.y() << ',' << t.z() << ',' << q.x() << ','
        << q.y() << ',' << q.z() << ',' << q.w() << ',' << calibration.scale
        << ',' << calibration.scale_observable;
    size_t keys = 0;
    for (const auto& f : window.frames) keys += f.keyframe;
    log << ',' << keys << ',' << window.frames.size() - keys << ','
        << optimized_points << ',' << pixel_factors << ',' << window.dropped_id
        << ',' << window.protected_id << ','
        << (window.prior ? window.prior->ids.size() : 0) << ','
        << window.expired_id << ',' << window.partner_id << ','
        << window.shared_points << ',' << window.median_parallax << ','
        << refined_at << ',' << released_keyframe << ','
        << window.PoseOnlyCount() << ','
        << 15 * window.frames.size() - 9 * window.PoseOnlyCount() << ','
        << fixed_pixels << ',' << rejected_pixels << ',' << window.weak_axes
        << ',' << tilt_check << ',' << bias_check << ',' << held_out << ','
        << blocked_points << ',' << token.revision << ','
        << token.geometry_generation << ',' << observation_hash << ','
        << "0," << solve_stats.reused << ','
        << solve_stats.integrated << ',' << solve_stats.steps << ','
        << solve_stats.warm << ',' << solve_stats.early_stop << ','
        << solve_stats.polished << ',' << solve_stats.timed_out << ','
        << solve_stats.latest_only << ',' << joint_retry << ',' << catch_up << ','
        << solve_stats.ceres_ms << ',' << solve_stats.linear_ms << ','
        << solve_stats.marginalization_ms << ',' << rig_revision << ','
        << schedule.frozen() << ',' << rig_retry << ',' << (window.rig ? 7 : 0)
        << ',' << gate << ',' << rejections << ',' << bool(window.restart_covariance && !window.prior)
        << ',';
    for (const auto& f : window.frames)
      log << (f.keyframe ? 'K' : 'F') << f.id << ' ';
    log << ',' << promoted_points << ',' << translation_recovered << ','
        << gyro_restored << ',' << tracking.used << ',' << anchors.size() << ','
        << tracking.anchors << ',' << recovering << ',' << bridging << ','
        << history_tracks << ',' << gate_evidence.tracks.checked << ','
        << gate_evidence.tracks.inliers << ',' << gate_evidence.tracks.remaining
        << ',' << gate_evidence.displacement << ',' << gate_evidence.angle
        << ',' << gate_evidence.cells << ',' << gate_evidence.motion_consistent
        << ',' << gate_evidence.rescued << ',' << gate_evidence.tracks.two_view
        << ',' << gate_evidence.tracks.two_view_inliers << ','
        << gate_evidence.tracks.mature << ','
        << gate_evidence.tracks.mature_inliers << ','
       << retry_checked << ',' << retry_removed << ',' << retry_reanchored << ','
        << (std::string_view(status) == "fused" ? gnss_added : 0) << ','
        << (window.gnss ? window.gnss->rows.size() : 0) << ','
        << (window.gnss ? window.gnss->retired : 0) << ',' << gnss_scale.ratio()
        << ',' << gnss_scale.sigma() << ',' << applied_scale << ','
        << applied_imu_scale << ',' << solve_stats.vehicle_factors << ','
        << applied_road_scale;
    if (config.MonoMapMatching()) {
      const bool accepted = std::string_view(status) == "fused";
      log << ',' << (accepted ? anchor_current_pixels : 0)
          << ',' << (accepted ? mature_current_pixels : 0);
    }
    log << '\n';
    if (!log) throw std::runtime_error("Cannot write VISLAM diagnostics");
  }
  // Predictions are produced only for physical IMU packets. The interpolated
  // boundary at a camera timestamp is an integration endpoint, not a packet.
  void Publish(const State& anchor) {
    if (velocity_ready && !rejections && !bridging &&
        !propagator.Correct(samples.front(), OutputAnchor(anchor), segment,
                            bridge_output ? &output_frame : nullptr, GyroResponse(),
                            config.gravity_magnitude))
      throw std::logic_error("Invalid IMU correction time");
    bridge_output = bridge_rebuild && !metric_history;
    for (size_t i = 1; i < samples.size(); ++i) {
      const auto predicted = propagator.Push(samples[i]);
      if (!predicted) continue;
      const auto sample = output_frame.Project(*predicted);
      WriteOdometry(sample);
    }
  }
  // Offline playback has no clock thread. Real-time sinks run separately.
  void WriteOdometry(ImuOdometrySample sample) {
    if (loops) sample.Reexpress(LoopCorrection());
    RecordOdometry(sample);
    if (callback) callback(sample);
  }
  void RecordOdometry(const ImuOdometrySample& sample) {
    const auto& t = sample.gravity_from_odom.translation;
    const Eigen::Quaterniond go(sample.gravity_from_odom.rotation);
    const Eigen::Quaterniond q(sample.odom_from_body.rotation);
    const auto& p = sample.odom_from_body.translation;
    const auto& velocity = sample.velocity;
    odometry << sample.timestamp_ns << ',' << sample.segment << ','
             << sample.last_update_ns << ',' << p.x() << ',' << p.y() << ','
             << p.z() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ','
             << q.w() << ',' << velocity.x() << ',' << velocity.y() << ','
             << velocity.z() << ',' << t.x() << ',' << t.y() << ',' << t.z()
             << ',' << go.x() << ',' << go.y() << ',' << go.z() << ',' << go.w()
             << ',' << sample.published_steady_ns;
    const auto vb = sample.BodyVelocity();
    odometry << ',' << vb.x() << ',' << vb.y() << ',' << vb.z();
    odometry << ',' << sample.InertialOnly() << ',' << sample.scheduled_steady_ns
             << ',' << sample.received_steady_ns << ',' << sample.dispatched_steady_ns
             << '\n';
    if (!odometry) throw std::runtime_error("Cannot write IMU odometry");
  }
  // Publish a new calibration only after the map owner accepted the same
  // window revision. Never expose a rejected trial to prediction or replay.
  void AcceptRig() {
    if (!window.rig) return;
    const auto& rig = *window.rig;
    schedule.Accepted(*committed_rig, rig);
    const auto dt = rig.OffsetNs() - calibration.offset_ns;
    if (dt > 0) {
      // A later corrected boundary may cross a real packet. Deliver it
      // before changing the anchor, even during single-step replay.
      if (playback) {
        playback->WaitForImage(timestamp + rig.OffsetNs());
      } else {
        const auto old = timestamp + calibration.offset_ns;
        for (const auto& packet : imu.Between(old, old + dt))
          if (const auto s = propagator.Push(packet))
            WriteOdometry(output_frame.Project(*s));
      }
    }
    for (auto& frame : history) frame.timestamp += dt;
    if (rig.x != committed_rig->x) ++rig_revision;
    committed_rig = rig;
    committed_rig->rotation = committed_rig->translation = committed_rig->clock = false;
    body_from_camera = calibration.body_from_camera = rig.Pose();
    calibration.offset_ns = rig.OffsetNs();
    calibration.rotation_observable = rig.rotation;
    calibration.translation_observable = rig.translation;
    calibration.offset_observable = rig.clock;
    if (batch_seed) batch_seed->calibration = calibration;
  }

  void CorrectPlayback() {
    if (!playback || !velocity_ready || window.frames.empty()) return;
    const auto& latest = window.frames.back();
    const CameraPose source_from_working{
        factory->geometry()->left().sourceFromWorkingRotation(), Vector3::Zero()};
    const State& output = OutputAnchor(latest.state);
    const auto camera_from_gravity = Compose(
        source_from_working, CameraFromLocal(output, body_from_camera));
    playback->Correct(timestamp + calibration.offset_ns, output, segment,
                      last_camera_ns + calibration.offset_ns, rebase,
                      {latest.id, camera_from_gravity, calibration.scale},
                      GyroResponse(), LoopCorrection(), config.gravity_magnitude);
    rebase.reset();
  }
  inertial::WindowGeometry Geometry(
      const Input& map, const inertial::VislamWindow& active,
      std::unordered_map<int, size_t>& slots) const {
    inertial::WindowGeometry geometry;
    geometry.factory = factory.get();
    if (moving_bias)
      geometry.rest_bias = moving_bias->Limits(timestamp, imu.noise());
    geometry.body_from_camera = body_from_camera;
    geometry.scale = calibration.scale;
    // Newest tracks get priority under a limited pixel budget. Restore
    // chronological order within each track for host marginalization.
    for (size_t i = active.frames.size(); i-- > 0;) {
      const auto& f = active.frames[i];
      for (const auto& obs : map.frames.at(f.id).observations) {
        const auto key = inertial::MeasurementKey(obs);
        if (f.absorbed.count(key) || f.rejected.count(key)) continue;
        const auto inserted = slots.emplace(obs.point, geometry.tracks.size());
        if (inserted.second) {
          auto& track = geometry.tracks.emplace_back();
          track.point = obs.point;
          track.depth_information = map.points.at(obs.point).depth_information;
          track.position = local_from_map.Transform(
              calibration.scale * map.points.at(obs.point).position);
        }
        auto& track = geometry.tracks[inserted.first->second];
        if (track.observations.empty() || track.observations.back().first != i)
          track.observations.emplace_back(i, obs);
      }
    }
    for (auto& t : geometry.tracks)
      std::reverse(t.observations.begin(), t.observations.end());
    for (const auto& f : map.fixed) {
      const size_t index = geometry.fixed_states.size();
      geometry.fixed_states.push_back(BodyState(
          Compose(Scaled(f.pose, calibration.scale), Inverse(local_from_map)),
          body_from_camera));
      for (const auto& obs : f.observations) {
        const auto it = slots.find(obs.point);
        if (it == slots.end()) continue;
        // A loop correction or reassociation may invalidate a historical
        // pixel. Test against the same map revision before using it.
        if (!factory->Inlier(f.pose, obs, {map.points.at(obs.point).position},
                             2.5))
          continue;
        auto& views = geometry.tracks[it->second].boundary;
        if (views.empty() || views.back().first != index)
          views.emplace_back(index, obs);
      }
    }
    return geometry;
  }

  // Each span confirms its own previous fit. Never trim the retained
  // history or change the map until two solutions agree.
  std::optional<inertial::Calibration> TryMonoAlignment(
      size_t first, inertial::MonoAlignmentGate& gate, bool short_window = false,
      bool from_rest = false) {
    std::vector<StereoFrame> subset;
    if (first) subset.assign(startup.begin() + first, startup.end());
    inertial::ScaleDiagnostics fit;
    const auto& poses = first ? subset : startup;
    auto solution = from_rest
        ? inertial::AlignFromRest(poses, imu, config, body_from_camera, *rest_start, fit)
        : inertial::Calibrate(poses, imu, config, body_from_camera,
                              short_window ? inertial::CalibrationMode::kMonocularShort
                                           : inertial::CalibrationMode::kMonocular, &fit);
    if (solution && (first || short_window) && inertial::RejectAccelSeed(solution->bias))
      solution.reset();
    if (from_rest && first && fit.residual_m > .1 * fit.excitation_m)
      solution.reset();
    // The short fit has less evidence to separate bias and gravity.
    // In addition to the scale excitation test limit
    // displacement RMS, gyro bias and the change in estimated scale.
    if (short_window && solution &&
        (fit.residual_m > .006 || solution->bias.head<3>().norm() > .04))
      solution.reset();
    const bool consistent = gate.Observe(solution, short_window ? .05 : .08);
    if (alignment_log.is_open()) {
      const auto& frame = startup.back();
      alignment_log << frame.id << ',' << frame.timestamp << ','
                    << startup[first].id << ',' << startup.size() - first << ','
                    << fit.candidate << ',' << fit.residual_m << ','
                    << fit.excitation_m << ',' << fit.required_m << ','
                    << fit.gravity_norm << ',' << fit.accel_bias_norm << ','
                    << fit.accel_rank << ',' << (solution && solution->scale_observable)
                    << ',' << consistent << ','
                    << (from_rest ? (first ? "recent_rest" : "rest") :
                        short_window ? "short" : first ? "recent" : "standard") << '\n';
      if (!alignment_log)
        throw std::runtime_error("Cannot record monocular alignment");
    }
    if (!consistent) return {};
    if (first) startup = std::move(subset);
    return solution;
  }

  void Bootstrap(Input& map, const std::function<void()>& checkpoint) {
    const auto& frame = map.Latest();
    StereoFrame camera;
    camera.id = frame.id;
    camera.timestamp = frame.timestamp;
    camera.ground_velocity = frame.ground_velocity;
    camera.pose = Compose(frame.pose, Inverse(local_from_map));
    startup.push_back(camera);
    window.frames.back().state = BodyState(camera.pose, body_from_camera);
    window.frames.back().id = frame.id;
    window.frames.back().keyframe = frame.keyframe;
    // Monocular scale is unobservable at rest. Keep tracking visually and
    // retry on overlapping, bounded windows without resetting the IMU clock.
    const bool moving_start = config.mono_scale_window_s > 0.;
    const int64_t required_ns = moving_start
        ? std::llround(config.mono_scale_window_s * 1.e9) : inertial::kMinMonoSpanNs;
    if (config.monocular && startup.size() > inertial::kMinMonoPoses) {
      const int64_t span = frame.timestamp - startup.front().timestamp;
      const int64_t limit = moving_start ? required_ns + 600000000 : 4001000000LL;
      if (span > limit || (!moving_start && startup.size() > 161)) {
        startup.erase(startup.begin(), startup.begin() + 5);
      } else if (startup.size() > 161) {
        // Keep both endpoints on faster cameras. Bootstrap integrates every
        // original IMU packet between the retained exposures.
        std::vector<StereoFrame> sparse;
        for (size_t i = 0; i + 1 < startup.size(); i += 2)
          sparse.push_back(std::move(startup[i]));
        sparse.push_back(std::move(startup.back()));
        startup = std::move(sparse);
      }
    }
    const bool ready = config.monocular
        ? startup.size() >= inertial::kMinMonoPoses && startup.size() % 5 == 1 &&
              frame.timestamp - startup.front().timestamp >= required_ns
        : startup.size() >= inertial::kStereoStartupFrames;
    const auto short_start = inertial::ShortMonoStart(startup, config);
    const bool from_rest = rest_start && startup.size() >= 16 &&
        startup.size() % 3 == 1 &&
        frame.timestamp - startup.front().timestamp >= 1000000000 &&
        frame.timestamp + rest_start->offset_ns - rest_start->end_ns <= 12000000000LL;
    const size_t short_index = short_start.value_or(0);
    if (!short_start && frame.id % 2 == 0) short_alignment = {};
    if (!ready && !short_start && !from_rest) {
      Record("initializing", map.token);
      return;
    }
    // Calibrate all poses in one map revision, including any loop correction.
    for (size_t i = (ready || from_rest) ? 0 : short_index; i < startup.size(); ++i) {
      auto& f = startup[i];
      f.pose = Compose(map.frames.at(f.id).pose, Inverse(local_from_map));
    }
    std::optional<inertial::Calibration> solution;
    if (config.monocular) {
      if (from_rest) solution = TryMonoAlignment(0, rest_alignment, false, true);
      if (from_rest && !solution && ground_flow) {
        if (auto first = inertial::RecentRestStart(startup))
          solution = TryMonoAlignment(*first, recent_rest_alignment, false, true);
        else
          recent_rest_alignment = {};
      }
      if (ready && !solution) solution = TryMonoAlignment(0, mono_alignment);
      if (ready && !solution && !moving_start && config.async_history &&
          config.rolling_shutter.value_or(false)) {
        // Keep the standard fit first. An older unscaled map can drift
        // during a long initialization, even when LK stays continuous.
        if (auto first = inertial::RecentMonoStart(startup, anchor_ns))
          solution = TryMonoAlignment(*first, recent_alignment);
        else
          recent_alignment = {};
      }
      if (!solution && short_start)
        solution = TryMonoAlignment(short_index, short_alignment, true);
      if (!solution) {
        Record("initializing", map.token);
        return;
      }
    } else {
      solution = inertial::Calibrate(startup, imu, config, body_from_camera,
                                     inertial::CalibrationMode::kStereo);
    }
    if (!solution) {
      Reset("calibration_rejected");
      return;
    }
    if (config.monocular) solution->mono_alignment_ns = frame.timestamp;
    // Re-slice every interval after estimating the offset. None of the
    // pre-calibration states or factors become part of the marginal prior.
    inertial::VislamWindow batch;
    batch.gravity_magnitude = config.gravity_magnitude;
    for (size_t i = 0; i < startup.size(); ++i) {
      auto& f = batch.frames.emplace_back();
      f.id = startup[i].id;
      f.ground_velocity = startup[i].ground_velocity;
      f.keyframe = map.frames.at(f.id).keyframe;
      f.state = BodyState(Scaled(startup[i].pose, solution->scale),
                          solution->body_from_camera);
      f.state.BiasValues() = solution->bias;
      f.stationary = solution->stationary;
      if (i)
        f.from_previous =
            imu.Between(startup[i - 1].timestamp + solution->offset_ns,
                        startup[i].timestamp + solution->offset_ns);
    }
    const auto alignment =
        (solution->stationary || solution->initial_velocity)
            ? batch.AlignGravity(imu.noise(), method, solution->gravity_local,
                                 solution->initial_velocity)
            : batch.AlignGravity(imu.noise(), method);
    if (!alignment) {
      Reset("gravity_unavailable");
      return;
    }
    local_from_map =
        Compose(*alignment, Scaled(local_from_map, solution->scale));
    velocity_ready = true;
    initial_alignment = local_from_map;
    body_from_camera = solution->body_from_camera;
    calibration = *solution;
    if (config.online_calibration) {
      auto& rig = batch.rig.emplace();
      rig.nominal = body_from_camera;
      rig.nominal_ns = calibration.offset_ns;
      rig.clock_sigma = config.time_offset_prior_sigma;
      committed_rig = rig;
    }
    // Bootstrap samples have already determined this metric scale.
    refinement_start =
        MetricMonocular() ? startup.back().id : startup.front().id;
    short_bootstrap =
        config.monocular && startup.size() == inertial::kShortMonoPoses;
    if (config.inertial_adjustment)
      batch_seed.emplace().calibration = *solution;
    if (CheckVehicleScale()) {
      moving_bias = inertial::MovingBiasSeed{timestamp, solution->bias,
          (timestamp - startup.front().timestamp) * 1.e-9};
      if (rest_start && solution->initial_velocity)
        moving_bias->stationary_gyro_variance = rest_start->gyro_mean_variance;
      if (config.vehicle_motion && config.monocular) {
        if (solution->acceleration_observable) moving_bias->UseObservedAcceleration(imu.noise());
        if (metric_history) metric_history->SetMovingBias(*moving_bias);
      }
    }
    if (metric_history || loops)
      for (const auto& f : batch.frames)
        UpdateHistory(map, map.frames.at(f.id), f.state, f.stationary,
                      f.id != frame.id, checkpoint);
    // No prior exists yet. Retain startup baselines even if motion stops
    // immediately after calibration, and re-slice the retained intervals.
    batch.keyframe_capacity = window.keyframe_capacity;
    batch.vehicle_velocity = config.vehicle_velocity;
    batch.recent_full_states = window.recent_full_states;
    batch.fixed_capacity = window.fixed_capacity;
    batch.bias_center = solution->bias;
    if (config.monocular) {
      // Seed the first QR prior once. Never append it again to a running
      // window. A short monocular baseline couples tilt and acceleration.
      auto& covariance = batch.restart_covariance.emplace();
      covariance.setZero();
      covariance.diagonal().head<3>().setConstant(.003 * .003);
      covariance.diagonal().tail<3>().setConstant(kMonoAccelSigma * kMonoAccelSigma);
    }
    batch.accel_reference = solution->bias.tail<3>();
    if (moving_bias) moving_bias->Restore(batch, timestamp, imu.noise());
    batch.frames.erase(std::remove_if(batch.frames.begin(), batch.frames.end(),
                                      [&](const auto& f) {
                                        return !f.keyframe &&
                                               frame.id - f.id >=
                                                   batch.kRecentSpan;
                                      }),
                       batch.frames.end());
    size_t ordinary = 0;
    for (const auto& f : batch.frames) ordinary += !f.keyframe;
    while (ordinary > batch.kRecentOrdinary) {
      batch.frames.erase(batch.frames.begin() + *batch.SelectRemoval({}));
      --ordinary;
    }
    while (batch.frames.size() > batch.keyframe_capacity + ordinary) {
      std::unordered_map<int, size_t> slots;
      const auto drop = batch.SelectRemoval(Geometry(map, batch, slots));
      batch.frames.erase(batch.frames.begin() + *drop);
    }
    for (size_t i = 1; i < batch.frames.size(); ++i) {
      batch.frames[i].from_previous = imu.Between(
          map.frames.at(batch.frames[i - 1].id).timestamp +
              calibration.offset_ns,
          map.frames.at(batch.frames[i].id).timestamp + calibration.offset_ns);
    }
    auto& first = batch.frames.front();
    first.RetireInterval();
    first.visual.reference = first.state;
    first.visual.root.diagonal().setConstant(1e5);
    window = std::move(batch);
    startup.clear();
    bias_epoch_ns = anchor_ns = timestamp;
    if (MetricMonocular()) {
      // The new navigation states and the camera lever are already in
      // metres. Only visual positions and relative camera translations
      // still need conversion, under the original map revision token.
      map.metric_scale = calibration.scale;
      return;
    }
    CorrectPlayback();
    Record("initialized", map.token);
  }
  // At 20 Hz this uses 8-12 s of history. After bootstrap, check for
  // slow coupled drift every 4 s, always within the current IMU segment.
  int RefitBegin(int end) const {
    // With a metric map, use the inertial baseline only when coasting or
    // before alignment. Never let two overlapping scale tests race.
    if (MetricMonocular() && (RecentReceiver() || receiver || !CheckVehicleScale()))
      return -1;
    const int span = end - refinement_start;
    if (CheckVehicleScale()) {
      if (refinement_start < 0 || span < 15 ||
          (last_scale_check && timestamp - *last_scale_check < 450000000))
        return -1;
      return std::max({refinement_start, last_gap_frame, end - 240});
    }
    if (refinement_start < 0 || span < kMinRefitIntervals || span % 40)
      return -1;
    // Retry a post-outage fit on a shorter cadence until the map and
    // inertial excitation have both recovered.
    if (!recovering && span > 240 && span % 80) return -1;
    if (refined_at >= 0 && end - refined_at < kMinRefitIntervals) return -1;
    return std::max({refinement_start, last_gap_frame, end - 240});
  }
  // Independent long-baseline scale test. Test the current
  // map units against raw IMU motion over several overlapping baselines.
  // All camera poses come from one post-commit revision. No historical
  // pixel or preintegration is added to the active likelihood a second time.
  std::optional<double> MeasureMotionScale(const Input& map, int begin, int end) {
    last_scale_check = timestamp;
    if (window.frames.size() < 4 || map.Latest().observations.size() < 30) return std::nullopt;
    const double horizon = config.mono_scale_window_s;
    const int64_t limit = timestamp - std::llround(1.5e9 * horizon);
    while (begin < end && map.frames.at(begin + 1).timestamp < limit) ++begin;
    if (timestamp - map.frames.at(begin).timestamp < .83e9 * horizon) return std::nullopt;
    const auto shift = calibration.offset_ns;
    const auto first = map.frames.at(begin).timestamp;
    ImuPropagation motion{imu.At(first + shift), {}};
    motion.gravity_magnitude = config.gravity_magnitude;
    motion.state.BiasValues() = calibration.bias;
    // The tilt/bias nullspace of a planar traverse can absorb a scale
    // error. Use the bias at the segment anchor for this independent fit.
    if (moving_bias)
      motion.state.BiasValues() = moving_bias->mean;
    else if (window.accel_reference)
      motion.state.BiasValues().tail<3>() = *window.accel_reference;
    Vector3 center = Vector3::Zero();
    std::vector<inertial::MotionScaleSample> samples{
        {0., center, body_from_camera.translation}};
    for (int i = begin + 1; i <= end; ++i) {
      const auto& old = map.frames.at(i - 1);
      const auto& next = map.frames.at(i);
      if (next.status == "imu_supported" || next.status == "imu_bridge" ||
          next.status == "relocalized") return std::nullopt;
      // Rotate camera increments into the gyro frame, keeping the
      // calibrated camera-to-body translation in metres at each endpoint.
      const double units = calibration.scale * scale_gate.BaselineScale(i);
      center += motion.state.Rotation() * body_from_camera.rotation *
          old.pose.rotation * (units * (next.pose.Center() - old.pose.Center()));
      const auto packets = imu.Between(old.timestamp + shift, next.timestamp + shift);
      for (size_t k = 1; k < packets.size(); ++k) {
        auto packet = packets[k];
        packet.interpolated = false;  // Private boundary, never published.
        if (!motion.Advance(packet)) return std::nullopt;
      }
      samples.push_back({(next.timestamp - first) * 1.e-9, center,
          motion.state.Position() + motion.state.Rotation() * body_from_camera.translation});
    }
    const auto fit = inertial::FitMotionScale(samples, horizon);
    if (fit && config.vehicle_ground && metric_history)
      metric_history->ObserveMotionScale(first, timestamp, *fit);
    return fit;
  }
  void RefineWindow(const Input& map) {
    const int end = map.Latest().id;
    const int begin = RefitBegin(end);
    if (begin < 0) return;
    if (CheckVehicleScale()) {
      if (ground_flow && ground_flow->height() > 0. && MetricMonocular() &&
          window.frames.size() >= 6 && map.Latest().observations.size() >= 24) {
        // Use only post-refit baselines. The ground pixels have already
        // supplied a velocity factor. Never add a second scale residual.
        const auto ratio = inertial::GroundScale(map.frames, std::max(begin, refined_at),
                                                 end, body_from_camera);
        if (ratio) {
          last_scale_check = timestamp;
          if (std::abs(std::log(*ratio)) > .07)
            pending_vehicle_scale = VehicleScale{
                std::clamp(std::pow(*ratio, .65), .88, 1.14), true};
          return;
        }
      }
      std::optional<double> road;
      if (config.vehicle_ground && metric_history && map.Latest().observations.size() >= 30 &&
          window.frames.size() >= 6)
        road = metric_history->RoadScale(timestamp);
      const auto fit = MeasureMotionScale(map, begin, end);
      const auto step = scale_gate.Confirm(timestamp, fit, calibration.scale,
                                           config.mono_scale_window_s, road);
      if (MetricMonocular()) {
        // Apply a single proposal transactionally at the next exposure.
        // Archived coordinates and the physical camera arm stay in metres.
        if (step)
          pending_vehicle_scale = VehicleScale{*step, false};
        else if (const auto fallback = scale_gate.RoadFallback(fit, road))
          pending_vehicle_scale = VehicleScale{*fallback, true};
      } else if (step) {
        auto updated = calibration;
        updated.scale *= *step;
        RebuildWindow(map, updated, Matrix3::Identity(), false);
      }
      return;
    }
    std::vector<StereoFrame> poses;
    const auto map_from_local = Inverse(local_from_map);
    for (int id = begin; id <= end; ++id) {
      // Require a continuous visual baseline. Omitting only the predicted
      // poses would turn the entire outage into a single long acceleration
      // sample, with disproportionate leverage on the scale and bias fit.
      const auto& status = map.frames.at(id).status;
      if (status == "imu_bridge" || status == "imu_supported") {
        poses.clear();
        continue;
      }
      auto& f = poses.emplace_back();
      f.timestamp = map.frames.at(id).timestamp;
      f.pose = Compose(Scaled(map.frames.at(id).pose, calibration.scale),
                       map_from_local);
    }
    if (poses.size() <= kMinRefitIntervals) return;
    if (recovering && config.monocular) {
      // A fresh fit needs depth-bearing BA landmarks visible in the
      // current image and non-degenerate keyframe parallax.
      size_t shared = 0;
      for (const auto& o : map.Latest().observations)
        shared += anchors.count(o.point);
      if (shared < 12 || window.shared_points < 12 ||
          window.median_parallax < .01) return;
    }
    auto updated = calibration;
    const auto g =
        inertial::RefineGravity(poses, imu, config, updated, GyroResponse());
    if (!g) return;
    const Matrix3 r = Eigen::Quaterniond::FromTwoVectors(*g, window.LocalGravity())
                          .toRotationMatrix();
    const Vector3 delta_bias =
        updated.bias.tail<3>() - calibration.bias.tail<3>();
    tilt_check = Eigen::AngleAxisd(r).angle();
    bias_check = delta_bias.norm();
    const double ratio = updated.scale / calibration.scale;
    if (refined_at >= 0 || recovering) {
      // For unchanged specific force, db ~= R_GB^T (g_fit - g_old).
      // Require agreement in magnitude and direction before invalidating QR.
      const Vector3 expected =
          window.frames.back().state.Rotation().transpose() *
          (*g - window.LocalGravity());
      // A scale correction alone can justify rebuilding the window, but it
      // cannot justify an inconsistent tilt/bias jump. Allow a small absolute
      // modelling error for a scale-only fit with nearly zero bias change.
      const bool scale_change = config.monocular && std::abs(ratio - 1.) >= .015;
      if ((!scale_change && (tilt_check < .003 || bias_check < .025)) ||
          bias_check > .2 || (expected - delta_bias).norm() >
              std::max(scale_change ? .03 : 0., .5 * bias_check))
        return;
    }
    // Large monocular corrections can be caused by one bad displacement
    // in the differenced position history. Wait for another shifted window
    // before discarding the current prior. Never apply the candidate twice.
    if (config.monocular && (refined_at >= 0 || recovering) &&
        (std::abs(ratio - 1.) > .05 || bias_check > 2 * kMonoAccelSigma)) {
      const bool confirmed = pending_scale_frame >= 0 &&
          end > pending_scale_frame && end - pending_scale_frame <= 80 &&
          std::abs(updated.scale / pending_scale - 1.) < .04 &&
          (updated.bias.tail<3>() - pending_accel_bias).norm() < kMonoAccelSigma;
      if (!confirmed) {
        pending_scale_frame = end;
        pending_scale = updated.scale;
        pending_accel_bias = updated.bias.tail<3>();
        return;
      }
    }
    pending_scale_frame = -1;
    RebuildWindow(map, updated, r, false);
  }

  // Condition a new local linearization on the longer metric fit. A
  // consistent discrepancy over several baselines is required, and we
  // never append a second likelihood to the old QR prior.
  void RefineFromHistory(const Input& map) {
    const auto proposal = metric_history->ConfirmedScale();
    if (!proposal || window.frames.size() < 4 ||
        !proposal->Current(timestamp, last_gap_frame))
      return;
    // The motion check has its own two-second cooldown and cannot use
    // displacements across a previous refit. Normal depth updates retain
    // the longer interval so that a stable QR prior lives through a stop.
    if (!proposal->from_motion && refined_at >= 0 &&
        proposal->frame - refined_at < kMinRefitIntervals)
      return;
    // The ratio, tilt and bias difference must all refer to the solved
    // exposure. The foreground can be several images ahead of this pair.
    const auto& metric = proposal->metric;
    const auto& local = proposal->local;
    const auto baseline = local.BiasValues();
    const auto& g = window.LocalGravity();
    const Vector3 gravity = local.Rotation() * metric.Rotation().transpose() * g;
    const Matrix3 r = Eigen::Quaterniond::FromTwoVectors(gravity, g)
                          .toRotationMatrix();
    const auto bias = metric.BiasValues();
    const double tilt = Eigen::AngleAxisd(r).angle();
    const double accel = (bias.tail<3>() - baseline.tail<3>()).norm();
    const double gyro = (bias.head<3>() - baseline.head<3>()).norm();
    // Losing the short-window marginal costs information. Leave small
    // differences to the normal motion and projection factors. For a
    // tilt-only correction require the corresponding bias change.
    const double scale_change = std::abs(proposal->ratio - 1.);
    const Vector3 expected = local.Rotation().transpose() * (gravity - g);
    const double mismatch =
        (expected - (bias.tail<3>() - baseline.tail<3>())).norm();
    const bool tilt_drift =
        tilt >= .03 && accel >= 3 * kMonoAccelSigma && mismatch < .5 * accel;
    // The same-exposure depth vote already passed three successive history
    // solves. Wait for several seconds of independent motion after alignment
    // and never reuse this allowance after a refit or a tracking gap.
    const bool startup_bias =
        short_bootstrap && refined_at < 0 && !recovering && last_gap_frame < 0 &&
        calibration.mono_alignment_ns &&
        proposal->timestamp - *calibration.mono_alignment_ns >= 3000000000LL &&
        inertial::ConsistentStartupBias(tilt, accel, mismatch);
    if (!std::isfinite(mismatch) || tilt > .12 || gyro > .015 || accel > .8 ||
        bias.tail<3>().norm() > .45 || scale_change > .25 ||
        (!proposal->from_motion && gyro < .006 && !tilt_drift && !startup_bias &&
         !inertial::SignificantDepthChange(proposal->ratio, refined_at >= 0, accel)))
      return;
    // The fit can be stale with respect to a later accepted short-window
    // bias. Recheck the actual step before replacing the marginal.
    const inertial::Bias step = bias - calibration.bias;
    if (!step.allFinite() || step.head<3>().norm() > .015 ||
        step.tail<3>().norm() > .8)
      return;
    auto updated = calibration;
    updated.scale *= proposal->ratio;
    updated.bias = bias;
    tilt_check = tilt;
    bias_check = accel;
    RebuildWindow(map, updated, r, true);
  }

  // Reinitialize only the active metric geometry when multiple independent
  // checks disagree with the VI scale. Old linearized depth and speed
  // constraints cannot be transported across a physical scale change. Keep
  // the previous publication fixed and re-slice the original IMU intervals.
  bool TryMetricRefit(std::optional<double> ratio) {
    if (rejections || bridging || (!config.vehicle_motion && !input.fixed.empty()) ||
        window.frames.size() < 6)
      return false;
    if (!ratio) {
      if (!receiver || !ReleaseDepth() ||
          receiver->seed.timestamp_ns != anchor_ns)
        return false;
      ratio = gnss_scale.Observe(*receiver, body_from_camera.translation);
    }
    if (!ratio ||
        timestamp - input.frames.at(window.frames.front().id).timestamp >
            8000000000LL)
      return false;
    auto rebuilt = window;
    const size_t full = window.PoseOnlyCount();
    const auto& reference = window.frames[window.frames.size() - 2].state;
    const Vector3 pivot = reference.Position() +
                          reference.Rotation() * body_from_camera.translation;
    const auto rescale = [&](const Vector3& p) -> Vector3 {
      return pivot + *ratio * (p - pivot);
    };
    rebuilt.prior.reset();
    rebuilt.gnss.reset();
    rebuilt.restart_velocity.reset();
    rebuilt.restart_covariance =
        RestartPrior(window).CovarianceAt(anchor_ns, imu.noise());
    rebuilt.baseline_center = rescale(window.baseline_center);
    const inertial::Bias bias = window.frames[full].state.BiasValues();
    for (size_t i = 0; i < rebuilt.frames.size(); ++i) {
      auto& f = rebuilt.frames[i];
      auto& s = f.state;
      const Vector3 lever = s.Rotation() * body_from_camera.translation;
      const Vector3 position = rescale(s.Position() + lever) - lever;
      s.SetPose(s.Rotation(), position);
      s.Velocity() *= *ratio;
      if (i < full) s.BiasValues() = bias;
      f.absorbed.clear();
      f.visual = {};
      if (!i) {
        rebuilt.bias_center = bias;
        f.visual.reference = s;
        f.visual.root.diagonal().setConstant(1e5);
      }
    }
    try {
      inertial::RestoreMotion(
          rebuilt, full, imu.noise(), method, GyroResponse(),
          [&](int a, int b) {
            return imu.Between(
                input.frames.at(a).timestamp + calibration.offset_ns,
                input.frames.at(b).timestamp + calibration.offset_ns);
          });
    } catch (const std::runtime_error&) {
      return false;
    }
    // v_C = v_B + R (omega x t_BC). Only v_C changes scale. Pose-only
    // states had their velocity reconstructed from the new centres above.
    for (size_t i = full; i < rebuilt.frames.size(); ++i) {
      auto& frame = rebuilt.frames[i];
      auto& s = frame.state;
      const auto& packet = i ? frame.from_previous.back()
                             : rebuilt.frames[1].from_previous.front();
      const Vector3 omega =
          GyroResponse() * (packet.gyro - s.BiasValues().head<3>());
      s.Velocity() += (*ratio - 1.) * s.Rotation() *
                      omega.cross(body_from_camera.translation);
    }
    if (config.vehicle_motion && moving_bias && !receiver)
      moving_bias->Restore(rebuilt, input.frames.at(rebuilt.frames.front().id).timestamp,
                           imu.noise());
    input.scale_pivot = Inverse(local_from_map).Transform(pivot);
    input.scale_update = *ratio;
    input.ScaleActive(*ratio);
    window = std::move(rebuilt);
    return true;
  }

  void RebuildWindow(const Input& map, const inertial::Calibration& updated,
                     const Matrix3& r, bool from_history) {
    const int end = map.Latest().id;
    const double ratio = updated.scale / calibration.scale;
    const inertial::Bias delta_bias = updated.bias - calibration.bias;
    // Pivot about the current IMU position to preserve odometry continuity.
    const Vector3 pivot = window.frames.back().state.Position();
    const CameraPose correction{r, pivot - r * pivot};
    // A new metric scale acts on visual centres, not on the camera-to-IMU
    // lever arm. Keep the latest sensor pose fixed across the gauge change.
    const Vector3 camera_pivot = pivot + window.frames.back().state.Rotation() *
                                             body_from_camera.translation;
    const auto rescale = [&](const Vector3& p) -> Vector3 {
      return p + (ratio - 1.) * (p - camera_pivot);
    };
    // A change of tilt invalidates the linearized gravity constraint.
    // Rebuild the retained window from raw intervals before swapping it in.
    auto rebuilt = window;
    rebuilt.prior.reset();
    // An old restart velocity refers to a different anchor and tilt. Do
    // not replay it along with the freshly integrated retained intervals.
    rebuilt.restart_velocity.reset();
    rebuilt.restart_covariance.reset();
    rebuilt.dropped_id = rebuilt.expired_id = -1;
    // Only the full states have current v/bg/ba. Motion on an earlier
    // pose-only keyframe may have been eliminated many seconds ago.
    const size_t first_full = window.PoseOnlyCount();
    if (first_full >= rebuilt.frames.size()) return;
    const inertial::Bias live_bias = window.frames[first_full].state.BiasValues();
    rebuilt.accel_reference = updated.bias.tail<3>();
    rebuilt.baseline_center = correction.Transform(rescale(window.baseline_center));
    for (size_t i = 0; i < rebuilt.frames.size(); ++i) {
      auto& f = rebuilt.frames[i];
      auto& s = f.state;
      const Vector3 arm = s.Rotation() * body_from_camera.translation;
      const Vector3 position = ratio == 1. ? Vector3(s.Position())
                                           : Vector3(rescale(s.Position() + arm) - arm);
      s.SetPose(r * s.Rotation(), correction.Transform(position));
      s.Velocity() = (ratio * (r * s.Velocity())).eval();
      if (i < first_full) s.BiasValues() = live_bias;
      s.BiasValues() += delta_bias;
      f.absorbed.clear();
      f.visual = {};
      if (!i) {
        rebuilt.bias_center = s.BiasValues();
        f.visual.reference = s;
        f.visual.root.diagonal().setConstant(1e5);
      }
    }
    inertial::RestoreMotion(
        rebuilt, first_full, imu.noise(), method, GyroResponse(),
        [&](int begin, int end) {
          return imu.Between(map.frames.at(begin).timestamp + updated.offset_ns,
                             map.frames.at(end).timestamp + updated.offset_ns);
        });
    gyro_restored = !moving_bias && !from_history && gyro_history.Restore(
        rebuilt, map.frames.at(rebuilt.frames.front().id).timestamp +
                     updated.offset_ns, imu.noise().gyro_walk);
    if (moving_bias) {
      moving_bias->Restore(rebuilt, map.frames.at(rebuilt.frames.front().id).timestamp,
                           imu.noise());
    } else if (config.monocular) {
      // Rebuilding discards the old QR. Give the refitted bias the same
      // uncertainty floor as startup, plus diffusion over the retained span.
      // Never fold the discarded QR's accelerometer rows back into this fit.
      if (!rebuilt.restart_covariance) {
        auto& seed = rebuilt.restart_covariance.emplace();
        seed.setZero();
        const double sigma = from_history ? .003 : .02;
        seed.diagonal().head<3>().setConstant(sigma * sigma);
      }
      const double seconds =
          (timestamp - map.frames.at(rebuilt.frames.front().id).timestamp) * 1e-9;
      const double walk = imu.noise().acceleration_walk;
      rebuilt.restart_covariance->diagonal().tail<3>().setConstant(
          kMonoAccelSigma * kMonoAccelSigma + seconds * walk * walk);
    }
    gyro_history = {};
    // The history graph has its own metric gauge. Applying a map refit
    // here would move the body twice and inject a spurious velocity.
    if (!metric_history) {
      if (playback)
        rebase = correction;
      else
        output_frame.Rebase(correction, timestamp + updated.offset_ns);
    }
    local_from_map.translation = rescale(local_from_map.translation);
    local_from_map = Compose(correction, local_from_map);
    initial_alignment = local_from_map;
    calibration = updated;
    if (batch_seed) batch_seed->calibration = updated;
    window = std::move(rebuilt);
    if (from_history)
      metric_history->LocalRefit(
          {ratio, r, correction.Transform((1. - ratio) * camera_pivot)},
          body_from_camera.translation);
    refined_at = end;
    recovering = false;
  }

  bool Stationary(const StereoFrame& frame, const inertial::State& previous) {
    // Reuse the joint image/IMU detector. All timestamps below are on the
    // IMU clock. A fresh non-stationary sample disables the current factor.
    if (frame.status == "imu_supported" || camera_gap) history.clear();
    if (frame.status == "imu_supported") return false;
    auto& sample = history.emplace_back();
    sample.timestamp = frame.timestamp + calibration.offset_ns;
    sample.ground_velocity = frame.ground_velocity;
    // The joint detector also needs 150 IMU packets. At 100 Hz, keeping
    // only the last second makes a confirmed stop impossible.
    const int64_t horizon = rest_start ? 1500000000 : 1000000000;
    for (const auto& o : frame.observations)
      sample.observations.push_back({o.point, o.pixel});
    while (history.size() > 64 ||
           (history.size() > 1 &&
            history.back().timestamp - history[1].timestamp >= horizon))
      history.pop_front();
    if (history.back().timestamp - history.front().timestamp < 1000000000)
      return false;
    const auto& model = *factory->geometry()->workingModel();
    StationaryWindow evidence;
    return StationaryEvidence(
               {history.begin(), history.end()},
               imu.Between(history.front().timestamp, history.back().timestamp),
               {model.width(), model.height()}, evidence) &&
           evidence.AllowsZeroVelocity(previous.BiasValues().head<3>(),
                                       previous.Velocity(),
                                       window.frames.back().state.Velocity());
  }
  bool RollingShutterTracking() const {
    return config.rolling_shutter.value_or(false) && config.async_history && !window.rig;
  }
  bool RecentFit(int64_t accepted) const {
    // The asynchronous graph may not have selected a new state during a
    // long stop. A recent committed joint window can support a short coast.
    // Its age and the uninterrupted IMU interval are tested separately.
    return metric_history && (metric_history->RecentJointFit(accepted) ||
        (RollingShutterTracking() && local_joint_ns && accepted >= *local_joint_ns &&
         accepted - *local_joint_ns <= kRestartVelocityNs));
  }
  bool MetricRestartCovered() const {
    if (!metric_history || !metric_body || metric_time != timestamp) return false;
    const auto accepted = metric_history->LastOutput();
    // Age the graph at the last accepted image. The separate IMU budget
    // below bounds the entire gap, including any repeated rejection.
    return accepted && RecentFit(*accepted) &&
           inertial::CoversMetricRestart(*accepted, anchor_ns, timestamp,
                                         window.restart_velocity.has_value(), gate);
  }

  // Use the committed bias as the mean. QR contains only retired rows, so
  // its marginal is a conservative estimate before the live observations.
  // Never keep that marginal alongside the original prior.
  Restart RestartPrior(const inertial::VislamWindow& source) const {
    Restart seed;
    seed.bias_ns = bias_epoch_ns;
    auto covariance = source.prior ? source.prior->BiasCovariance()
                                   : source.restart_covariance;
    if (!covariance) seed.bias_ns = anchor_ns;
    // Independent floors cover linearization and unmodelled tilt. Without
    // a usable QR marginal fall back to a loose, finite restart uncertainty.
    seed.covariance = covariance.value_or(inertial::BiasMatrix::Zero());
    seed.covariance.diagonal().head<3>().array() += covariance ? 1e-6 : 25e-6;
    seed.covariance.diagonal().tail<3>().array() += covariance ? .000625 : .01;
    return seed;
  }
  void SaveRestart(const Vector3* velocity = nullptr, double dt = 0) {
    if (!initial_alignment || window.frames.empty()) return;
    auto& seed = restart.emplace(RestartPrior(window));
    // The first update after rebuilding may itself be rejected. Retain
    // speed only if it came from a covered restart, with uncertainty for
    // the entire elapsed span rather than just the latest short edge.
    const bool carry = velocity && window.restart_velocity && MetricRestartCovered();
    if (carry)
      dt = std::max(dt, (timestamp - *metric_history->LastOutput()) * 1.e-9);
    if (velocity && (velocity_ready || carry) && dt <= kRestartVelocityNs * 1.e-9) {
      seed.velocity = *velocity;
      seed.speed_sigma = std::hypot(.1, dt * .5);
    }
  }
  void BeginRecovery(int id) {
    // Re-centre only the existing temporary weak-axis regularizer. The
    // bias estimate, its random walk and the joint QR prior stay live.
    // Sparse updates inside the outage must not ratchet this reference.
    if (config.monocular && !recovering)
      window.accel_reference = calibration.bias.tail<3>();
    recovering = true;
    last_gap_frame = id;
    scale_gate = {};
    pending_vehicle_scale.reset();
    pending_scale_frame = -1;
  }

  void Reset(const char* status) {
    bridging = false;
    // A VIBA rejection can discard the local inertial state while a
    // locally tracked visual reference still owns the same coordinates.
    same_visual_map = std::string_view(status) == "imu_gap" ||
                      std::string_view(status) == "visual_rejected";
    // A short-window rejection need not restart the independent metric
    // graph. Keep its gauge only with a live fit and uninterrupted IMU.
    // The rejection deadline controls the local window. An independent
    // metric anchor can remain valid across the rebuild when a support
    // check expires during a short, IMU-covered visual interruption.
    bridge_rebuild = (metric_history ? MetricRestartCovered() : config.monocular) &&
                     std::string_view(status) == "visual_rejected" &&
                     restart && restart->velocity;
    if (playback && !bridge_rebuild) playback->Invalidate();
    refinement_start = -1;
    window = {};
    window.gravity_magnitude = config.gravity_magnitude;
    samples.clear();
    startup.clear();
    history.clear();
    Record(status, input.token);
    rejections = 0;
  }
  void Start(const StereoFrame& reference) {
    if (!same_visual_map || reference.status != "tracking") gap_scale = {};
    anchors.clear();
    boundary_offsets.clear();
    gnss_scale = {};
    pending_vehicle_scale.reset();
    last_gap_frame = -1;
    last_scale_check.reset();
    scale_gate = {};
    recovering = false;
    bridging = false;
    refinement_start = -1;
    rejections = 0;
    weak_rejection = false;
    bias_epoch_ns = anchor_ns = reference.timestamp;
    window = {};
    window.gravity_magnitude = config.gravity_magnitude;
    cadence = {};
    load = {};
    mono_alignment = {};
    rest_alignment = {};
    recent_rest_alignment = {};
    recent_alignment = {};
    short_alignment = {};
    gyro_history = {};
    schedule = {};
    window.rig = committed_rig;
    window.vehicle_velocity = config.vehicle_velocity;
    window.keyframe_capacity = config.ba_window;
    window.fixed_capacity = config.monocular && config.gnss_joint_viba
                                ? 0 : std::max(0, config.local_ba_budget.fixed_frames);
    refined_at = pending_scale_frame = -1;
    short_bootstrap = false;
    if (initial_alignment) refinement_start = reference.id;
    window.recent_full_states = config.recent_full_states;
    // Only a bounded visual rejection with a continuous IMU interval can
    // carry the last accepted prediction through the next window rebuild.
    bridge_rebuild = bridge_rebuild && reference.timestamp == timestamp;
    bridge_output = false;
    velocity_ready = false;
    std::optional<CameraPose> origin;
    if (!bridge_rebuild) {
      local_joint_ns.reset();
      if (metric_history && initial_alignment)
        origin = visual_fallback.Origin(
            reference.timestamp, Scaled(reference.pose, calibration.scale));
      output_frame = {};
      if (metric_history) metric_history->Reset();
      if (loops) loops->Reset(origin.has_value(),
                              same_visual_map && reference.status != "relocalized");
    }
    same_visual_map = false;
    metric_body.reset();
    rebase.reset();
    if (playback && !bridge_rebuild) playback->Invalidate();
    if (!metric_history || !bridge_rebuild) ++segment;
    startup.clear();
    history.clear();
    if (!initial_alignment) {
      auto& start = startup.emplace_back();
      start.id = reference.id;
      start.timestamp = reference.timestamp;
      start.pose = reference.pose;
    }
    window.bias_center = calibration.bias;
    if (!restart || !restart->velocity) {
      // An IMU gap breaks motion continuity, not the map-to-odom
      // translation installed with an earlier local scale correction.
      if (!MetricMonocular() || !initial_alignment)
        local_from_map = initial_alignment.value_or(CameraPose{});
      // A hard timeout starts a new segment. Use only the coordinates of
      // the reference image just published, with its latest map pose.
      // There is no IMU factor, velocity or blind time across the cut.
      if (origin) local_from_map = *origin;
    } else if (metric_history && initial_alignment && !bridge_rebuild) {
      // A usable short-window velocity does not establish the origin of
      // the independent metric graph. Preserve its published IMU centre
      // without rotating the basis in which the velocity was estimated.
      local_from_map = visual_fallback.Recenter(
          reference.timestamp, Scaled(reference.pose, calibration.scale),
          body_from_camera, local_from_map);
    }
    auto& first = window.frames.emplace_back();
    first.id = reference.id;
    first.keyframe = reference.keyframe;
    first.state = BodyState(Compose(Scaled(reference.pose, calibration.scale),
                                    Inverse(local_from_map)),
                            body_from_camera);
    first.state.BiasValues() = calibration.bias;
    if (restart && reference.timestamp >= restart->bias_ns) {
      window.restart_covariance = restart->CovarianceAt(reference.timestamp, imu.noise());
      window.accel_reference = calibration.bias.tail<3>();
      if (restart->velocity && reference.timestamp == timestamp) {
        first.state.Velocity() = *restart->velocity;
        window.restart_velocity = restart->velocity;
        window.restart_speed_sigma = restart->speed_sigma;
      }
    }
    if (moving_bias)
      moving_bias->Restore(window, reference.timestamp, imu.noise());
    restart.reset();
    first.visual.reference = first.state;
    // Define the local frame at the restart pose.
    first.visual.root.diagonal().setConstant(1e5);
  }
};

OnlineVislam::OnlineVislam(const std::filesystem::path& dataset,
                           const std::filesystem::path& output,
                           std::shared_ptr<const StereoFactorFactory> factory,
                           const StereoConfig& config,
                           ImuOdometryCallback callback,
                           const StereoSequence* sequence)
    : impl_(std::make_unique<Impl>(dataset, output, std::move(factory), config,
                                   std::move(callback), sequence)) {}
OnlineVislam::~OnlineVislam() = default;

void OnlineVislam::CheckClockOverlap(int64_t first, int64_t last) const {
  const auto& packets = impl_->imu.packets();
  const auto offset = impl_->calibration.offset_ns;
  if ((offset > 0 && last > std::numeric_limits<int64_t>::max() - offset) ||
      (offset < 0 && first < std::numeric_limits<int64_t>::min() - offset))
    throw std::invalid_argument("Camera to IMU timestamp overflow");
  // Allow partial coverage and let the normal IMU gap logic handle it.
  if (last + offset < packets.front().timestamp ||
      first + offset > packets.back().timestamp)
    throw std::invalid_argument(
        "Camera and IMU times do not overlap. Check nanosecond timestamps and time_offset");
}

void OnlineVislam::StartPlayback(int64_t last_camera_ns,
                                 std::function<double()> speed) {
  auto& v = *impl_;
  v.last_camera_ns = last_camera_ns;
  v.playback = std::make_unique<ImuPlayback>(
      v.imu, v.callback, std::move(speed),
      [&v](const ImuOdometrySample& sample) { v.RecordOdometry(sample); },
      ImuPlayback::ClockPolicy::kImageSynchronized);
}
void OnlineVislam::WaitForImage(int64_t camera_ns, int64_t next_camera_ns) {
  auto& v = *impl_;
  if (!v.playback) return;
  const auto offset = v.calibration.offset_ns;
  // The packet clock also runs during the short-window solve on a
  // low-rate camera. KITTI exposures are just over 100 ms apart.
  const bool moving_mono = v.config.mono_scale_window_s > 0.;
  const auto horizon = v.config.async_history || moving_mono
      ? inertial::ReplayHorizon(camera_ns, next_camera_ns, v.last_camera_ns,
                                moving_mono ? 150000000 : 100000000)
      : camera_ns;
  v.playback->WaitForImage(v.PredictionEnd(camera_ns) + offset,
                           v.PredictionEnd(horizon) + offset,
                           v.config.image_rate_hz > 0.);
}
void OnlineVislam::StopPlayback() {
  if (impl_->playback) impl_->playback->Stop();
  if (impl_->metric_history) impl_->metric_history->Stop();
  if (impl_->loops) {
    impl_->loops->Stop();
    if (impl_->batch_seed) impl_->batch_seed->loops = impl_->loops->VerifiedLoops();
  }
  if (impl_->batch_seed) {
    // Check the graph after draining it. A retrieval or pending geometric
    // match cannot authorize the final solve. A vehicle graph may also
    // have discarded all edges following a change of map.
    const bool confirmed = impl_->config.vehicle_motion
        ? !impl_->batch_seed->loops.empty()
        : impl_->loops && impl_->loops->Statistics().accepted > 0;
    auto& height = impl_->batch_seed->calibration.batch_ground_height;
    if (impl_->config.inertial_solver == "multiview" && impl_->ground_flow &&
        impl_->ground_flow->batch_height() > 0.)
      height = impl_->ground_flow->batch_height();
    if (!impl_->config.ShouldRunViFinal(confirmed, height.has_value())) {
      impl_->batch_seed.reset();
      std::cout << "Skipping terminal VI optimization under "
                << impl_->config.ViFinalPolicy() << " policy." << std::endl;
    } else if (height) {
      std::cout << "Terminal ground height " << *height << " m, confirmed loop "
                << (confirmed ? "yes" : "no") << std::endl;
    }
  }
}
MetricLoopSession* OnlineVislam::Loops() const { return impl_->loops.get(); }
bool OnlineVislam::RealtimeFisheye() const { return impl_->realtime_fisheye; }
bool OnlineVislam::Behind() const { return impl_->load.behind; }

const inertial::BatchSeed* OnlineVislam::FinalSeed() const {
  return impl_->batch_seed ? &*impl_->batch_seed : nullptr;
}
const ImuData& OnlineVislam::Measurements() const { return impl_->imu; }
void OnlineVislam::ObserveGround(const StereoFrame& last, const cv::Mat& previous,
                                 const cv::Mat& image, StereoFrame& frame) {
  auto& v = *impl_;
  if (!v.ground_flow) return;
  auto& flow = *v.ground_flow;
  const auto& camera = v.factory->geometry()->workingModel()->rig().left();
  const auto& observation = frame.ground_velocity =
      flow.Observe(v.imu, camera, last, previous, image, frame.timestamp);
  v.flow_log << frame.id << ',' << frame.timestamp << ',' << flow.support() << ','
             << flow.scatter() << ',' << flow.height() << ',' << bool(observation);
  if (observation)
    v.flow_log << ',' << observation->metres_per_second.x() << ','
               << observation->metres_per_second.y() << ',' << observation->sigma;
  else
    v.flow_log << ",,,";
  v.flow_log << ',';
  if (flow.batch_height() > 0.) v.flow_log << flow.batch_height();
  v.flow_log << '\n';
}

void OnlineVislam::SetMonoRestStart(const inertial::MonoRestStart& rest) {
  auto& v = *impl_;
  if (!v.config.mono_stationary_start || !v.window.frames.empty() || v.initial_alignment)
    throw std::logic_error("Unexpected monocular rest initialization");
  v.rest_start = rest;
  v.body_from_camera.rotation = rest.CorrectRotation(v.body_from_camera.rotation);
  v.calibration.body_from_camera = v.body_from_camera;
  v.calibration.bias.head<3>() = rest.gyro;
  v.calibration.offset_ns = rest.offset_ns;
  v.config.camera_imu_offset_s = rest.offset_ns * 1e-9;
  if (v.config.vehicle_ground) v.ground_flow.emplace(rest, v.body_from_camera, v.config);
}
double OnlineVislam::Scale() const { return impl_->calibration.scale; }
int64_t OnlineVislam::CameraOffsetNs() const { return impl_->calibration.offset_ns; }
uint64_t OnlineVislam::OdometrySegment() const { return impl_->segment; }
CameraPose OnlineVislam::BodyFromCamera() const {
  return impl_->body_from_camera;
}
CameraPose OnlineVislam::PublishCameraOdometry(
    int64_t camera_ns, const CameraPose& camera_from_visual, bool tracked) {
  auto& v = *impl_;
  CameraPose camera = camera_from_visual;
  if (v.metric_history) {
    std::optional<CameraPose> metric;
    if (v.metric_body && camera_ns == v.metric_time)
      metric = Inverse(Compose(*v.metric_body, v.body_from_camera));
    double scale = 1.;
    if (v.TransferGapScale()) {
      if (tracked && metric && !v.rejections && !v.bridging) {
        v.gap_scale.Observe(camera_ns, camera_from_visual, *metric,
                            v.metric_history->RecentDepthScale(camera_ns));
      } else if (tracked && !metric && v.imu_gap) {
        scale = v.gap_scale.Continue(camera_ns);
      } else {
        v.gap_scale = {};
      }
      if (v.imu_gap && v.gap_log.is_open())
        v.gap_log << camera_ns << ',' << tracked << ',' << scale << '\n';
    }
    camera = v.visual_fallback.Publish(camera_ns, camera_from_visual, metric, scale);
  }
  if (!v.loops) return camera;
  auto in_odometry = [&](const CameraPose& correction) {
    if (v.metric_history || v.config.monocular) return correction;
    // Legacy stereo odometry starts in cam0 before gravity initialization.
    const auto& g = v.local_from_map;
    return Compose(Inverse(g), Compose(correction, g));
  };
  auto record = [&](std::ofstream& out, const CameraPose& body) {
    const auto& t = body.translation;
    const Eigen::Quaterniond q(body.rotation);
    out << camera_ns << ',' << t.x() << ',' << t.y() << ',' << t.z()
        << ',' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    if (!out) throw std::runtime_error("Cannot record loop comparison pose");
  };
  if (v.raw_odometry.is_open()) {
    const auto body = Inverse(Compose(v.body_from_camera, camera));
    record(v.raw_odometry, body);
    if (v.alternative_odometry.is_open())
      record(v.alternative_odometry, Compose(in_odometry(v.loops->Alternative()), body));
  }
  if (!v.loops->Statistics().epoch) return camera;
  return Compose(camera, Inverse(in_odometry(v.LoopCorrection())));
}
std::optional<CameraPose> OnlineVislam::GravityFromMap() const {
  if (!impl_->initial_alignment) return std::nullopt;
  return Scaled(*impl_->initial_alignment, 1. / Scale());
}

std::pair<int, int> OnlineVislam::TrackingBaseline() const {
  const auto& v = *impl_;
  if (!v.initial_alignment || v.imu_gap) return {-1, -1};
  const auto active = [&](int id) {
    for (const auto& f : v.window.frames)
      if (f.id == id && f.keyframe) return id;
    return -1;
  };
  return {active(v.window.protected_id), active(v.window.partner_id)};
}

void OnlineVislam::RecordMapMatches(std::vector<uint64_t> aligned,
                                    std::vector<uint64_t> recovered) {
  std::sort(aligned.begin(), aligned.end());
  std::sort(recovered.begin(), recovered.end());
  impl_->anchor_groups = std::move(aligned);
  impl_->mature_groups = std::move(recovered);
}

bool OnlineVislam::NeedsVisualBundle() const {
  const auto& v = *impl_;
  return v.config.monocular &&
         (!v.initial_alignment || (v.config.vehicle_motion && v.imu_gap));
}

std::optional<CameraPose> OnlineVislam::Predict(
    const StereoFrame& reference, int64_t timestamp,
    const CameraPose& constant_motion) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kIdle)
    throw std::logic_error("Previous VI update still pending");
  v.applied_scale = 1.;
  v.applied_imu_scale = 1.;
  v.applied_road_scale = 1.;
  v.anchor_groups.clear();
  v.mature_groups.clear();
  v.anchor_current_pixels = v.mature_current_pixels = 0;
  v.imu_gap = false;
  if (v.window.frames.empty() || reference.timestamp != v.timestamp)
    v.Start(reference);
  // A missing image has no status entry. Compare with the recent camera
  // period to avoid treating an ordinary slow camera as a series of gaps.
  v.camera_gap = false;
  if (v.velocity_ready && v.history.size() >= 2) {
    const int64_t period = v.history.back().timestamp -
                           v.history[v.history.size() - 2].timestamp;
    v.camera_gap = timestamp - reference.timestamp >
                   std::max<int64_t>(101000000, 2 * period);
  }
  v.timestamp = timestamp;
  if (v.realtime_fisheye && v.playback && v.velocity_ready)
    v.load.Observe(v.playback->PredictionAgeNs(), timestamp - v.anchor_ns);
  v.gate = "ok";
  v.gate_evidence = {};
  v.retry_checked = v.retry_removed = 0;
  v.retry_reanchored = false;
  v.coast_after_rejection = false;
  v.promoted_points = v.observation_hash = 0;
  v.solve_stats = {};
  v.joint_retry = false;
  v.rig_retry = false;
  if (v.committed_rig) {
    v.calibration.rotation_observable = false;
    v.calibration.translation_observable = false;
    v.calibration.offset_observable = false;
  }
  v.catch_up = false;
  v.short_prediction.reset();
  v.translation_recovered = false;
  v.history_tracks = 0;
  v.tracking = {};
  v.gyro_restored = false;
  v.optimized_points = v.pixel_factors = v.fixed_pixels = v.rejected_pixels = 0;
  v.tilt_check = v.bias_check = 0;
  v.held_out = v.blocked_points = 0;
  const State& last = v.window.frames.back().state;
  // Absorb asynchronous changes to the published reference as a change of
  // map coordinates. Gravity, velocities and the prior stay in the local frame.
  // A rejected reference has no matching VI state. Keep the committed
  // transform and integrate directly from the last accepted image.
  if (!v.rejections && !v.bridging) {
    v.local_from_map = Compose(Inverse(CameraFromLocal(last, v.body_from_camera)),
                               Scaled(reference.pose, Scale()));
    v.local_from_map.rotation = Eigen::Quaterniond(v.local_from_map.rotation)
                                    .normalized()
                                    .toRotationMatrix();
  }
  const int64_t start = (v.rejections || v.bridging) ? v.anchor_ns : reference.timestamp;
  const int64_t end = v.PredictionEnd(timestamp);
  const Preintegration* delta;
  // After a covered local restart the new short edge starts at the
  // rejected image. The odometry anchor still precedes that image.
  std::vector<ImuSample> replay_span;
  const bool carry_metric = v.bridge_rebuild && v.metric_history;
  try {
    v.samples = v.imu.Between(start + v.calibration.offset_ns,
                              end + v.calibration.offset_ns);
    // A missing image timestamp never visits the visual failure path.
    // Bound its propagation too, then let visual recovery start a new
    // segment with the previous bias uncertainty but no stale velocity.
    if (end < timestamp) {
      if (!v.playback) v.Publish(last);
      v.SaveRestart();
      v.Reset("visual_timeout");
      return std::nullopt;
    }
    delta = &v.prediction.Get(v.samples, v.imu.noise(), v.method,
                              last.BiasValues(), nullptr, v.GyroResponse());
    if (carry_metric) {
      replay_span = v.imu.Between(
          v.metric_history->LastOutput().value() + v.calibration.offset_ns,
          end + v.calibration.offset_ns);
    }
  } catch (const std::runtime_error&) {
    v.imu_gap = true;
    v.SaveRestart();
    v.Reset("imu_gap");
    return std::nullopt;
  }
  if (!v.playback && (v.velocity_ready || v.bridge_rebuild)) {
    v.Publish(last);
  }
  v.bridge_rebuild = false;
  const auto predicted = inertial::Propagate(last, *delta, v.window.LocalGravity());
  auto pose =
      Compose(CameraFromLocal(predicted, v.body_from_camera), v.local_from_map);
  if (v.metric_history && (v.velocity_ready || carry_metric) &&
      v.metric_history->Anchor()) {
    const State& metric = *v.metric_history->Anchor();
    // Replay at the metric bias. The tracking preintegration above is
    // linearized at the local window's bias and cannot be applied verbatim.
    const auto& packets = carry_metric ? replay_span : v.samples;
    ImuPropagation replay{packets.front(), metric, v.GyroResponse(), v.config.gravity_magnitude};
    for (size_t i = 1; i < packets.size(); ++i) {
      auto packet = packets[i];
      // Interpolated endpoints are private to this prediction.
      packet.interpolated = false;
      if (!replay.Advance(packet)) return std::nullopt;
    }
    const auto& motion = replay.state;
    v.metric_body = CameraPose{motion.Rotation(), motion.Position()};
    v.metric_time = timestamp;
    // Use the relative prediction only. The local BA map does not share
    // the history graph's origin or scale. It retains its own pixel factors.
    if (!carry_metric &&
        UseHistoryMotion(v.config.async_history,
                         v.bridging || v.camera_gap || v.weak_rejection,
                         delta->rotation.angularDistance(Eigen::Quaterniond::Identity()))) {
      const auto relative = Compose(CameraFromLocal(motion, v.body_from_camera),
                                    Inverse(CameraFromLocal(metric, v.body_from_camera)));
      pose = Compose(Scaled(relative, 1. / v.metric_history->DepthScale()),
                     Compose(CameraFromLocal(last, v.body_from_camera), v.local_from_map));
    }
  }
  pose.translation /= Scale();
  // Extrapolating a failed low-support PnP pose doubles its error. In
  // that case check the motion from the last accepted navigation state,
  // with stricter limits than for a normal blind interval.
  if (v.rejections) {
    // A rejected pose is a poor constant-velocity reference during a wrist
    // turn. A covered short IMU prediction can still seed optical flow.
    // CanBridge() separately requires a valid coast before publishing it.
    const bool seed_only = v.RollingShutterTracking() && v.velocity_ready &&
                           timestamp - v.anchor_ns <= kMaxRejectedNs;
    if (v.weak_rejection && v.rejections == 1 &&
        timestamp - v.anchor_ns <= v.RejectionLimit()) {
      v.coast_after_rejection = inertial::CanCoastAfterRejection(
          v.rejections, timestamp - v.anchor_ns, last, *delta, v.RejectionLimit());
      if (!v.coast_after_rejection && !seed_only) return std::nullopt;
    } else if (!seed_only &&
               (Scale() * (pose.Center() - constant_motion.Center()).norm() > .1 ||
                Eigen::AngleAxisd(pose.rotation * constant_motion.rotation.transpose())
                        .angle() > .05)) {
      return std::nullopt;
    }
  }
  // Before speed and gravity are constrained, trust only the gyroscope.
  if (!v.velocity_ready)
    pose.translation = -pose.rotation * constant_motion.Center();
  // A gyro-only seed cannot corroborate translation. Require a short,
  // uninterrupted propagation that agrees with visual constant motion.
  if (v.velocity_ready && !v.rejections && !v.bridging && timestamp > reference.timestamp &&
      timestamp - reference.timestamp <= (v.moving_bias ? 110000000 : 100000000) &&
      Scale() * (pose.Center() - constant_motion.Center()).norm() < .05 &&
      Eigen::AngleAxisd(pose.rotation * constant_motion.rotation.transpose())
              .angle() < .05)
    v.short_prediction = pose;
  return pose;
}

bool OnlineVislam::WeakVisualRejectionPending() const {
  return impl_->weak_rejection && (impl_->bridging || impl_->rejections);
}

bool OnlineVislam::CanBridge() const {
  auto& v = *impl_;
  // Count from the last accepted measurement, never from another prediction.
  // A nearly empty image can pass PnP and still fail the VI inlier
  // check. Permit the same short coast as an empty image, from the last
  // committed state. Predict checks the angular and velocity increments.
  if (v.rejections && !v.coast_after_rejection) return false;
  return v.phase == Impl::Phase::kIdle && v.BridgeCovered();
}

bool OnlineVislam::Impl::BridgeCovered(bool check_motion) {
  if (!initial_alignment || !velocity_ready ||
      window.frames.empty() || samples.empty() ||
      timestamp <= anchor_ns || timestamp - anchor_ns > kMaxBlindNs ||
      samples.front().timestamp != anchor_ns + calibration.offset_ns ||
      samples.back().timestamp != timestamp + calibration.offset_ns)
    return false;
  const auto& edge =
      prediction.Get(samples, imu.noise(), method,
                     window.frames.back().state.BiasValues(), nullptr, GyroResponse());
  if (check_motion && !inertial::CanCoastAfterRejection(
          1, timestamp - anchor_ns, window.frames.back().state, edge, RejectionLimit())) {
    // A 67 ms interval can span more than 0.15 rad during a wrist turn.
    // Keep a rejected observation out of the window. Allow the same bounded
    // inertial bridge only if the visual pose confirms this short prediction.
    if (!config.rolling_shutter.value_or(false) ||
        timestamp - anchor_ns > 80000000 || input.Latest().timestamp != timestamp)
      return false;
    const auto& last = window.frames.back().state;
    const auto predicted = inertial::Propagate(last, edge, window.LocalGravity());
    const auto expected =
        Compose(CameraFromLocal(predicted, body_from_camera), local_from_map);
    const auto& measured = input.Latest().pose;
    if (!((predicted.Velocity() - last.Velocity()).norm() <= 1. &&
          (expected.Center() - calibration.scale * measured.Center()).norm() < .03 &&
          Eigen::AngleAxisd(expected.rotation * measured.rotation.transpose())
                  .angle() < .035))
      return false;
  }
  // The inverse whitening matrix is the square root of the preintegrated
  // measurement covariance. Initial velocity/tilt errors are not included,
  // so also impose the independent time limit above.
  const auto root = edge.information.triangularView<Eigen::Lower>().solve(
      Eigen::Matrix<double, 15, 15>::Identity()).eval();
  return root.allFinite() && root.topRows<3>().norm() < .05 &&
         root.middleRows<3>(6).norm() < .10;
}

size_t OnlineVislam::RecoverHistoryTracks(StereoFrame& frame,
                                          const LocalMapSnapshot& map,
                                          const cv::Mat& allowed_mask) {
  auto& v = *impl_;
  if (!v.metric_history || !v.metric_body || v.config.online_calibration ||
      v.metric_time != frame.timestamp ||
      frame.timestamp != v.timestamp || !CanBridge())
    return 0;
  const auto& budget = v.config.tracking_budget;
  const auto limit = std::min<size_t>(budget.max_observations,
      frame.observations.size() + budget.max_local_additions);
  if (frame.observations.size() >= limit) return 0;
  const auto prediction = Inverse(Compose(*v.metric_body, v.body_from_camera));
  const auto hits =
      v.metric_history->TrackRecent(frame.id, frame.timestamp, prediction);
  // The fitted 3-D positions stay in the history graph. Only fresh pixels
  // are bound to landmarks in this version of the local map.
  const auto added = inertial::AppendHistoryTracks(frame, map, hits, limit, allowed_mask);
  v.history_tracks += added;
  return added;
}

bool OnlineVislam::RecoverTranslation(StereoFrame& frame,
                                      const LocalMapSnapshot& map) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kIdle || frame.timestamp != v.timestamp ||
      !v.short_prediction || v.translation_recovered)
    return false;
  v.translation_recovered = RecoverViTranslation(
      frame, *v.short_prediction, Scale(), [&](const auto& pose, const auto& obs) {
        return v.factory->Inlier(pose, obs, {map.Point(obs.point)}, 2.5);
      });
  return v.translation_recovered;
}

void OnlineVislam::RefineTracking(StereoFrame& frame,
                                  const LocalMapSnapshot& map) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kIdle || frame.timestamp != v.timestamp ||
      !v.velocity_ready || v.samples.empty() || v.window.frames.empty() ||
      frame.observations.size() < 8 || v.rejections || frame.status == "relocalized")
    return;
  const auto& last = v.window.frames.back().state;
  const auto& edge =
      v.prediction.Get(v.samples, v.imu.noise(), v.method, last.BiasValues(),
                       nullptr, v.GyroResponse());
  // After an IMU gap, a high PnP inlier count alone cannot establish
  // metric translation. Keep the normal joint fit and acceptance gates.
  bool conflict = v.MetricMonocular() && v.RecentReceiver() &&
                  v.short_prediction && !v.translation_recovered &&
                  DenseViTranslationConflict(frame, *v.short_prediction, Scale());
  if (v.config.vehicle_motion && !v.translation_recovered && edge.dt <= .15) {
    // Distant road features admit large translations with almost unchanged
    // pixel error. Immediately after an outage constant visual motion can
    // share the PnP error. Compare with the *new* covered interval only.
    const auto state = inertial::Propagate(last, edge, v.window.LocalGravity());
    auto prediction = Compose(CameraFromLocal(state, v.body_from_camera), v.local_from_map);
    prediction.translation /= Scale();
    conflict |= DenseViTranslationConflict(frame, prediction, Scale());
    // Weak parallax on the horizon can make a dense PnP fit effectively
    // blind to translation. The inertial trial still has to retain the
    // original pixels and the support from mature map points.
    if (frame.ground_velocity && Scale() * (frame.pose.Center() - prediction.Center()).norm() > .015)
      conflict = true;
  }
  if (!conflict && !v.bridging && !v.camera_gap &&
      frame.observations.size() >= (v.config.monocular ? 40u : 30u) &&
      edge.rotation.angularDistance(Eigen::Quaterniond::Identity()) < .10)
    return;
  if (!CanBridge()) return;
  const auto prior = inertial::TrackingPrior(last, edge, v.window.LocalGravity());
  if (!prior) return;
  inertial::WindowGeometry geometry;
  geometry.factory = v.factory.get();
  geometry.body_from_camera = v.body_from_camera;
  geometry.scale = Scale();
  v.tracking = inertial::RefineTrackingPose(*prior, geometry, v.local_from_map,
                                            map, v.anchors, frame);
}

std::optional<ViFlow> OnlineVislam::PredictNextFlow(int target,
                                                       int64_t timestamp) {
  auto& v = *impl_;
  // Monocular depth is inferred from temporal flow. Using a speculative LK
  // seed only when playback falls behind makes the measurements depend on
  // CPU load. Always use the accepted VI state for the next mono exposure.
  if (v.config.monocular || v.config.async_history ||
      v.config.deterministic_vi_replay)
    return std::nullopt;
  if (!v.playback || !v.velocity_ready || v.rejections || v.bridging || v.samples.empty() ||
      v.config.temporal_orb_check || v.phase != Impl::Phase::kPrepared ||
      !v.playback->HasReached(timestamp + v.calibration.offset_ns))
    return std::nullopt;
  const auto& frame = v.input.Latest();
  if (target != frame.id + 1 || frame.status == "relocalized")
    return std::nullopt;
  const auto& last = v.window.frames.back().state;
  CameraPose pose;
  try {
    const auto& edge =
        v.prediction.Get(v.samples, v.imu.noise(), v.method, last.BiasValues(),
                         nullptr, v.GyroResponse());
    auto state = inertial::Propagate(last, edge, v.window.LocalGravity());
    const auto current = BodyState(
        Compose(Scaled(frame.pose, Scale()), Inverse(v.local_from_map)),
        v.body_from_camera);
    state.SetPose(current.Rotation(), current.Position());
    const auto packets = v.imu.Between(frame.timestamp + v.calibration.offset_ns,
                                       timestamp + v.calibration.offset_ns);
    const auto integrate = v.method == PreintegrationMethod::kTangent
                               ? TangentPreintegrate : Preintegrate;
    const auto response = v.GyroResponse();
    const auto future = response.isIdentity(0.)
                            ? integrate(packets, v.imu.noise(), state.BiasValues())
                            : PreintegrateWithGyroResponse(
                                  packets, v.imu.noise(), state.BiasValues(),
                                  v.method, response);
    const auto next = inertial::Propagate(state, future, v.window.LocalGravity());
    pose = Scaled(Compose(CameraFromLocal(next, v.body_from_camera),
                          v.local_from_map), 1. / Scale());
  } catch (const std::runtime_error&) {
    return std::nullopt;  // The normal tracking path handles IMU gaps.
  }
  ViFlow flow;
  flow.target = target;
  const auto& rig = v.factory->geometry()->workingModel()->rig();
  for (const auto& obs : frame.observations) {
    if (flow.source.size() >= size_t(v.config.tracking_budget.max_observations))
      break;
    flow.source.push_back(obs);
    const auto& point = v.input.points.at(obs.point);
    Eigen::Vector2d pixel;
    if (rig.ProjectLeft(pose.Transform(point.position), pixel) &&
        (pixel - Eigen::Vector2d(obs.pixel.x, obs.pixel.y)).norm() < 120)
      flow.predictions.emplace_back(pixel.x(), pixel.y());
    else
      flow.predictions.emplace_back(-1.f, -1.f);
  }
  return flow;
}

int OnlineVislam::ReleasedKeyframe() const { return impl_->released_keyframe; }

std::vector<int> OnlineVislam::ActiveFrames() const {
  std::vector<int> ids;
  for (const auto& f : impl_->window.frames) ids.push_back(f.id);
  return ids;
}

void OnlineVislam::ProtectObservations(std::vector<int>& hosts) const {
  for (const auto& frame : impl_->window.boundary) hosts.push_back(frame.id);
  for (const auto& frame : impl_->startup) hosts.push_back(frame.id);
  for (const auto& frame : impl_->window.frames)
    if (frame.keyframe) hosts.push_back(frame.id);
}

void OnlineVislam::Prepare(LocalMappingBackend& backend) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kIdle)
    throw std::logic_error("Duplicate VI preparation");
  v.released_keyframe = -1;
  v.phase = Impl::Phase::kPrepared;
  auto& input = v.input;
  input.token = backend.CurrentToken();
  if (v.samples.empty()) return;
  const auto map = backend.Read();
  // Use the same map revision for the backward PnP history as for the
  // forward poses. Bootstrap refreshes every pose before calibration.
  if (v.config.monocular && v.startup.size() == 1) {
    const int end = v.startup.front().id;
    int begin = end;
    while (begin > 0 && map.frames.at(begin - 1).status == "mono_verified")
      --begin;
    if (begin != end) {
      v.startup.insert(v.startup.begin(), end - begin, StereoFrame{});
      for (int i = begin; i < end; ++i) {
        v.startup[i - begin].id = i;
        v.startup[i - begin].timestamp = map.frames.at(i).timestamp;
      }
    }
  }
  // Copy only retained measurements, their positions and two posting-list
  // predicates. Observer lists, aliases and map references stay on the owner.
  const auto capture = [&](int id) {
    input.frames.try_emplace(id, map.frames.at(id));
  };
  capture(input.token.reference_frame);
  if (input.Latest().status == "imu_bridge") return;
  if (v.config.vehicle_motion && v.config.monocular && v.initial_alignment)
    inertial::SeedVisualGap(v.window, map.frames, v.imu, v.calibration.offset_ns);
  for (const auto& f : v.window.frames) capture(f.id);
  for (const auto& f : v.startup) capture(f.id);
  for (const auto& [id, f] : input.frames) {
    for (const auto& obs : f.observations) {
      auto [slot, inserted] = input.points.try_emplace(obs.point);
      if (!inserted) continue;
      auto& point = slot->second;
      point.position = map.points.at(obs.point).position;
      point.depth_information = map.points.at(obs.point).depth_information;
      if (!v.initial_alignment) continue;
      const auto observers = backend.BoundedObservers(obs.point, 128);
      point.single = observers && observers->size() == 1;
      point.two_view = v.config.monocular && observers && observers->size() == 2;
      point.external =
          !observers ||
          std::any_of(observers->begin(), observers->end(), [&](int other) {
            return map.frames.at(other).keyframe && !input.frames.count(other);
          });
    }
  }
  // Resolve measurements again on the owner so map fusion, culling and
  // asynchronous pose corrections cannot leave stale point references.
  for (const auto& view : v.window.boundary) {
    const auto& f = map.frames.at(view.id);
    auto& snapshot = input.fixed.emplace_back();
    snapshot.id = view.id;
    snapshot.pose = f.pose;
    const auto offset = v.boundary_offsets.find(view.id);
    if (offset != v.boundary_offsets.end()) snapshot.pose.translation -= offset->second;
    if (!f.keyframe || f.local_ba_retired) continue;
    for (const auto& obs : f.observations)
      if (input.points.count(obs.point) &&
          view.measurements.count(inertial::MeasurementKey(obs)))
        snapshot.observations.push_back(obs);
  }
}

void OnlineVislam::Solve(const std::function<void()>& checkpoint) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kPrepared)
    throw std::logic_error("VI solve requires a prepared window");
  v.phase = Impl::Phase::kSolved;
  if (v.samples.empty()) return;
  auto& map = v.input;
  const auto& frame = map.Latest();
  if (v.camera_gap || frame.status == "imu_bridge" || frame.status == "imu_supported")
    v.BeginRecovery(frame.id);
  if (frame.status == "imu_bridge") {
    // No visual evidence. Keep the entire accepted window, QR prior and
    // original IMU anchor intact. The next observed frame gets one edge
    // over the complete interval, including every intervening packet.
    v.bridging = true;
    v.history.clear();
    v.Record("imu_bridge", map.token);
    return;
  }
  if (frame.status == "relocalized" || frame.timestamp != v.timestamp) {
    v.Reset("discontinuity");
    return;
  }
  if (!v.initial_alignment) {
    try {
      v.Bootstrap(map, checkpoint);
    } catch (const std::runtime_error&) {
      v.Reset("calibration_gap");
    }
    return;
  }
  auto& window = v.window;
  // A single rigid map correction is absorbed in Predict. Do not overwrite
  // a large non-rigid loop correction with the old linearization.
  for (const auto& f : window.frames) {
    const auto pose =
        Compose(CameraFromLocal(f.state, v.body_from_camera), v.local_from_map);
    const auto& mapped = map.frames.at(f.id).pose;
    if ((pose.Center() - Scale() * mapped.Center()).norm() > .1 ||
        Eigen::AngleAxisd(pose.rotation * mapped.rotation.transpose()).angle() >
            .05) {
      v.Reset("map_changed");
      return;
    }
  }
  // Check coverage before transferring the sample vector to the trial
  // window. A sparse image in an existing outage is only a candidate for
  // recovery. Its pose must not become a restart anchor on rejection.
  // A weak image can reach PnP and then fail the joint inlier test. It
  // must be eligible for the same bounded outage as an empty image, even
  // on the very first rejection. Test at the last accepted anchor so a
  // background solve finishing late cannot shorten the blind interval.
  const bool covered_outage =
      !v.rejections && v.metric_history &&
      v.metric_history->LastOutput() == v.anchor_ns &&
      v.RecentFit(v.anchor_ns) &&
      v.metric_time == v.timestamp && v.BridgeCovered(!v.bridging);
  const bool was_stationary = window.frames.back().stationary;
  // A joint solve can retire pixels, IMU intervals and QR columns before
  // the visual gate runs. Retain the entire last accepted state until then.
  auto committed = window;
  const auto old_schedule = v.schedule;
  auto& last = window.frames.back().state;
  auto& current = window.frames.emplace_back();
  current.id = frame.id;
  current.ground_velocity = frame.ground_velocity;
  current.visual_index = committed.frames.back().VisualIndex() + 1;
  current.keyframe = frame.keyframe;
  current.from_previous = std::move(v.samples);
  current.integration = std::move(v.prediction);
  current.state =
      BodyState(Compose(Scaled(frame.pose, Scale()), Inverse(v.local_from_map)),
                v.body_from_camera);

  try {
    const auto& d = current.integration.Get(
        current.from_previous, v.imu.noise(), v.method, last.BiasValues(),
        nullptr, v.GyroResponse());
    const double span = d.dt;
    if (!v.velocity_ready && !window.restart_velocity)
      last.Velocity() = window.InitialVelocity(last, current.state, d, window.gravity_magnitude);
    const auto prediction = inertial::Propagate(last, d, window.LocalGravity());
    current.state.Velocity() = prediction.Velocity();
    const Vector3 predicted_speed = current.state.Velocity();
    current.state.BiasValues() = last.BiasValues();
    current.stationary = v.Stationary(frame, last);
    // Keep every image and interval, including ordinary frames. Resets,
    // weak tracking and ZUPT transitions need the full joint correction.
    const bool due =
        v.cadence.JointDue(frame.timestamp, v.config.vislam_window_hz);
    const double prediction_angle =
        Eigen::AngleAxisd(current.state.Rotation() * prediction.Rotation().transpose())
            .angle();
    // The history starts at the right endpoint of this edge. Its own
    // preintegrations start strictly later. On the first covered edge
    // after an IMU cut use the measured two-view motion and that edge's
    // acceleration. Never carry a speed across the cut.
    if (v.config.vehicle_motion && v.config.monocular && !v.receiver &&
        !v.recovering && !v.bridging && !v.rejections && !v.camera_gap &&
        span <= .2 && predicted_speed.norm() > 1.5 &&
        (v.velocity_ready ||
         (!window.restart_velocity && prediction_angle < .01 &&
          frame.status != "imu_supported" && frame.status != "relocalized" &&
          map.HasMatureSupport(40))))
      map.entry_speed = predicted_speed.norm();
    // Fresh two-view points can conceal a sparse set of independent
    // constraints. When PnP also disagrees with the gyro, solve jointly
    // first so the single retry can refit after rejecting outliers.
    const bool weak_rotation = v.config.monocular && v.RollingShutterTracking() &&
                               v.velocity_ready && prediction_angle > .01 &&
                               !map.HasMatureSupport(40);
    // Do not let a slow joint solve starve the IMU of fresh anchors. At
    // most two consecutive conditional updates, never skip a ZUPT transition.
    const bool required = v.rejections || v.bridging || v.camera_gap ||
                          frame.status == "imu_supported" ||
                          d.rotation.angularDistance(Eigen::Quaterniond::Identity()) > .10 ||
                          !v.velocity_ready ||
                          current.stationary != was_stationary || weak_rotation;
    // Keep the monocular prior independent of replay latency. The IMU
    // publisher runs independently while the window follows sensor time.
    bool joint = due || required;
    if (v.config.deterministic_vi_replay) {
      // Use the same measurement set with or without GUI/receiver work.
      joint = due || required;
    } else if (v.realtime_fisheye) {
      if (v.config.vislam_window_hz >= 10 && span < .08)
        joint = v.load.Joint(due, required);
    } else if (!v.config.monocular && !required && v.playback &&
               v.config.vislam_window_hz &&
               !window.stats.latest_only &&
               v.playback->PredictionAgeNs() > 100000000) {
      joint = false;
    }
    v.catch_up = due && !joint;
    // A conditional solve may retire rows and move the prior before the
    // visual gate runs. Retry from the original window and map snapshot,
    // without consuming the IMU interval or the stationary sample twice.
    std::optional<inertial::WindowFrame> retry_frame;
    if (v.rejections && window.rig) window.rig = v.committed_rig;
    const bool trial =
        !v.rejections && !v.bridging && frame.status != "imu_supported" && window.rig &&
        v.schedule.Prepare(v.config, d, current, last,
                           joint && v.velocity_ready, *window.rig);
    // Only the new frame differs from the rollback snapshot. Copy the
    // full window a second time only if we actually retry the solve.
    // After a weak image the old prior can pull newly recovered map
    // matches out of the pixel gate. Only consider an independent trial
    // when the visual pose agrees with the full IMU interval from the
    // last accepted state. Never re-anchor to a rejected camera pose.
    const bool recovery = (v.config.monocular || v.RollingShutterTracking()) &&
        v.config.async_history &&
        v.bridging && covered_outage && !window.rig && !v.translation_recovered &&
        frame.status != "imu_supported" && committed.frames.size() > 1 &&
        v.timestamp - v.anchor_ns <= kRestartVelocityNs &&
        (current.state.Position() - prediction.Position()).norm() < .02 &&
        prediction_angle < .01;
    ViRetryLimits retry_limits;
    const bool ground_track = current.ground_velocity && v.velocity_ready &&
        !v.translation_recovered && span < .201 && prediction_angle < .02 &&
        (prediction.Position() - current.state.Position()).norm() < .08 &&
        frame.status == "tracking";
    if ((v.RollingShutterTracking() || ground_track) && v.velocity_ready && !v.translation_recovered &&
        frame.status != "imu_supported") {
      retry_limits = ViRetryLimits::ForMotion(
          v.config.monocular, span, (current.state.Position() - prediction.Position()).norm(),
          prediction_angle, v.bridging && covered_outage,
          committed.frames.size() > 1 && (ground_track || covered_outage || (v.rejections && span < .2)));
      if (committed.frames.size() < 2) retry_limits.reanchor = false;
    }
    const bool release_depth = v.ReleaseDepth();
    auto vehicle_scale = std::exchange(v.pending_vehicle_scale, std::nullopt);
    if (v.receiver || v.RecentReceiver()) vehicle_scale.reset();
    const bool scale_trial = !trial && (release_depth || vehicle_scale);
    if (trial || !joint || recovery || scale_trial || retry_limits.Eligible() || ground_track)
      retry_frame.emplace(current);
    const auto start = std::chrono::steady_clock::now();
    const double budget = v.config.vislam_solve_budget_ms;
    const bool refit = scale_trial && v.TryMetricRefit(
        vehicle_scale ? std::optional<double>(vehicle_scale->ratio) : std::nullopt);
    map.road_refit = refit && vehicle_scale && vehicle_scale->road;
    const char* error = v.SolveCurrent(joint || refit, budget, checkpoint);
    if (refit && !vehicle_scale && !error &&
        (!v.gnss_added ||
         window.gnss->through_ns != v.receiver->seed.last_gnss_ns))
      error = "missing_scale_bracket";
    const auto& evidence = v.gate_evidence;
    const auto& votes = evidence.tracks;
    const bool reanchor = recovery && v.gate == "inliers" &&
        evidence.displacement < .02 && evidence.angle < .01 && evidence.cells >= 2 &&
        votes.remaining >= 15 && votes.mature_inliers >= 15 &&
        3 * votes.mature_inliers >= 2 * votes.checked;
    auto retry = v.gate == "inliers" && !v.rejected_tracks.empty()
        ? retry_limits.Decide(votes, evidence.cells, evidence.spread,
                              evidence.displacement, evidence.angle, v.bridging)
        : ViRetry::kNone;
    // A ground-constrained joint step may shift the whole map relative
    // to PnP. Allow a single refit on well-supported mature tracks. It
    // starts at the committed prior and passes the usual gates again.
    if (ground_track && v.gate == "inliers" && !v.rejected_tracks.empty() &&
        votes.mature_inliers >= 20 && votes.remaining >= 20 && evidence.cells >= 2 &&
        3 * votes.mature_inliers >= 2 * votes.checked &&
        evidence.displacement < .075 && evidence.angle < .012)
      retry = ViRetry::kRefit;
    if (error && retry_frame &&
        (trial || v.solve_stats.latest_only || reanchor || scale_trial || retry != ViRetry::kNone) &&
        !v.solve_stats.timed_out) {
      const double elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      if (!budget || elapsed < budget) {
        const auto first = v.solve_stats;
        // Reuse the exact IMU edge and require the usual inlier gate.
        // On failure the rollback below restores even the original QR prior.
        if (refit) {
          map.ScaleActive(1. / map.scale_update);
          map.scale_update = 1.;
          map.solved_points.clear();
          map.solved_poses.clear();
        }
        v.retry_reanchored = reanchor || retry == ViRetry::kReanchor;
        window = v.retry_reanchored
            ? inertial::RetryFromAccepted(
                  committed, v.RestartPrior(committed).CovarianceAt(v.anchor_ns, v.imu.noise()))
            : committed;
        window.frames.push_back(std::move(*retry_frame));
        if (window.rig) window.rig = v.committed_rig;
        v.rig_retry = trial;
        v.joint_retry = !trial;
        // Only trim the private measurement copy. Failed trials cannot
        // retire observations in the map, refresh the anchor or add priors.
        // Keep the independent vote counts from the first attempt visible.
        auto& pixels = v.input.frames.at(frame.id).observations;
        std::vector<Observation> unfiltered;
        if (retry != ViRetry::kNone) {
          v.retry_checked = votes.checked;
          unfiltered.swap(pixels);
          pixels.reserve(unfiltered.size());
          for (const auto& o : unfiltered)
            if (!v.rejected_tracks.count(o.point)) pixels.push_back(o);
          v.retry_removed = unfiltered.size() - pixels.size();
        }
        error = v.SolveCurrent(true, budget ? budget - elapsed : 0, checkpoint);
        if (error && !unfiltered.empty()) pixels.swap(unfiltered);
        v.solve_stats.ceres_ms += first.ceres_ms;
        v.solve_stats.linear_ms += first.linear_ms;
        v.solve_stats.marginalization_ms += first.marginalization_ms;
      }
    }
    if (error) {
      map.solved_poses.clear();
      window = std::move(committed);
      v.schedule = old_schedule;
      // A rejected observation cannot establish a stationary interval.
      v.history.clear();
      constexpr int kRebuildAfter = 3;
      v.weak_rejection = inertial::WeakVisualRejection(
          frame.observations.size(), v.gate, error) || v.low_support;
      if (covered_outage && v.weak_rejection) {
        // The last accepted state, its QR prior and the original blind
        // deadline remain in force. No new anchor or visual information.
        v.bridging = true;
        v.BeginRecovery(frame.id);
        v.Record(error, map.token);
        return;
      }
      ++v.rejections;
      if (v.velocity_ready && v.rejections < kRebuildAfter &&
          v.timestamp - v.anchor_ns < v.RejectionLimit()) {
        v.Record(error, map.token);
        return;
      }
      v.SaveRestart(&predicted_speed, span);
      v.Reset(error);
    }
  } catch (const std::runtime_error&) {
    window = std::move(committed);
    v.SaveRestart();
    v.Reset("invalid_integration");
  }
}

void OnlineVislam::SetGnssInput(std::shared_ptr<const GnssJointInput> input) {
  if (input) impl_->gnss_hold_s = input->settings.coast_after_s;
  impl_->receiver = std::move(input);
  impl_->receiver_fit = {};
  impl_->gnss_added = 0;
}

const GnssJointFit& OnlineVislam::GnssResult() const {
  return impl_->receiver_fit;
}

const char* OnlineVislam::Impl::SolveCurrent(
    bool joint, double budget_ms, const std::function<void()>& checkpoint) {
  gate = "ok";
  gate_evidence = {};
  low_support = false;
  const auto& map = input;
  const auto& frame = map.Latest();
  optimized_points = pixel_factors = fixed_pixels = rejected_pixels = 0;
  held_out = blocked_points = 0;
  observation_hash = 0;
  anchor_current_pixels = mature_current_pixels = 0;
  std::vector<int> ids;
  for (const auto& f : window.frames) ids.push_back(f.id);
  std::unordered_map<int, size_t> slots;
  auto geometry = Geometry(map, window, slots);
  // Keep the bootstrap map until its first joint solve has established
  // a prior. Then release scale-carrying external XYZ only with repeated
  // independent support for metric motion.
  const bool moving_ground = frame.ground_velocity && window.prior && window.frames.size() >= 6 &&
      std::count_if(window.frames.begin(), window.frames.end(), [](const auto& f) {
        return f.ground_velocity && f.ground_velocity->metres_per_second.norm() > .25;
      }) >= 4;
  const bool free_depth = (ReleaseDepth() || moving_ground) && !joint_retry && !rig_retry;
  // External points need actual fixed-pose observations to remain adjustable.
  // Single-view stereo births follow their host and cannot validate its pose.
  std::vector<std::pair<int, size_t>> births;
  std::unordered_set<int> new_points;
  size_t supported = 0;
  for (auto& track : geometry.tracks) {
    const auto& point = map.points.at(track.point);
    const bool external = point.external && !free_depth;
    const auto& views = track.observations;
    if (!external && views.size() == 1 && point.single) {
      births.emplace_back(track.point, views.front().first);
      if (views.front().first == ids.size() - 1) new_points.insert(track.point);
      track.observations.clear();
      continue;
    }
    if (pixel_factors + views.size() >
        static_cast<size_t>(config.local_ba_budget.max_observations)) {
      track.observations.clear();
      continue;
    }
    const auto& budget = config.local_ba_budget;
    const size_t room = budget.max_observations - pixel_factors - views.size();
    track.requires_boundary = external;
    geometry.SelectBoundary(track, window.frames.at(views.back().first).state,
                            room);
    track.fixed =
        !config.bundle_adjustment || (external && track.boundary.empty()) ||
        views.size() + track.boundary.size() < 2 ||
        !geometry.HasDepth(track, window.frames) ||
        optimized_points >= static_cast<size_t>(budget.max_points);
    // A fixed monocular XYZ would impose the scale used to triangulate
    // it. Keep such tracks for PnP and for validating the new pose.
    if (free_depth && track.fixed) {
      track.observations.clear();
      continue;
    }
    if (!track.fixed) {
      ++optimized_points;
      pixel_factors += track.boundary.size();
    }
    pixel_factors += views.size();
    if (views.back().first == ids.size() - 1) ++supported;
  }
  if (supported < 6) return "weak_visual";
  if (window.rig && supported < 30)
    window.rig->rotation = window.rig->translation = window.rig->clock = false;
  joint = joint || supported < 30;
  if (config.vi_relative_covariance) geometry.relative = &input.relative;
  gnss_added = 0;
  if (receiver && velocity_ready) {
    std::vector<int64_t> times;
    for (int id : ids) times.push_back(map.frames.at(id).timestamp);
    receiver_fit.incoming_prior = window.prior &&
                                  window.prior->gnss.has_value() &&
                                  window.gnss && window.gnss->retired > 0;
    gnss_added = inertial::GnssWindow(*receiver, times).Attach(window);
    if (gnss_added) joint = true;
    receiver_fit.status = gnss_added ? "vi_rejected" : "insufficient_brackets";
    if (window.gnss) {
      receiver_fit.epochs = static_cast<int>(window.gnss->rows.size());
      receiver_fit.yaw_active = inertial::GnssWindow::HeadingObservable(window);
      receiver_fit.satellites = 0;
      for (const auto& row : window.gnss->rows)
        receiver_fit.satellites +=
            static_cast<int>(row.epoch->satellites.size());
    }
  }
  const bool solved = window.Solve(
      imu.noise(), method, &geometry, config.ba_iterations.value_or(8),
      budget_ms, checkpoint,
      joint ? inertial::WindowUpdate::kJoint : inertial::WindowUpdate::kLatest,
      playback ? config.backend_threads : 1, GyroResponse());
  solve_stats = window.stats;
  if (!solved) return "solver_rejected";

  held_out = geometry.held_out;
  blocked_points = geometry.blocked_points;
  rejected_pixels = geometry.rejected;
  optimized_points = pixel_factors = 0;
  // Fingerprint actual post-rejection rows, including point reassociation.
  // This is diagnostic only, never a substitute for the map token.
  observation_hash = 14695981039346656037ULL;
  const auto mix = [&](uint64_t value) {
    observation_hash = (observation_hash ^ value) * 1099511628211ULL;
  };
  const bool count_matches = !anchor_groups.empty() || !mature_groups.empty();
  for (const auto& t : geometry.tracks) {
    if (t.observations.empty()) continue;
    mix(t.point);
    mix(t.fixed);
    for (const auto& [i, o] : t.observations) {
      mix(ids.at(i));
      const auto key = inertial::MeasurementKey(o);
      mix(key);
      // Count only retained rows at this exposure, once, after any retries.
      // Earlier observations of the same landmark do not qualify.
      if (count_matches && ids[i] == frame.id && o.binding) {
        anchor_current_pixels +=
            std::binary_search(anchor_groups.begin(), anchor_groups.end(), key);
        mature_current_pixels +=
            std::binary_search(mature_groups.begin(), mature_groups.end(), key);
      }
    }
    if (!t.fixed)
      for (const auto& [i, o] : t.boundary) {
        mix(map.fixed.at(i).id);
        mix(inertial::MeasurementKey(o));
      }
    pixel_factors += t.observations.size();
    if (!t.fixed) {
      ++optimized_points;
      fixed_pixels += t.boundary.size();
      pixel_factors += t.boundary.size();
    }
  }
  std::vector<std::pair<int, CameraPose>> poses;
  std::vector<VislamPointUpdate> points;
  const size_t begin = solve_stats.latest_only ? ids.size() - 1 : 0;
  for (size_t i = begin; i < ids.size(); ++i) {
    const auto pose =
        Scaled(Compose(CameraFromLocal(geometry.solved[i], geometry.body_from_camera),
                       local_from_map),
               1. / calibration.scale);
    poses.emplace_back(ids[i], pose);
  }
  const auto map_from_local = Inverse(local_from_map);
  std::unordered_set<int> next_anchors;
  for (const auto& t : geometry.tracks) {
    if (solve_stats.latest_only || t.fixed || t.observations.empty()) continue;
    VislamPointUpdate update{
        t.point, map_from_local.Transform(t.position) / calibration.scale};
    if (t.depth_information < 1.f) {
      DepthEvidence evidence;
      for (auto it = t.observations.rbegin(); it != t.observations.rend(); ++it) {
        const size_t i = it->first;
        if (map.frames.at(ids.at(i)).keyframe)
          evidence.Add(*factory, poses.at(i).second, it->second, update.position);
      }
      for (const auto& [i, pixel] : t.boundary)
        evidence.Add(*factory, map.fixed.at(i).pose, pixel, update.position);
      const float weight = evidence.Information(t.depth_information);
      if (weight > t.depth_information) update.promoted_information = weight;
    }
    // The next tracker may use depth supported by two separated BA
    // keyframes. Repeated pixels at rest and new ordinary-frame pairs
    // cannot certify a landmark. Keep only IDs, never stale XYZ values.
    if (update.promoted_information.value_or(t.depth_information) >= .5f) {
      std::optional<Vector3> first;
      const auto separated = [&](const CameraPose& pose) {
        const Vector3 ray = (update.position - pose.Center()).normalized();
        if (!first) first = ray;
        return (ray - *first).squaredNorm() >= .01 * .01;
      };
      for (const auto& [i, obs] : t.observations)
        if (map.frames.at(ids[i]).keyframe && separated(poses[i].second)) {
          next_anchors.insert(t.point);
          break;
        }
      for (const auto& [i, obs] : t.boundary)
        if (separated(map.fixed.at(i).pose)) {
          next_anchors.insert(t.point);
          break;
        }
    }
    points.push_back(update);
  }
  if (solve_stats.latest_only) optimized_points = 0;
  for (const auto& [id, i] : births) {
    if (i < begin) continue;
    const auto pc =
        map.frames.at(ids[i]).pose.Transform(map.points.at(id).position);
    points.push_back({id, Inverse(poses[i - begin].second).Transform(pc)});
  }

  const auto& fused = poses.back().second;
  const auto& model = *factory->geometry()->workingModel();
  ViInlierCoverage coverage(model.width(), model.height());
  rejected_tracks.clear();
  const bool allow_retry = RollingShutterTracking() || frame.ground_velocity.has_value();
  ViVisualSupport votes;
  for (const auto& obs : frame.observations) {
    if (new_points.count(obs.point)) continue;
    const auto& track = geometry.tracks.at(slots.at(obs.point));
    const Vector3 p =
        map_from_local.Transform(track.position) / calibration.scale;
    const bool two_view = map.points.at(obs.point).two_view;
    const bool reliable = track.depth_information >= .5f || anchors.count(obs.point);
    const bool used = !track.observations.empty() &&
                      track.observations.back().first == ids.size() - 1;
    const bool inlier = factory->Inlier(fused, obs, {p}, 2.5);
    votes.Observe(two_view, reliable, used, inlier);
    if (allow_retry && !two_view && !inlier) rejected_tracks.insert(obs.point);
    if (!two_view && reliable && used && inlier) coverage.Add(obs.pixel);
  }
  const auto inliers = votes.inliers, checked = votes.checked;
  const auto remaining = votes.remaining;
  // A joint update can shift the whole local map while retaining a
  // well-constrained inter-frame displacement. Check the short IMU
  // prediction in the same gauge as the optimized reference pose.
  const auto agrees_with_motion = [&] {
    if (!short_prediction || solve_stats.latest_only || poses.size() < 2 ||
        translation_recovered)
      return false;
    const auto& reference = poses[poses.size() - 2];
    if (reference.first != frame.id - 1) return false;
    return ConsistentViMotion(map.frames.at(reference.first).pose, *short_prediction,
                              reference.second, fused, calibration.scale);
  };
  double displacement =
      calibration.scale * (frame.pose.Center() - fused.Center()).norm();
  const double angle = Eigen::AngleAxisd(frame.pose.rotation *
                                         fused.rotation.transpose()).angle();
  const bool motion_ok = agrees_with_motion();
  // A ground refit can move the reference together with the current
  // pose. Compare the two *increments* only after independent gyro,
  // velocity and mature map support checks. A solitary jumping pose
  // still has to pass the absolute translation gate.
  if (motion_ok && frame.ground_velocity && votes.mature_inliers >= 24 &&
      4 * votes.mature_inliers >= 3 * checked && coverage.cells() >= 3 &&
      displacement < .25 && angle < .012) {
    const auto& before = map.frames.at(frame.id - 1);
    const auto& after = poses[poses.size() - 2].second;
    const auto& start = geometry.solved.at(geometry.solved.size() - 2);
    const auto& end = geometry.solved.back();
    const double dt = (frame.timestamp - before.timestamp) * 1.e-9;
    const Vector3 step = end.Rotation().transpose() * (end.Position() - start.Position());
    const auto& ground = *frame.ground_velocity;
    if (dt > 0. && dt < .15 && (step.head<2>() - dt * ground.metres_per_second).norm() <
        .012 + 3. * dt * ground.sigma) {
      const auto pnp = Compose(frame.pose, Inverse(before.pose));
      const auto optimized = Compose(fused, Inverse(after));
      displacement = calibration.scale * (pnp.Center() - optimized.Center()).norm();
    }
  }
  const bool strong = config.monocular && remaining >= 40 && inliers >= 40 &&
                      inliers * 4 >= checked * 3 &&
                      (displacement < .04 ||
                       (motion_ok && inliers >= 60 && inliers * 5 >= checked * 4));
  // A large batch of new, still uncertain depths can fail the ratio test
  // together. Keep the accepted joint solve only with independent short
  // IMU motion and spatially distributed mature inliers.
  const bool rescued = config.monocular && (config.async_history || moving_bias) && !strong &&
      inliers * 10 < checked * 9 &&
      coverage.SupportsUpdate(inliers, checked, remaining, displacement, angle, motion_ok);
  gate_evidence = {votes, displacement, angle, coverage.cells(), motion_ok, rescued,
                   coverage.SpansArea()};
  if (remaining < 6)
    gate = "support";
  // Two-view depths are still uncertain when the platform leaves a long
  // stop. Require substantial retained support and a tight metric innovation
  // before allowing a higher outlier fraction for those monocular tracks.
  else if (inliers * 10 < checked * 9 && !strong && !rescued)
    gate = "inliers";
  else if (displacement > .1)
    gate = "translation";
  else if (gate_evidence.angle > .05)
    gate = "rotation";
  if (gate != "ok") {
    // Stereo births and unverified matches do not provide independent
    // pose support. Never excuse a strong pose conflict on this basis.
    const bool sparse = checked < 60 && inliers < 40 &&
                        displacement < .04 && angle < .02;
    const bool coast = config.monocular && config.async_history &&
        coverage.SupportsCoast(inliers, checked, displacement, angle, motion_ok, bridging);
    const bool weak_scene = RollingShutterTracking() && initial_alignment &&
        (gate == "support" || gate == "inliers") && timestamp - anchor_ns <= kMaxBlindNs &&
        (votes.SparseConflict(coverage.cells(), displacement, angle, bridging) ||
         (bridging && votes.WeakRecovery(displacement, angle)));
    const bool declining = config.monocular && RollingShutterTracking() &&
                           votes.DecliningMonoSupport(displacement, angle);
    low_support = RecentFit(anchor_ns) &&
                  ((gate == "inliers" && (sparse || coast || declining)) || weak_scene);
    return "visual_rejected";
  }
  if (window.rig && window.rig->OffsetNs() != calibration.offset_ns) {
    // Rebuild only live edges. The QR prior carries the clock derivative
    // of retired edges, which must never re-enter as raw IMU factors.
    const auto shift = window.rig->OffsetNs();
    // Validate the longer graph before committing a new clock. Its
    // earliest exposure can still border an outage long after the short
    // window retired that edge. Retry with calibration frozen on failure.
    if (metric_history && !metric_history->CoversClock(timestamp, shift))
      return "clock_coverage";
    try {
      imu.At(timestamp + shift);
      for (size_t i = 1; i < window.frames.size(); ++i) {
        auto& f = window.frames[i];
        if (f.from_previous.empty()) continue;
        const auto start = map.frames.at(window.frames[i - 1].id).timestamp;
        const auto stop = map.frames.at(f.id).timestamp;
        f.from_previous = imu.Between(start + shift, stop + shift);
        f.integration.Get(f.from_previous, imu.noise(), method,
                          window.frames[i - 1].state.BiasValues(), nullptr,
                          GyroResponse());
      }
    } catch (const std::runtime_error&) {
      return "clock_coverage";
    }
  }
  if (input.relative.from >= 0) {
    const auto& i = geometry.solved.at(geometry.solved.size() - 2);
    const auto& j = geometry.solved.back();
    input.from_body_to_reference =
        Compose(Inverse({i.Rotation(), i.Position()}), {j.Rotation(), j.Position()});
  }
  input.anchors = std::move(next_anchors);
  input.solved_poses = std::move(poses);
  input.solved_points = std::move(points);
  if (input.scale_update != 1.) {
    // PnP-only depths and tracks outside the BA budget must be updated
    // with their cameras, or the next image immediately restores the old scale.
    std::unordered_set<int> adjusted;
    for (const auto& point : input.solved_points) adjusted.insert(point.id);
    for (const auto& [id, point] : input.points)
      if (!adjusted.count(id))
        input.solved_points.push_back({id, point.position});
  }
  if (gnss_added) {
    receiver_fit.solve_ms =
        solve_stats.ceres_ms + solve_stats.marginalization_ms;
    receiver_fit.pixels = static_cast<int>(pixel_factors);
    receiver_fit.points = static_cast<int>(optimized_points);
  }
  return nullptr;
}

void OnlineVislam::Commit(LocalMappingBackend& backend,
                          OnlineOdometryBridge* odometry) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kSolved)
    throw std::logic_error("VI commit requires a completed solve");
  v.phase = Impl::Phase::kCommitted;
  auto& input = v.input;
  if (input.metric_scale) {
    const auto map = backend.Read();
    const double s = *input.metric_scale;
    StereoGraphGeometry metric;
    metric.poses.reserve(map.frames.size());
    metric.anchors.reserve(map.frames.size());
    metric.from_anchors.reserve(map.frames.size());
    for (const auto& frame : map.frames) {
      metric.poses.push_back(Scaled(frame.pose, s));
      metric.anchors.push_back(frame.anchor);
      metric.from_anchors.push_back(Scaled(frame.from_anchor, s));
    }
    metric.points = map.points;
    for (auto& point : metric.points) point.position *= s;
    if (!(s > 0.) || !backend.CommitGlobalGeometry(input.token, metric)) {
      input.metric_scale.reset();
      v.initial_alignment.reset();
      v.calibration.scale = 1.;
      v.velocity_ready = false;
      v.Reset("stale_geometry");
      return;
    }
    v.calibration.scale = 1.;
    if (v.batch_seed) v.batch_seed->calibration = v.calibration;
    input.token = backend.CurrentToken();
    return;
  }
  if (input.solved_poses.empty()) return;
  Vector3 shift = Vector3::Zero();
  if (odometry && input.scale_update != 1.) {
    const auto map = backend.Read();
    // A newer session may have reset the map while this solve was in
    // flight. The regular token check below discards the whole transaction.
    if (map.frames.size() > static_cast<size_t>(input.token.reference_frame))
      shift = input.AnchorMap(map);
  }
  if (!backend.CommitVislamGeometry(input.token, input.solved_poses,
                                    input.solved_points)) {
    input.solved_poses.clear();
    v.Reset("stale_geometry");
    return;
  }
  if (odometry && input.scale_update != 1.) {
    if (v.metric_history) {
      // Re-express the history's local camera centres and depths about
      // the last published centre. The posterior and the archived map
      // are already metric. A delayed fit must still match this revision.
      const Vector3 pivot = v.local_from_map.Transform(input.scale_pivot);
      v.metric_history->LocalRefit(
          {input.scale_update, Matrix3::Identity(), (1. - input.scale_update) * pivot},
          v.body_from_camera.translation);
    }
    v.local_from_map.translation -= v.local_from_map.rotation * shift;
    odometry->Rebase({}, {Matrix3::Identity(), -shift});
  }
  if (!v.solve_stats.latest_only) v.anchors = std::move(input.anchors);
  const auto& gate = v.gate_evidence;
  if (!v.solve_stats.latest_only && gate.tracks.mature_inliers >= 18 && gate.cells >= 3 &&
      gate.displacement < .025 && gate.angle < .015 &&
      gate.tracks.inliers * 10 >= gate.tracks.checked * 9)
    v.local_joint_ns = v.timestamp;
  v.promoted_points = std::count_if(
      input.solved_points.begin(), input.solved_points.end(),
      [](const auto& p) { return p.promoted_information.has_value(); });
  const auto& window = v.window;
  const auto map = backend.Read();
  if (v.config.vehicle_motion && !input.fixed.empty()) {
    // Do this only after the map token has been accepted. A failed trial
    // or a stale snapshot cannot modify a future boundary measurement.
    if (input.scale_update != 1.) {
      for (const auto& f : input.fixed) {
        const auto& original = map.frames.at(f.id).pose;
        v.boundary_offsets[f.id] =
            original.rotation * (f.pose.Center() + shift - original.Center());
      }
    }
    for (auto it = v.boundary_offsets.begin(); it != v.boundary_offsets.end();) {
      if (std::none_of(window.boundary.begin(), window.boundary.end(),
                       [&](const auto& f) { return f.id == it->first; }))
        it = v.boundary_offsets.erase(it);
      else
        ++it;
    }
  }
  if (v.metric_history || v.loops) {
    // The depth comparison must use the same committed geometry as the
    // pose, including points optimized or promoted in this transaction.
    for (const auto& o : input.Latest().observations) {
      auto& dst = input.points.at(o.point);
      const auto& source = map.points.at(o.point);
      dst.position = source.position;
      dst.depth_information = source.depth_information;
    }
  }
  if (window.dropped_id >= 0 && map.frames.at(window.dropped_id).keyframe)
    v.released_keyframe = window.dropped_id;
  // Refit needs the actual post-commit poses, including ordinary frames
  // which followed their anchors. Only copy metadata on eligible frames.
  const int end = input.token.reference_frame;
  const int begin = v.RefitBegin(end);
  if (begin >= 0) {
    const auto copy_pose = [&](int id) {
      auto& f = input.frames[id];
      f.id = id;
      f.status = map.frames.at(id).status;
      f.pose = map.frames.at(id).pose;
      f.timestamp = map.frames.at(id).timestamp;
      f.ground_velocity = map.frames.at(id).ground_velocity;
    };
    for (int id = begin; id <= end; ++id) copy_pose(id);
    for (const auto& f : window.frames)
      if (f.id < begin) copy_pose(f.id);
  }
}

void OnlineVislam::Finish(const std::function<void()>& checkpoint) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kCommitted)
    throw std::logic_error("VI update was not acknowledged");
  v.phase = Impl::Phase::kIdle;
  auto input = std::move(v.input);
  v.input = {};
  if (input.metric_scale) {
    v.CorrectPlayback();
    v.Record("initialized", input.token);
    return;
  }
  if (input.solved_poses.empty()) {
    v.receiver.reset();
    return;
  }
  // Emit only after the snapshot token passed commit. This describes the
  // joint solve, before any optional scale/gravity refit in Finish().
  const auto& report = input.relative;
  if (report.from >= 0) {
    auto& out = v.relative_log;
    const auto& t = input.from_body_to_reference.translation;
    const Eigen::Quaterniond q(input.from_body_to_reference.rotation);
    const auto offset = v.window.rig ? v.window.rig->OffsetNs() : v.calibration.offset_ns;
    out << v.segment << ',' << report.from << ',' << report.to << ','
        << input.frames.at(report.from).timestamp << ',' << v.timestamp << ','
        << offset << ',' << t.x() << ',' << t.y() << ',' << t.z() << ','
        << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ','
        << report.covariance.has_value();
    if (report.covariance) {
      const auto& p = *report.covariance;
      out << ',' << std::sqrt(p.topLeftCorner<3, 3>().trace()) << ','
          << std::sqrt(p.bottomRightCorner<3, 3>().trace());
      for (int r = 0; r < 6; ++r)
        for (int c = r; c < 6; ++c) out << ',' << p(r, c);
    } else {
      out << std::string(23, ',');
    }
    out << '\n';
  }
  const auto& latest = v.window.frames.back();
  if (v.batch_seed && latest.stationary) {
    auto& observation = v.batch_seed->stationary.emplace_back();
    observation.begin = observation.end = v.timestamp;
  }
  v.velocity_ready = true;
  v.bridging = false;
  v.load.Accepted(v.solve_stats.latest_only, v.catch_up);
  v.rejections = 0;
  v.weak_rejection = false;
  v.anchor_ns = v.timestamp;
  v.calibration.bias = latest.state.BiasValues();
  v.AcceptRig();
  if (v.MetricMonocular() && v.gnss_added) {
    // Keep the next inertial check wholly inside the next GNSS outage.
    v.refinement_start = latest.id;
    v.scale_gate = {};
  }
  if (input.scale_update != 1.) {
    v.gap_scale = {};
    if (v.gnss_added)
      v.applied_scale = input.scale_update;
    else if (input.road_refit)
      v.applied_road_scale = input.scale_update;
    else
      v.applied_imu_scale = input.scale_update;
    if (v.config.vehicle_motion && !v.gnss_added) {
      v.scale_gate.Rebase(input.solved_poses.front().first, input.scale_update);
    } else {
      v.scale_gate = {};
      v.refinement_start = latest.id;
    }
    v.refined_at = latest.id;
    v.bias_epoch_ns = v.timestamp;
  }
  try {
    if (!v.metric_history || !v.config.monocular || v.CheckVehicleScale())
      v.RefineWindow(input);
  } catch (const std::runtime_error&) {
    // A missing interval or tangent chart crossing invalidates this refit only.
  }
  const auto& committed = v.window.frames.back();
  v.UpdateHistory(input, input.Latest(), committed.state, committed.stationary,
                  false, checkpoint);
  if (v.metric_history && v.config.monocular && !v.MetricMonocular()) {
    try {
      v.RefineFromHistory(input);
    } catch (const std::runtime_error&) {
      // A gap while rebuilding retains the last accepted local window.
    }
  }
  // Rebuilding from history restores full states at the old pose-only
  // boundary. A gap before the next solve must diffuse the new bias prior
  // from the time of its own anchor, even if the QR prior was discarded.
  const int first_full = v.window.frames[v.window.PoseOnlyCount()].id;
  v.bias_epoch_ns = input.frames.at(first_full).timestamp;
  v.CorrectPlayback();
  if (v.window.prior)
    v.gyro_history.Capture(*v.window.prior,
                           v.bias_epoch_ns + v.calibration.offset_ns,
                           v.timestamp + v.calibration.offset_ns);
  if (v.gnss_added && v.window.gnss) {
    const auto& g = *v.window.gnss;
    const auto& s = v.window.frames.back().state;
    auto& fit = v.receiver_fit;
    if (g.through_ns != v.receiver->seed.last_gnss_ns)
      fit.status = "insufficient_brackets";
    else
      fit.status =
          fit.epochs >= 3 || fit.incoming_prior ? "accepted" : "accumulating";
    fit.enu_from_body = {g.Rotation() * s.Rotation(), g.Enu(s.Position())};
    fit.yaw = g.x[3];
    fit.anchor_ecef_m =
        g.origin_ecef + g.enu_from_ecef.transpose() * g.Enu(Vector3::Zero());
    fit.body_to_antenna_m = g.x.tail<3>();
    fit.velocity = g.Rotation() * s.Velocity();
    fit.gyro_bias = s.BiasValues().head<3>();
    fit.accel_bias = s.BiasValues().tail<3>();
    fit.body_from_camera = v.body_from_camera;
    fit.camera_imu_offset_ns = v.calibration.offset_ns;
    if (!g.clocks.empty()) {
      const auto& clock = g.clocks.rbegin()->second.x;
      fit.clock_m = clock.head<4>();
      fit.drift_mps = clock[4];
    }
  }
  v.Record("fused", input.token);
  if (v.config.monocular && v.config.gnss_joint_viba) {
    // Keep the triggering ratio in the diagnostic row. Subsequent fits
    // must start with the first camera in the newly solved geometry.
    if (input.scale_update != 1.) v.gnss_scale = {};
    v.gnss_scale.Pose(v.timestamp,
                      {latest.state.Rotation(), latest.state.Position()});
  }
}
}  // namespace keyframe
