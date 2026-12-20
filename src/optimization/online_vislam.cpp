#include "tiger_vslam/online_vislam.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string_view>
#include <unordered_map>

#include "../frontend/vi_translation_recovery.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/imu_odometry.h"
#include "tiger_vslam/imu_playback.h"
#include "tiger_vslam/landmark_quality.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/vislam_calibration.h"
#include "vislam_load.h"
#include "vislam_rig.h"

namespace keyframe {
using inertial::State;
namespace {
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
  struct Input {
    struct Point {
      Vector3 position;
      float depth_information = 1.f;
      bool external = false, single = false;
    };
    LocalMapToken token;
    std::unordered_map<int, StereoFrame> frames;
    std::unordered_map<int, Point> points;
    std::vector<StereoFrame> fixed;
    std::vector<std::pair<int, CameraPose>> solved_poses;
    std::vector<VislamPointUpdate> solved_points;
    const StereoFrame& Latest() const {
      return frames.at(token.reference_frame);
    }
  };
  enum class Phase { kIdle, kPrepared, kSolved, kCommitted };
  Phase phase = Phase::kIdle;
  Input input;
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
  std::ofstream log, odometry;
  ImuOdometryCallback callback;
  ImuOdometry propagator;
  OdometryFrame output_frame;
  int64_t last_camera_ns = 0;
  std::optional<CameraPose> rebase;
  bool catch_up = false;
  bool realtime_fisheye = false;
  inertial::FisheyeLoad load;
  std::optional<CameraPose> short_prediction;
  bool translation_recovered = false;
  std::unique_ptr<ImuPlayback> playback;
  uint64_t segment = 0;
  bool velocity_ready = false;
  int rejections = 0;
  int64_t anchor_ns = 0, bias_epoch_ns = 0;
  struct Restart {
    inertial::BiasMatrix covariance;
    int64_t bias_ns = 0;
    std::optional<Vector3> velocity;
    double speed_sigma = 0;
  };
  std::optional<Restart> restart;
  std::string_view gate = "ok";
  int refinement_start = -1;
  int refined_at = -1;
  int released_keyframe = -1;
  CameraPose body_from_camera, local_from_map;
  std::optional<CameraPose> initial_alignment;
  inertial::VislamWindow window;
  inertial::WindowCadence cadence;
  inertial::GyroHistory gyro_history;
  bool gyro_restored = false;
  bool joint_retry = false;
  const char* SolveCurrent(bool joint, double budget_ms,
                           const std::function<void()>& checkpoint);
  std::vector<ImuSample> samples;
  inertial::ImuEdgeCache prediction;
  size_t promoted_points = 0;
  uint64_t observation_hash = 0;
  inertial::VislamWindow::SolveStats solve_stats;
  int64_t timestamp = 0;
  size_t optimized_points = 0, pixel_factors = 0;
  size_t fixed_pixels = 0, rejected_pixels = 0;
  size_t held_out = 0, blocked_points = 0;
  double tilt_check = 0, bias_check = 0;

  Impl(const std::filesystem::path& dataset,
       const std::filesystem::path& output,
       std::shared_ptr<const StereoFactorFactory> factors,
       const StereoConfig& settings, ImuOdometryCallback publish)
      : imu(dataset),
        factory(std::move(factors)),
        config(settings),
        method(*settings.online_vislam),
        log(output / "vislam.csv"),
        odometry(output / "imu_odometry.csv"),
        callback(std::move(publish)) {
    imu.ScaleNoise(config);
    const auto& cameras = factory->geometry()->workingModel()->rig();
    realtime_fisheye = config.realtime_priority.value_or(false) &&
        config.image_mode == StereoImageMode::kRawModel &&
        (cameras.left().calibration().projection == CameraProjection::kKannalaBrandt4 ||
         cameras.right().calibration().projection == CameraProjection::kKannalaBrandt4);
    odometry
        << "timestamp_ns,segment,last_update_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz,"
           "go_tx,go_ty,go_tz,go_qx,go_qy,go_qz,go_qw,published_steady_ns,vbx,vby,vbz,"
           "inertial_only,scheduled_steady_ns,received_steady_ns,record_steady_ns\n"
        << std::setprecision(16);
    if (!odometry) throw std::runtime_error("Cannot open IMU odometry");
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
           "early_stop,polished,timed_out,latest_only,joint_retry,catch_up,ceres_ms,"
           "linear_ms,"
           "marginalization_ms,calibration_revision,calibration_frozen,"
           "calibration_retry,calibration_dims,gate,rejections,restart_prior,frame_ids,"
           "promoted_points,translation_recovered,gyro_restored\n";
    if (!log) throw std::runtime_error("Cannot write VISLAM diagnostics");
  }
  void Record(const char* status, const LocalMapToken& token) {
    log << timestamp << ',' << status << ',' << window.frames.size() << ','
        << bool(window.prior);
    const inertial::Bias bias =
        window.frames.empty() ? inertial::Bias::Zero().eval()
                              : window.frames.back().state.BiasValues().eval();
    for (double v :
         {bias[0], bias[1], bias[2], bias[3], bias[4], bias[5], 0., 0., 9.81})
      log << ',' << v;
    log << ',' << (!window.frames.empty() && window.frames.back().stationary)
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
        << gyro_restored << '\n';
    if (!log) throw std::runtime_error("Cannot write VISLAM diagnostics");
  }
  // Predictions are produced only for physical IMU packets. The interpolated
  // boundary at a camera timestamp is an integration endpoint, not a packet.
  void Publish(const State& anchor) {
    if (!rejections && !propagator.Correct(samples.front(), anchor, segment))
      throw std::logic_error("Invalid IMU correction time");
    for (size_t i = 1; i < samples.size(); ++i) {
      const auto predicted = propagator.Push(samples[i]);
      if (!predicted) continue;
      const auto sample = output_frame.Project(*predicted);
      WriteOdometry(sample);
    }
  }
  // Offline playback has no clock thread. Real-time sinks run separately.
  void WriteOdometry(const ImuOdometrySample& sample) {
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
    const auto camera_from_gravity = Compose(
        source_from_working, CameraFromLocal(latest.state, body_from_camera));
    playback->Correct(timestamp + calibration.offset_ns, latest.state, segment,
                      last_camera_ns + calibration.offset_ns, rebase,
                      {latest.id, camera_from_gravity, calibration.scale});
    rebase.reset();
  }
  inertial::WindowGeometry Geometry(
      const Input& map, const inertial::VislamWindow& active,
      std::unordered_map<int, size_t>& slots) const {
    inertial::WindowGeometry geometry;
    geometry.factory = factory.get();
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

  void Bootstrap(const Input& map) {
    const auto& frame = map.Latest();
    StereoFrame camera;
    camera.id = frame.id;
    camera.timestamp = frame.timestamp;
    camera.pose = Compose(frame.pose, Inverse(local_from_map));
    startup.push_back(camera);
    window.frames.back().state = BodyState(camera.pose, body_from_camera);
    window.frames.back().id = frame.id;
    window.frames.back().keyframe = frame.keyframe;
    if (startup.size() < inertial::kStereoStartupFrames) {
      Record("initializing", map.token);
      return;
    }
    // Calibrate all poses in one map revision, including any loop correction.
    for (auto& f : startup)
      f.pose = Compose(map.frames.at(f.id).pose, Inverse(local_from_map));
    const auto solution =
        inertial::Calibrate(startup, imu, config, body_from_camera,
                            inertial::CalibrationMode::kStereo);
    if (!solution) {
      Reset("calibration_rejected");
      return;
    }
    // Re-slice every interval after estimating the offset. None of the
    // pre-calibration states or factors become part of the marginal prior.
    inertial::VislamWindow batch;
    for (size_t i = 0; i < startup.size(); ++i) {
      auto& f = batch.frames.emplace_back();
      f.id = startup[i].id;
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
        solution->stationary
            ? batch.AlignGravity(imu.noise(), method, solution->gravity_local)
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
    refinement_start = startup.front().id;
    if (config.inertial_adjustment)
      batch_seed.emplace().calibration = *solution;
    // No prior exists yet. Retain startup baselines even if motion stops
    // immediately after calibration, and re-slice the retained intervals.
    batch.keyframe_capacity = window.keyframe_capacity;
    batch.recent_full_states = window.recent_full_states;
    batch.fixed_capacity = window.fixed_capacity;
    batch.bias_center = solution->bias;
    batch.accel_reference = solution->bias.tail<3>();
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
    CorrectPlayback();
    bias_epoch_ns = anchor_ns = timestamp;
    Record("initialized", map.token);
  }
  // At 20 Hz this uses 8-12 s of history. After bootstrap, check for
  // slow coupled drift every 4 s, always within the current IMU segment.
  int RefitBegin(int end) const {
    const int span = end - refinement_start;
    if (refinement_start < 0 || span < 160 || span % 40) return -1;
    if (span > 240 && span % 80) return -1;
    if (refined_at >= 0 && end - refined_at < 160) return -1;
    return std::max(refinement_start, end - 240);
  }
  void RefineWindow(const Input& map) {
    const int end = map.Latest().id;
    const int begin = RefitBegin(end);
    if (begin < 0) return;
    std::vector<StereoFrame> poses;
    const auto map_from_local = Inverse(local_from_map);
    for (int id = begin; id <= end; ++id) {
      auto& f = poses.emplace_back();
      f.timestamp = map.frames.at(id).timestamp;
      f.pose = Compose(Scaled(map.frames.at(id).pose, calibration.scale),
                       map_from_local);
    }
    auto updated = calibration;
    const auto g = inertial::RefineGravity(poses, imu, config, updated);
    if (!g) return;
    const Matrix3 r = Eigen::Quaterniond::FromTwoVectors(*g, window.Gravity())
                          .toRotationMatrix();
    const Vector3 delta_bias =
        updated.bias.tail<3>() - calibration.bias.tail<3>();
    tilt_check = Eigen::AngleAxisd(r).angle();
    bias_check = delta_bias.norm();
    if (refined_at >= 0) {
      // For unchanged specific force, db ~= R_GB^T (g_fit - g_old).
      // Require agreement in magnitude and direction before invalidating QR.
      const Vector3 expected =
          window.frames.back().state.Rotation().transpose() *
          (*g - window.Gravity());
      if (tilt_check < .003 || bias_check < .025 || bias_check > .2 ||
          (expected - delta_bias).norm() > .5 * bias_check)
        return;
    }
    // Pivot about the current IMU position to preserve odometry continuity.
    const Vector3 pivot = window.frames.back().state.Position();
    const CameraPose correction{r, pivot - r * pivot};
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
    rebuilt.baseline_center = correction.Transform(window.baseline_center);
    for (size_t i = 0; i < rebuilt.frames.size(); ++i) {
      auto& f = rebuilt.frames[i];
      auto& s = f.state;
      s.SetPose(r * s.Rotation(), correction.Transform(s.Position()));
      s.Velocity() = (r * s.Velocity()).eval();
      if (i < first_full) s.BiasValues() = live_bias;
      s.BiasValues().tail<3>() += delta_bias;
      f.absorbed.clear();
      f.visual = {};
      if (!i) {
        rebuilt.bias_center = s.BiasValues();
        f.visual.reference = s;
        f.visual.root.diagonal().setConstant(1e5);
      } else {
        const auto t0 = map.frames.at(rebuilt.frames[i - 1].id).timestamp;
        const auto t1 = map.frames.at(f.id).timestamp;
        if (t1 - t0 > 2000000000LL) return;
        f.from_previous =
            imu.Between(t0 + updated.offset_ns, t1 + updated.offset_ns);
        auto& previous = rebuilt.frames[i - 1].state;
        const auto& edge = f.integration.Get(f.from_previous, imu.noise(), method,
                                             previous.BiasValues());
        // Restore the missing velocity from its metric displacement and
        // the same interval used by the rebuilt graph. This is an initial
        // value, not an extra measurement or a copy of the retired prior.
        if (i <= first_full)
          previous.Velocity() = rebuilt.InitialVelocity(previous, s, edge);
      }
    }
    gyro_restored = gyro_history.Restore(
        rebuilt, map.frames.at(rebuilt.frames.front().id).timestamp +
                     updated.offset_ns, imu.noise().gyro_walk);
    gyro_history = {};
    if (playback)
      rebase = correction;
    else
      output_frame.Rebase(correction, timestamp + updated.offset_ns);
    local_from_map = Compose(correction, local_from_map);
    initial_alignment = local_from_map;
    calibration = updated;
    if (batch_seed) batch_seed->calibration = updated;
    window = std::move(rebuilt);
    refined_at = end;
  }

  bool Stationary(const StereoFrame& frame) {
    // Reuse the joint image/IMU detector. All timestamps below are on the
    // IMU clock. A fresh non-stationary sample disables the current factor.
    auto& sample = history.emplace_back();
    sample.timestamp = frame.timestamp + calibration.offset_ns;
    for (const auto& o : frame.observations)
      sample.observations.push_back({o.point, o.pixel});
    while (history.size() > 64 ||
           (history.size() > 1 &&
            history.back().timestamp - history[1].timestamp >= 1000000000))
      history.pop_front();
    if (history.back().timestamp - history.front().timestamp < 1000000000)
      return false;
    inertial::Bias bias = window.frames.back().state.BiasValues();
    const auto& model = *factory->geometry()->workingModel();
    StationaryWindow evidence;
    return StationaryEvidence(
               {history.begin(), history.end()},
               imu.Between(history.front().timestamp, history.back().timestamp),
               {model.width(), model.height()}, evidence) &&
           (evidence.gyro_mean - bias.head<3>()).norm() < .012;
  }
  // Use the committed bias as the mean. QR contains only retired rows, so
  // its marginal is a conservative estimate before the live observations.
  // Never keep that marginal alongside the original prior.
  void SaveRestart(const Vector3* velocity = nullptr, double dt = 0) {
    if (!initial_alignment || window.frames.empty()) return;
    auto& seed = restart.emplace();
    seed.bias_ns = bias_epoch_ns;
    auto covariance = window.prior ? window.prior->BiasCovariance()
                                   : window.restart_covariance;
    if (!covariance) seed.bias_ns = anchor_ns;
    // Independent floors cover linearization and unmodelled tilt. Without
    // a usable QR marginal fall back to a loose, finite restart uncertainty.
    seed.covariance = covariance.value_or(inertial::BiasMatrix::Zero());
    seed.covariance.diagonal().head<3>().array() += covariance ? 1e-6 : 25e-6;
    seed.covariance.diagonal().tail<3>().array() += covariance ? .000625 : .01;
    if (velocity && velocity_ready && dt <= .25) {
      seed.velocity = *velocity;
      seed.speed_sigma = std::hypot(.1, dt * .5);
    }
  }
  void Reset(const char* status) {
    if (playback) playback->Invalidate();
    refinement_start = -1;
    window = {};
    samples.clear();
    startup.clear();
    history.clear();
    Record(status, input.token);
    rejections = 0;
  }
  void Start(const StereoFrame& reference) {
    refinement_start = -1;
    rejections = 0;
    bias_epoch_ns = anchor_ns = reference.timestamp;
    window = {};
    cadence = {};
    load = {};
    gyro_history = {};
    schedule = {};
    window.rig = committed_rig;
    window.keyframe_capacity = config.ba_window;
    window.fixed_capacity = std::max(0, config.local_ba_budget.fixed_frames);
    refined_at = -1;
    if (initial_alignment) refinement_start = reference.id;
    window.recent_full_states = config.recent_full_states;
    velocity_ready = false;
    output_frame = {};
    rebase.reset();
    if (playback) playback->Invalidate();
    ++segment;
    startup.clear();
    history.clear();
    if (!initial_alignment) {
      auto& start = startup.emplace_back();
      start.id = reference.id;
      start.timestamp = reference.timestamp;
      start.pose = reference.pose;
    }
    window.bias_center = calibration.bias;
    if (!restart || !restart->velocity)
      local_from_map = initial_alignment.value_or(CameraPose{});
    auto& first = window.frames.emplace_back();
    first.id = reference.id;
    first.keyframe = reference.keyframe;
    first.state = BodyState(Compose(Scaled(reference.pose, calibration.scale),
                                    Inverse(local_from_map)),
                            body_from_camera);
    first.state.BiasValues() = calibration.bias;
    if (restart && reference.timestamp >= restart->bias_ns) {
      const double dt = (reference.timestamp - restart->bias_ns) * 1e-9;
      const auto& noise = imu.noise();
      auto& covariance = window.restart_covariance.emplace(restart->covariance);
      covariance.diagonal().head<3>().array() +=
          dt * noise.gyro_walk * noise.gyro_walk;
      covariance.diagonal().tail<3>().array() +=
          dt * noise.acceleration_walk * noise.acceleration_walk;
      window.accel_reference = calibration.bias.tail<3>();
      if (restart->velocity && reference.timestamp == timestamp) {
        first.state.Velocity() = *restart->velocity;
        window.restart_velocity = restart->velocity;
        window.restart_speed_sigma = restart->speed_sigma;
      }
    }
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
                           ImuOdometryCallback callback)
    : impl_(std::make_unique<Impl>(dataset, output, std::move(factory), config,
                                   std::move(callback))) {}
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
      [&v](const ImuOdometrySample& sample) { v.RecordOdometry(sample); });
}
void OnlineVislam::WaitForImage(int64_t camera_ns) {
  auto& v = *impl_;
  if (v.playback) v.playback->WaitForImage(camera_ns + v.calibration.offset_ns);
}
void OnlineVislam::StopPlayback() {
  if (impl_->playback) impl_->playback->Stop();
}
bool OnlineVislam::RealtimeFisheye() const { return impl_->realtime_fisheye; }
bool OnlineVislam::Behind() const { return impl_->load.behind; }

const inertial::BatchSeed* OnlineVislam::FinalSeed() const {
  return impl_->batch_seed ? &*impl_->batch_seed : nullptr;
}
double OnlineVislam::Scale() const { return impl_->calibration.scale; }
CameraPose OnlineVislam::BodyFromCamera() const {
  return impl_->body_from_camera;
}
std::optional<CameraPose> OnlineVislam::GravityFromMap() const {
  if (!impl_->initial_alignment) return std::nullopt;
  return Scaled(*impl_->initial_alignment, 1. / Scale());
}

std::optional<CameraPose> OnlineVislam::Predict(
    const StereoFrame& reference, int64_t timestamp,
    const CameraPose& constant_motion) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kIdle)
    throw std::logic_error("Previous VI update still pending");
  if (v.window.frames.empty() || reference.timestamp != v.timestamp)
    v.Start(reference);
  v.timestamp = timestamp;
  if (v.realtime_fisheye && v.playback && v.velocity_ready)
    v.load.Observe(v.playback->PredictionAgeNs(), timestamp - v.anchor_ns);
  v.gate = "ok";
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
  v.gyro_restored = false;
  v.optimized_points = v.pixel_factors = v.fixed_pixels = v.rejected_pixels = 0;
  v.tilt_check = v.bias_check = 0;
  v.held_out = v.blocked_points = 0;
  const State& last = v.window.frames.back().state;
  // Absorb asynchronous changes to the published reference as a change of
  // map coordinates. Gravity, velocities and the prior stay in the local frame.
  // A rejected reference has no matching VI state. Keep the committed
  // transform and integrate directly from the last accepted image.
  if (!v.rejections) {
    v.local_from_map = Compose(Inverse(CameraFromLocal(last, v.body_from_camera)),
                               Scaled(reference.pose, Scale()));
    v.local_from_map.rotation = Eigen::Quaterniond(v.local_from_map.rotation)
                                    .normalized()
                                    .toRotationMatrix();
  }
  const int64_t start = v.rejections ? v.anchor_ns : reference.timestamp;
  const Preintegration* delta;
  try {
    v.samples = v.imu.Between(start + v.calibration.offset_ns,
                              timestamp + v.calibration.offset_ns);
    delta = &v.prediction.Get(v.samples, v.imu.noise(), v.method,
                              last.BiasValues());
  } catch (const std::runtime_error&) {
    v.SaveRestart();
    v.Reset("imu_gap");
    return std::nullopt;
  }
  if (v.velocity_ready && !v.playback) v.Publish(last);
  const auto predicted = inertial::Propagate(last, *delta, v.window.Gravity());
  auto pose =
      Compose(CameraFromLocal(predicted, v.body_from_camera), v.local_from_map);
  pose.translation /= Scale();
  // Keep a credible inertial LK seed across a visual rejection. A large
  // discrepancy, e.g. a bad gyro packet, falls back to visual tracking.
  if (v.rejections &&
      (Scale() * (pose.Center() - constant_motion.Center()).norm() > .1 ||
       Eigen::AngleAxisd(pose.rotation * constant_motion.rotation.transpose())
               .angle() > .05))
    return std::nullopt;
  // Before speed and gravity are constrained, trust only the gyroscope.
  if (!v.velocity_ready)
    pose.translation = -pose.rotation * constant_motion.Center();
  // A gyro-only seed cannot corroborate translation. Require a short,
  // uninterrupted propagation that agrees with visual constant motion.
  if (v.velocity_ready && !v.rejections && timestamp > reference.timestamp &&
      timestamp - reference.timestamp <= 100000000 &&
      Scale() * (pose.Center() - constant_motion.Center()).norm() < .05 &&
      Eigen::AngleAxisd(pose.rotation * constant_motion.rotation.transpose())
              .angle() < .05)
    v.short_prediction = pose;
  return pose;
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

std::optional<ViFlow> OnlineVislam::PredictNextFlow(int target,
                                                       int64_t timestamp) {
  auto& v = *impl_;
  if (!v.playback || !v.velocity_ready || v.rejections || v.samples.empty() ||
      v.config.temporal_orb_check || v.phase != Impl::Phase::kPrepared ||
      !v.playback->HasReached(timestamp + v.calibration.offset_ns))
    return std::nullopt;
  const auto& frame = v.input.Latest();
  if (target != frame.id + 1 || frame.status == "relocalized")
    return std::nullopt;
  const auto& last = v.window.frames.back().state;
  CameraPose pose;
  try {
    const auto& edge = v.prediction.Get(v.samples, v.imu.noise(), v.method,
                                        last.BiasValues());
    auto state = inertial::Propagate(last, edge, v.window.Gravity());
    const auto current = BodyState(
        Compose(Scaled(frame.pose, Scale()), Inverse(v.local_from_map)),
        v.body_from_camera);
    state.SetPose(current.Rotation(), current.Position());
    const auto packets = v.imu.Between(frame.timestamp + v.calibration.offset_ns,
                                       timestamp + v.calibration.offset_ns);
    const auto integrate = v.method == PreintegrationMethod::kTangent
                               ? TangentPreintegrate : Preintegrate;
    const auto next = inertial::Propagate(state,
        integrate(packets, v.imu.noise(), state.BiasValues()), v.window.Gravity());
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
  // Copy only retained measurements, their positions and two posting-list
  // predicates. Observer lists, aliases and map references stay on the owner.
  const auto capture = [&](int id) {
    input.frames.try_emplace(id, map.frames.at(id));
  };
  capture(input.token.reference_frame);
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
  const auto& map = v.input;
  const auto& frame = map.Latest();
  if (frame.status == "relocalized" || frame.timestamp != v.timestamp) {
    v.Reset("discontinuity");
    return;
  }
  if (!v.initial_alignment) {
    try {
      v.Bootstrap(map);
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
  const bool was_stationary = window.frames.back().stationary;
  // A joint solve can retire pixels, IMU intervals and QR columns before
  // the visual gate runs. Retain the entire last accepted state until then.
  auto committed = window;
  const auto old_schedule = v.schedule;
  auto& last = window.frames.back().state;
  auto& current = window.frames.emplace_back();
  current.id = frame.id;
  current.keyframe = frame.keyframe;
  current.from_previous = std::move(v.samples);
  current.integration = std::move(v.prediction);
  current.state =
      BodyState(Compose(Scaled(frame.pose, Scale()), Inverse(v.local_from_map)),
                v.body_from_camera);

  try {
    const auto& d = current.integration.Get(
        current.from_previous, v.imu.noise(), v.method, last.BiasValues());
    const double span = d.dt;
    if (!v.velocity_ready && !window.restart_velocity)
      last.Velocity() = window.InitialVelocity(last, current.state, d);
    current.state.Velocity() =
        inertial::Propagate(last, d, window.Gravity()).Velocity();
    const Vector3 predicted_speed = current.state.Velocity();
    current.state.BiasValues() = last.BiasValues();
    current.stationary = v.Stationary(frame);
    // Keep every image and interval, including ordinary frames. Resets,
    // weak tracking and ZUPT transitions need the full joint correction.
    const bool due =
        v.cadence.JointDue(frame.timestamp, v.config.vislam_window_hz);
    // Do not let a slow joint solve starve the IMU of fresh anchors. At
    // most two consecutive conditional updates, never skip a ZUPT transition.
    const bool required = v.rejections || !v.velocity_ready ||
                          current.stationary != was_stationary;
    bool joint = due || required;
    if (v.realtime_fisheye) {
      if (v.config.vislam_window_hz >= 10 && span < .08)
        joint = v.load.Joint(due, required);
    } else if (!required && v.playback && v.config.vislam_window_hz &&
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
        !v.rejections && window.rig &&
        v.schedule.Prepare(v.config, d, current, last,
                           joint && v.velocity_ready, *window.rig);
    // Only the new frame differs from the rollback snapshot. Copy the
    // full window a second time only if we actually retry the solve.
    if (trial || !joint) retry_frame.emplace(current);
    const auto start = std::chrono::steady_clock::now();
    const double budget = v.config.vislam_solve_budget_ms;
    const char* error = v.SolveCurrent(joint, budget, checkpoint);
    if (error && retry_frame && (trial || v.solve_stats.latest_only) &&
        !v.solve_stats.timed_out) {
      const double elapsed = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      if (!budget || elapsed < budget) {
        const auto first = v.solve_stats;
        window = committed;
        window.frames.push_back(std::move(*retry_frame));
        if (window.rig) window.rig = v.committed_rig;
        v.rig_retry = trial;
        v.joint_retry = !trial;
        error = v.SolveCurrent(true, budget ? budget - elapsed : 0, checkpoint);
        v.solve_stats.ceres_ms += first.ceres_ms;
        v.solve_stats.linear_ms += first.linear_ms;
        v.solve_stats.marginalization_ms += first.marginalization_ms;
      }
    }
    if (error) {
      window = std::move(committed);
      v.schedule = old_schedule;
      // A rejected observation cannot establish a stationary interval.
      v.history.clear();
      constexpr int kRebuildAfter = 3;
      constexpr int64_t kMaxBridgeNs = 200000000;
      ++v.rejections;
      if (v.velocity_ready && v.rejections < kRebuildAfter &&
          v.timestamp - v.anchor_ns < kMaxBridgeNs) {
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

const char* OnlineVislam::Impl::SolveCurrent(
    bool joint, double budget_ms, const std::function<void()>& checkpoint) {
  gate = "ok";
  const auto& map = input;
  const auto& frame = map.Latest();
  optimized_points = pixel_factors = fixed_pixels = rejected_pixels = 0;
  held_out = blocked_points = 0;
  observation_hash = 0;
  std::vector<int> ids;
  for (const auto& f : window.frames) ids.push_back(f.id);
  std::unordered_map<int, size_t> slots;
  auto geometry = Geometry(map, window, slots);
  // External points need actual fixed-pose observations to remain adjustable.
  // Single-view stereo births follow their host and cannot validate its pose.
  std::vector<std::pair<int, size_t>> births;
  std::unordered_set<int> new_points;
  size_t supported = 0;
  for (auto& track : geometry.tracks) {
    const auto& point = map.points.at(track.point);
    const bool external = point.external;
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
  const bool solved = window.Solve(
      imu.noise(), method, &geometry, config.ba_iterations.value_or(8),
      budget_ms, checkpoint,
      joint ? inertial::WindowUpdate::kJoint : inertial::WindowUpdate::kLatest,
      playback ? config.backend_threads : 1);
  solve_stats = window.stats;
  if (!solved) return "solver_rejected";

  held_out = geometry.held_out;
  blocked_points = geometry.blocked_points;
  rejected_pixels = geometry.rejected;
  optimized_points = pixel_factors = 0;
  size_t remaining = 0;
  // Fingerprint actual post-rejection rows, including point reassociation.
  // This is diagnostic only, never a substitute for the map token.
  observation_hash = 14695981039346656037ULL;
  const auto mix = [&](uint64_t value) {
    observation_hash = (observation_hash ^ value) * 1099511628211ULL;
  };
  for (const auto& t : geometry.tracks) {
    if (t.observations.empty()) continue;
    mix(t.point);
    mix(t.fixed);
    for (const auto& [i, o] : t.observations) {
      mix(ids.at(i));
      mix(inertial::MeasurementKey(o));
    }
    if (!t.fixed)
      for (const auto& [i, o] : t.boundary) {
        mix(map.fixed.at(i).id);
        mix(inertial::MeasurementKey(o));
      }
    remaining += t.observations.back().first == ids.size() - 1;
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
  size_t inliers = 0, checked = 0;
  for (const auto& obs : frame.observations) {
    if (new_points.count(obs.point)) continue;
    const auto& track = geometry.tracks.at(slots.at(obs.point));
    const Vector3 p =
        map_from_local.Transform(track.position) / calibration.scale;
    if (factory->Inlier(fused, obs, {p}, 2.5)) ++inliers;
    ++checked;
  }
  if (remaining < 6)
    gate = "support";
  else if (inliers * 10 < checked * 9)
    gate = "inliers";
  else if ((frame.pose.Center() - fused.Center()).norm() > .1)
    gate = "translation";
  else if (Eigen::AngleAxisd(frame.pose.rotation * fused.rotation.transpose())
               .angle() > .05)
    gate = "rotation";
  if (gate != "ok") return "visual_rejected";
  if (window.rig && window.rig->OffsetNs() != calibration.offset_ns) {
    // Rebuild only live edges. The QR prior carries the clock derivative
    // of retired edges, which must never re-enter as raw IMU factors.
    const auto shift = window.rig->OffsetNs();
    try {
      imu.At(timestamp + shift);
      for (size_t i = 1; i < window.frames.size(); ++i) {
        auto& f = window.frames[i];
        if (f.from_previous.empty()) continue;
        const auto start = map.frames.at(window.frames[i - 1].id).timestamp;
        const auto stop = map.frames.at(f.id).timestamp;
        f.from_previous = imu.Between(start + shift, stop + shift);
        f.integration.Get(f.from_previous, imu.noise(), method,
                          window.frames[i - 1].state.BiasValues());
      }
    } catch (const std::runtime_error&) {
      return "clock_coverage";
    }
  }
  input.solved_poses = std::move(poses);
  input.solved_points = std::move(points);
  return nullptr;
}

void OnlineVislam::Commit(LocalMappingBackend& backend) {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kSolved)
    throw std::logic_error("VI commit requires a completed solve");
  v.phase = Impl::Phase::kCommitted;
  auto& input = v.input;
  if (input.solved_poses.empty()) return;
  if (!backend.CommitVislamGeometry(input.token, input.solved_poses,
                                    input.solved_points)) {
    input.solved_poses.clear();
    v.Reset("stale_geometry");
    return;
  }
  v.promoted_points = std::count_if(
      input.solved_points.begin(), input.solved_points.end(),
      [](const auto& p) { return p.promoted_information.has_value(); });
  const auto& window = v.window;
  const auto map = backend.Read();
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
      f.pose = map.frames.at(id).pose;
      f.timestamp = map.frames.at(id).timestamp;
    };
    for (int id = begin; id <= end; ++id) copy_pose(id);
    for (const auto& f : window.frames)
      if (f.id < begin) copy_pose(f.id);
  }
}

void OnlineVislam::Finish() {
  auto& v = *impl_;
  if (v.phase != Impl::Phase::kCommitted)
    throw std::logic_error("VI update was not acknowledged");
  v.phase = Impl::Phase::kIdle;
  auto input = std::move(v.input);
  v.input = {};
  if (input.solved_poses.empty()) return;
  const auto& latest = v.window.frames.back();
  if (v.batch_seed && latest.stationary) {
    auto& observation = v.batch_seed->stationary.emplace_back();
    observation.begin = observation.end = v.timestamp;
  }
  v.velocity_ready = true;
  v.load.Accepted(v.solve_stats.latest_only, v.catch_up);
  v.rejections = 0;
  v.anchor_ns = v.timestamp;
  v.calibration.bias = latest.state.BiasValues();
  v.AcceptRig();
  try {
    v.RefineWindow(input);
  } catch (const std::runtime_error&) {
    // A missing interval or tangent chart crossing invalidates this refit only.
  }
  // Predict may hit an IMU gap before another map snapshot is available.
  // Save the camera time of the QR marginal while we still have this one.
  const int first_full = v.window.frames[v.window.PoseOnlyCount()].id;
  v.bias_epoch_ns = input.frames.at(first_full).timestamp;
  v.CorrectPlayback();
  if (v.window.prior)
    v.gyro_history.Capture(*v.window.prior,
                           v.bias_epoch_ns + v.calibration.offset_ns,
                           v.timestamp + v.calibration.offset_ns);
  v.Record("fused", input.token);
}
}  // namespace keyframe
