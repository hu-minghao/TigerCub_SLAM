#include "tiger_vslam/online_vislam.h"

#include <fstream>
#include <iomanip>
#include <unordered_map>

#include "tiger_vslam/imu_odometry.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/vislam_calibration.h"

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
  ImuData imu;
  std::shared_ptr<const StereoFactorFactory> factory;
  StereoConfig config;
  PreintegrationMethod method;
  inertial::Calibration calibration;
  std::optional<inertial::BatchSeed> batch_seed;
  std::vector<StereoFrame> startup;
  std::deque<StereoFrame> history;
  std::ofstream log, odometry;
  ImuOdometryCallback callback;
  ImuOdometry propagator;
  uint64_t segment = 0;
  bool velocity_ready = false;
  int refinement_start = -1;
  int refined_at = -1;
  CameraPose body_from_camera, local_from_map;
  std::optional<CameraPose> initial_alignment;
  inertial::VislamWindow window;
  std::vector<ImuSample> samples;
  Preintegration delta;
  int64_t timestamp = 0;
  size_t optimized_points = 0, pixel_factors = 0;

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
    imu.ScaleNoise(config.imu_noise_scale);
    odometry
        << "timestamp_ns,segment,last_update_ns,px,py,pz,qx,qy,qz,qw,vx,vy,vz\n"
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
           "refined_at,frame_ids\n";
    if (!log) throw std::runtime_error("Cannot write VISLAM diagnostics");
  }
  void Record(const char* status) {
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
        << refined_at << ',';
    for (const auto& f : window.frames)
      log << (f.keyframe ? 'K' : 'F') << f.id << ' ';
    log << '\n';
    if (!log) throw std::runtime_error("Cannot write VISLAM diagnostics");
  }
  // Predictions are produced only for physical IMU packets. The interpolated
  // boundary at a camera timestamp is an integration endpoint, not a packet.
  void Publish(const State& anchor) {
    if (!propagator.Correct(samples.front(), anchor, segment))
      throw std::logic_error("Invalid IMU correction time");
    for (size_t i = 1; i < samples.size(); ++i) {
      const auto predicted = propagator.Push(samples[i]);
      if (!predicted) continue;
      const auto& sample = *predicted;
      const Eigen::Quaterniond q(sample.odom_from_body.rotation);
      const auto& p = sample.odom_from_body.translation;
      const auto& velocity = sample.velocity;
      odometry << sample.timestamp_ns << ',' << segment << ','
               << sample.last_update_ns << ',' << p.x() << ',' << p.y() << ','
               << p.z() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ','
               << q.w() << ',' << velocity.x() << ',' << velocity.y() << ','
               << velocity.z() << '\n';
      if (!odometry) throw std::runtime_error("Cannot write IMU odometry");
      if (callback) callback(sample);
    }
  }
  inertial::WindowGeometry Geometry(
      LocalMapReadView map, const inertial::VislamWindow& active,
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
        if (f.absorbed.count(inertial::MeasurementKey(obs))) continue;
        const auto inserted = slots.emplace(obs.point, geometry.tracks.size());
        if (inserted.second) {
          auto& track = geometry.tracks.emplace_back();
          track.point = obs.point;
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
    return geometry;
  }

  void Bootstrap(LocalMapReadView map) {
    const auto& frame = map.frames.back();
    StereoFrame camera;
    camera.id = frame.id;
    camera.timestamp = frame.timestamp;
    camera.pose = Compose(frame.pose, Inverse(local_from_map));
    startup.push_back(camera);
    window.frames.back().state = BodyState(camera.pose, body_from_camera);
    window.frames.back().id = frame.id;
    window.frames.back().keyframe = frame.keyframe;
    if (startup.size() < inertial::kStereoStartupFrames) {
      Record("initializing");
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
    refinement_start = startup.front().id;
    if (config.inertial_adjustment)
      batch_seed.emplace().calibration = *solution;
    // No prior exists yet. Retain startup baselines even if motion stops
    // immediately after calibration, and re-slice the retained intervals.
    batch.keyframe_capacity = window.keyframe_capacity;
    batch.bias_center = solution->bias;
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
          map.frames[batch.frames[i - 1].id].timestamp + calibration.offset_ns,
          map.frames[batch.frames[i].id].timestamp + calibration.offset_ns);
    }
    auto& first = batch.frames.front();
    first.from_previous.clear();
    first.visual.reference = first.state;
    first.visual.root.diagonal().setConstant(1e5);
    window = std::move(batch);
    startup.clear();
    Record("initialized");
  }
  void RefineStartup(LocalMapReadView map) {
    if (refinement_start < 0) return;
    const int end = map.frames.back().id;
    const int span = end - refinement_start;
    if (span < 160 || span % 40) return;
    const int begin = refinement_start;
    if (span >= 240) refinement_start = -1;
    std::vector<StereoFrame> poses;
    const auto map_from_local = Inverse(local_from_map);
    for (int id = begin; id <= end; ++id) {
      auto& f = poses.emplace_back();
      f.timestamp = map.frames[id].timestamp;
      f.pose = Compose(Scaled(map.frames[id].pose, calibration.scale),
                       map_from_local);
    }
    auto updated = calibration;
    const auto g = inertial::RefineGravity(poses, imu, config, updated);
    if (!g) return;
    const Matrix3 r = Eigen::Quaterniond::FromTwoVectors(*g, window.Gravity())
                          .toRotationMatrix();
    // Pivot about the current IMU position to preserve odometry continuity.
    const Vector3 pivot = window.frames.back().state.Position();
    const CameraPose correction{r, pivot - r * pivot};
    // A change of tilt invalidates the linearized gravity constraint.
    // Rebuild the retained window from raw intervals before swapping it in.
    auto rebuilt = window;
    rebuilt.prior.reset();
    rebuilt.dropped_id = rebuilt.expired_id = -1;
    // Preserve the random-walk differences between surviving states.
    const Vector3 delta_bias =
        updated.bias.tail<3>() - calibration.bias.tail<3>();
    rebuilt.baseline_center = correction.Transform(window.baseline_center);
    for (size_t i = 0; i < rebuilt.frames.size(); ++i) {
      auto& f = rebuilt.frames[i];
      auto& s = f.state;
      s.SetPose(r * s.Rotation(), correction.Transform(s.Position()));
      s.Velocity() = (r * s.Velocity()).eval();
      s.BiasValues().tail<3>() += delta_bias;
      f.absorbed.clear();
      f.visual = {};
      if (!i) {
        rebuilt.bias_center = s.BiasValues();
        f.visual.reference = s;
        f.visual.root.diagonal().setConstant(1e5);
      } else {
        const auto t0 = map.frames[rebuilt.frames[i - 1].id].timestamp;
        const auto t1 = map.frames[f.id].timestamp;
        if (t1 - t0 > 2000000000LL) return;
        f.from_previous =
            imu.Between(t0 + updated.offset_ns, t1 + updated.offset_ns);
        if (method == PreintegrationMethod::kTangent)
          TangentPreintegrate(f.from_previous, imu.noise(),
                              rebuilt.frames[i - 1].state.BiasValues());
      }
    }
    local_from_map = Compose(correction, local_from_map);
    initial_alignment = local_from_map;
    calibration = updated;
    if (batch_seed) batch_seed->calibration = updated;
    window = std::move(rebuilt);
    refined_at = end;
    refinement_start = -1;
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
  void Reset(const char* status) {
    refinement_start = -1;
    window = {};
    samples.clear();
    startup.clear();
    history.clear();
    Record(status);
  }
  void Start(const StereoFrame& reference) {
    refinement_start = -1;
    window = {};
    window.keyframe_capacity = config.ba_window;
    velocity_ready = false;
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
    local_from_map = initial_alignment.value_or(CameraPose{});
    auto& first = window.frames.emplace_back();
    first.id = reference.id;
    first.keyframe = reference.keyframe;
    first.state = BodyState(Compose(Scaled(reference.pose, calibration.scale),
                                    Inverse(local_from_map)),
                            body_from_camera);
    first.state.BiasValues() = calibration.bias;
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
  if (v.window.frames.empty() || reference.timestamp != v.timestamp)
    v.Start(reference);
  v.timestamp = timestamp;
  v.optimized_points = v.pixel_factors = 0;
  const State& last = v.window.frames.back().state;
  // Absorb asynchronous changes to the published reference as a change of
  // map coordinates. Gravity, velocities and the prior stay in the local frame.
  v.local_from_map = Compose(Inverse(CameraFromLocal(last, v.body_from_camera)),
                             Scaled(reference.pose, Scale()));
  v.local_from_map.rotation = Eigen::Quaterniond(v.local_from_map.rotation)
                                  .normalized()
                                  .toRotationMatrix();
  try {
    v.samples = v.imu.Between(reference.timestamp + v.calibration.offset_ns,
                              timestamp + v.calibration.offset_ns);
    const auto integrate = v.method == PreintegrationMethod::kTangent
                               ? TangentPreintegrate
                               : Preintegrate;
    v.delta = integrate(v.samples, v.imu.noise(), last.BiasValues());
  } catch (const std::runtime_error&) {
    v.Reset("imu_gap");
    return std::nullopt;
  }
  if (v.velocity_ready) v.Publish(last);
  const auto predicted = inertial::Propagate(last, v.delta, v.window.Gravity());
  auto pose =
      Compose(CameraFromLocal(predicted, v.body_from_camera), v.local_from_map);
  pose.translation /= Scale();
  // Before speed and gravity are constrained, trust only the gyroscope.
  if (!v.velocity_ready)
    pose.translation = -pose.rotation * constant_motion.Center();
  return pose;
}

void OnlineVislam::ProtectObservations(std::vector<int>& hosts) const {
  for (const auto& frame : impl_->startup) hosts.push_back(frame.id);
  for (const auto& frame : impl_->window.frames)
    if (frame.keyframe) hosts.push_back(frame.id);
}

void OnlineVislam::Refine(LocalMappingBackend& backend) {
  const auto token = backend.CurrentToken();
  const auto map = backend.Read();
  const auto& frame = map.frames.back();
  auto& v = *impl_;
  if (v.samples.empty()) return;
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
  auto& last = window.frames.back().state;
  auto& current = window.frames.emplace_back();
  current.id = frame.id;
  current.keyframe = frame.keyframe;
  current.from_previous = std::move(v.samples);
  current.state =
      BodyState(Compose(Scaled(frame.pose, Scale()), Inverse(v.local_from_map)),
                v.body_from_camera);

  // All observations are read after keyframe admission and landmark
  // maintenance. Original pixel measurements stay in the map owner.
  std::vector<int> ids;
  std::unordered_set<int> active_keys;
  for (const auto& f : window.frames) {
    ids.push_back(f.id);
    if (f.keyframe) active_keys.insert(f.id);
  }
  std::unordered_map<int, size_t> slots;
  auto geometry = v.Geometry(map, window, slots);
  // Points shared with older, non-active keyframes anchor this local problem.
  // Single-view stereo births follow their host and cannot validate its pose.
  std::vector<std::pair<int, size_t>> births;
  std::unordered_set<int> new_points;
  size_t supported = 0;
  for (auto& track : geometry.tracks) {
    const auto observers = backend.BoundedObservers(track.point, 128);
    const bool external =
        !observers ||
        std::any_of(observers->begin(), observers->end(), [&](int id) {
          return map.frames[id].keyframe && !active_keys.count(id);
        });
    const auto& views = track.observations;
    if (!external && views.size() == 1 && observers->size() == 1) {
      births.emplace_back(track.point, views.front().first);
      if (views.front().first == ids.size() - 1) new_points.insert(track.point);
      track.observations.clear();
      continue;
    }
    if (v.pixel_factors + views.size() >
        static_cast<size_t>(v.config.local_ba_budget.max_observations)) {
      track.observations.clear();
      continue;
    }
    const bool depth =
        std::any_of(views.begin(), views.end(),
                    [](const auto& view) { return view.second.right >= 0; });
    track.fixed = !v.config.bundle_adjustment || external || views.size() < 2 ||
                  !depth ||
                  v.optimized_points >=
                      static_cast<size_t>(v.config.local_ba_budget.max_points);
    if (!track.fixed) ++v.optimized_points;
    v.pixel_factors += views.size();
    if (views.back().first == ids.size() - 1) ++supported;
  }
  if (supported < 6) {
    v.Reset("weak_visual");
    return;
  }
  bool solved = false;
  try {
    const auto& d = v.delta;
    if (!v.velocity_ready)
      last.Velocity() =
          (current.state.Position() - last.Position() -
           last.Rotation() * d.position - .5 * window.Gravity() * d.dt * d.dt) /
          d.dt;
    current.state.Velocity() =
        inertial::Propagate(last, d, window.Gravity()).Velocity();
    current.state.BiasValues() = last.BiasValues();
    current.stationary = v.Stationary(frame);
    solved = window.Solve(v.imu.noise(), v.method, &geometry,
                          v.config.ba_iterations.value_or(8));
  } catch (const std::runtime_error&) {
    v.Reset("invalid_integration");
    return;
  }
  if (!solved) {
    v.Reset("solver_rejected");
    return;
  }

  std::vector<std::pair<int, CameraPose>> poses;
  std::vector<std::pair<int, Vector3>> points;
  for (size_t i = 0; i < ids.size(); ++i) {
    const auto pose =
        Scaled(Compose(CameraFromLocal(geometry.solved[i], v.body_from_camera),
                       v.local_from_map),
               1. / Scale());
    poses.emplace_back(ids[i], pose);
  }
  const auto map_from_local = Inverse(v.local_from_map);
  for (const auto& t : geometry.tracks)
    if (!t.fixed && !t.observations.empty())
      points.emplace_back(t.point,
                          map_from_local.Transform(t.position) / Scale());
  for (const auto& [id, i] : births) {
    const auto pc =
        map.frames.at(ids[i]).pose.Transform(map.points.at(id).position);
    points.emplace_back(id, Inverse(poses[i].second).Transform(pc));
  }

  const auto& fused = poses.back().second;
  size_t inliers = 0, checked = 0;
  for (const auto& obs : frame.observations) {
    if (new_points.count(obs.point)) continue;
    const auto& track = geometry.tracks.at(slots.at(obs.point));
    const Vector3 p = map_from_local.Transform(track.position) / Scale();
    if (v.factory->Inlier(fused, obs, {p}, 2.5)) ++inliers;
    ++checked;
  }
  if (inliers * 10 < checked * 9 ||
      (frame.pose.Center() - fused.Center()).norm() > .1 ||
      Eigen::AngleAxisd(frame.pose.rotation * fused.rotation.transpose())
              .angle() > .05) {
    v.Reset("visual_rejected");
    return;
  }
  if (!backend.CommitVislamGeometry(token, poses, points)) {
    v.Reset("stale_geometry");
    return;
  }
  const auto& latest = window.frames.back();
  if (v.batch_seed && latest.stationary) {
    auto& observation = v.batch_seed->stationary.emplace_back();
    observation.begin = observation.end = v.timestamp;
  }
  v.velocity_ready = true;
  v.calibration.bias = latest.state.BiasValues();
  try {
    v.RefineStartup(backend.Read());
  } catch (const std::runtime_error&) {
    // A missing interval or tangent chart crossing invalidates this refit only.
    v.refinement_start = -1;
  }
  v.Record("fused");
}
}  // namespace keyframe
