#include <ceres/ceres.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/inertial_residuals.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/vislam_observability.h"
#include "auxiliary_landmarks.h"
#include "vislam_batch.h"
#include "vislam_factors.h"
#include "vislam_gyro_response.h"
#include "vislam_ground.h"
#include "vislam_history.h"
#include "vislam_projection.h"
#include "vislam_landmark_precision.h"
#include "vislam_loop.h"
#include "vislam_reobservation.h"
#include "vislam_right_yaw.h"
#include "vislam_startup_recovery.h"
#include "vislam_startup_scale.h"
#include "vislam_vehicle.h"

namespace keyframe::inertial {
namespace {
using Frames = std::vector<StereoFrame>;
using Points = std::vector<Landmark>;
using Check = std::function<void()>;

class CancelCheck final : public ceres::IterationCallback {
 public:
  explicit CancelCheck(const Check& check) : check_(check) {}
  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary&) override {
    if (check_) check_();
    return ceres::SOLVER_CONTINUE;
  }

 private:
  const Check& check_;
};

// Low-parallax tracks can move to infinity while the pixel cost decreases.
// Only use a ray once there is a second centre with transverse baseline, or
// a measured disparity. Recheck using the new geometry after each solve.
struct TrackSupport {
  Vector3 first_ray = Vector3::Zero();
  size_t views = 0;
  bool depth = false;
};

size_t Screen(const ViewProjection& camera, Frames& frames,
              const Points& points, double scale, double gate,
              double yaw = 0., const Matrix3* corrected_from_right = nullptr) {
  std::vector<TrackSupport> support(points.size());
  for (auto& f : frames) {
    auto& obs = f.observations;
    obs.erase(
        std::remove_if(
            obs.begin(), obs.end(),
            [&](const auto& o) {
              const auto& x = points.at(o.point).position;
              if (!camera.Visible(f.pose.Transform(x), o, scale, gate, yaw, corrected_from_right))
                return true;
              auto& track = support[o.point];
              const Vector3 ray = (x - f.pose.Center()).normalized();
              if (track.views++ == 0) track.first_ray = ray;
              track.depth |= o.right >= 0 ||
                             track.first_ray.cross(ray).squaredNorm() > 1.e-5;
              return false;
            }),
        obs.end());
  }
  size_t count = 0;
  for (auto& f : frames) {
    auto& obs = f.observations;
    obs.erase(std::remove_if(obs.begin(), obs.end(),
                             [&](const auto& o) {
                               const auto& track = support[o.point];
                               return track.views < 2 || !track.depth;
                             }),
              obs.end());
    count += obs.size();
  }
  return count;
}

void AddStationary(ceres::Problem& problem, const Frames& frames,
                   const std::vector<StationaryWindow>& windows,
                   std::vector<State>& states) {
  for (const auto& w : windows) {
    auto first = std::lower_bound(
        frames.begin(), frames.end(), w.begin,
        [](const auto& f, int64_t t) { return f.timestamp < t; });
    auto last = std::upper_bound(
        frames.begin(), frames.end(), w.end,
        [](int64_t t, const auto& f) { return t < f.timestamp; });
    if (first == last) continue;
    const size_t a = first - frames.begin(), b = last - frames.begin() - 1;
    problem.AddResidualBlock(StoppedCost(), new ceres::HuberLoss(3.),
                             states[(a + b) / 2].pose.data() + 6);
    if (a != b)
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<StationaryRotation, 3, 6, 6>(
              new StationaryRotation),
          new ceres::HuberLoss(3.), states[a].pose.data(),
          states[b].pose.data());
  }
}

ImuNoise Scale(ImuNoise noise, const ImuNoiseScale& scale) {
  noise.gyro *= scale.gyro;
  noise.acceleration *= scale.accel;
  noise.gyro_walk *= scale.gyro_walk;
  noise.acceleration_walk *= scale.accel_walk;
  return noise;
}

// No pose, velocity or preintegration crosses an outage. The new inertial
// chain gets its own weak bias prior in the calibrated sensor axes.
struct RestartBias {
  Bias initial;
  template <class T>
  bool operator()(const T* motion, T* error) const {
    for (int i = 0; i < 6; ++i)
      error[i] = (motion[i + 3] - T(initial[i])) / T(i < 3 ? .005 : kMonoAccelSigma);
    return true;
  }
};

// One speed, at the incoming edge only. Keeping the magnitude decouples
// the prior from the heading and gravity alignment of either graph.
struct EntrySpeed {
  double speed, sigma;
  template <class T>
  bool operator()(const T* v, T* error) const {
    const T length = ceres::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + T(1.e-12));
    error[0] = (length - T(speed)) / T(sigma);
    return true;
  }
};

// Only the rigid camera height is shared across the route. Every
// exposure has its own local road tangent, including on slopes.
struct RoadFit {
  struct Prior {
    double height, sigma;
    template <class T>
    bool operator()(const T* h, T* e) const {
      e[0] = (h[0] - T(height)) / T(sigma);
      return true;
    }
  };
  double height = 0.;
  size_t count = 0;

  void Add(ceres::Problem& problem, const Frames& views, std::vector<State>& states,
           std::vector<Vector3>& xyz, const CameraPose& bc, std::optional<double> prior,
           double sigma_h) {
    std::vector<std::pair<size_t, RoadObservation>> planes;
    std::vector<double> heights;
    std::vector<Landmark> camera;
    for (size_t i = 0; i < views.size(); ++i) {
      const auto& observations = views[i].observations;
      if (observations.size() < 12 || states[i].Velocity().norm() < 1.5) continue;
      const auto pose = Inverse(Compose({states[i].Rotation(), states[i].Position()}, bc));
      camera.resize(observations.size());
      for (size_t j = 0; j < observations.size(); ++j)
        camera[j].position = pose.Transform(xyz.at(observations[j].point));
      if (auto road = MeasureRoad(states[i], bc.rotation, camera)) {
        heights.push_back(road->height);
        planes.emplace_back(i, std::move(*road));
      }
    }
    if (heights.size() < 4) return;
    auto mid = heights.begin() + heights.size() / 2;
    std::nth_element(heights.begin(), mid, heights.end());
    height = *mid;
    if (prior && std::abs(height / *prior - 1.) > .3) prior.reset();
    // Choose only one observation per landmark. Prefer a view in
    // which the patch was broad and the road fit was well conditioned.
    std::stable_sort(planes.begin(), planes.end(), [](const auto& a, const auto& b) {
      return a.second.scatter < b.second.scatter;
    });
    std::vector<bool> used(xyz.size());
    for (const auto& [i, plane] : planes) {
      if (std::abs(plane.height / height - 1.) > .25) continue;
      // Shared normal and suspension uncertainty limit the information
      // from a single exposure even if the road has hundreds of corners.
      const double sigma = std::hypot(.03 * height, 1.483 * plane.scatter,
                                      .015 * height * std::sqrt(plane.support.size()));
      for (auto slot : plane.support) {
        const auto id = views[i].observations[slot].point;
        if (used[id]) continue;
        used[id] = true;
        auto* cost = new ceres::AutoDiffCostFunction<GroundDistance, 1, 6, 3, 1>(
            new GroundDistance{plane.down, bc.translation, sigma});
        problem.AddResidualBlock(cost, new ceres::CauchyLoss(2.),
                                 states[i].pose.data(), xyz[id].data(), &height);
        ++count;
      }
    }
    // Outlier handling is per landmark above. The independent, already
    // screened calibration must not be discarded when scale drifts.
    if (prior && count)
      problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Prior, 1, 1>(
                                   new Prior{*prior, sigma_h > 0. ? sigma_h : .015 * *prior}),
                               nullptr, &height);
  }
};

// Each pass solves a fresh graph. Improved poses and landmarks supply only
// initial values. No past IMU factor, pixel or marginalized prior is appended.
class Batch {
 public:
  Batch(const StereoSequence& reader, const StereoConfig& config,
        const Calibration& cal, const ImuData& imu, const Check& check,
        const std::vector<StationaryWindow>& stationary, std::ostream& log)
      : config_(config),
        cal_(cal),
        imu_(imu),
        motion_noise_(imu.noise()),
        check_(check),
        stationary_(stationary),
        log_(log),
        session_(NewObservationSession()),
        projection_(reader),
        geometry_(std::make_shared<StereoObservationGeometry>(
            reader.camera(), reader.physicalModel(), reader.model(),
            reader.leftGeometry(), reader.rightGeometry())),
        noise_(std::make_shared<ObservationNoise>(
            config.pixel_noise,
            projection_.raw() ? "raw_sensor_pixel" : "rectified_pixel")),
        factory_(reader.camera(), geometry_, session_, noise_),
        publisher_(session_, geometry_, noise_) {}

  Preintegration Delta(int64_t begin, int64_t end, const Bias& bias,
                       GyroResponseJacobian* jacobian = nullptr) const {
    const auto samples =
        imu_.Between(begin + cal_.offset_ns, end + cal_.offset_ns);
    if (gyro_.Active() || rotation_trial_.Active())
      return PreintegrateWithGyroResponse(samples, motion_noise_, bias,
                                          *config_.online_vislam,
                                          gyro_.Matrix(), jacobian);
    const auto integrate =
        *config_.online_vislam == PreintegrationMethod::kTangent
            ? TangentPreintegrate
            : Preintegrate;
    return integrate(samples, motion_noise_, bias);
  }

  void Initialize(Frames& views, Points& points, Solution& seed,
                  const std::vector<bool>& connected) {
    connected_ = connected;
    seed.states.resize(views.size());
    seed.gravity = VislamWindow::Gravity(config_.gravity_magnitude);
    auto& states = seed.states;
    for (size_t i = 0; i < states.size(); ++i) {
      const auto& f = views[i];
      const Matrix3 r = f.pose.rotation.transpose() *
                        cal_.body_from_camera.rotation.transpose();
      states[i].SetPose(r, cal_.scale * f.pose.Center() -
                               r * cal_.body_from_camera.translation);
      states[i].BiasValues() = cal_.bias;
      // Isolated measurements belong to the private batch, with new IDs.
      for (auto& o : views[i].observations) o.binding.reset();
    }
    const auto integrate = [&](size_t i) {
      return Delta(views[i].timestamp, views[i + 1].timestamp, cal_.bias);
    };
    const bool check_scale = connected_.empty() && config_.monocular && config_.async_history &&
        config_.rolling_shutter.value_or(false) && cal_.mono_alignment_ns &&
        std::none_of(views.begin(), views.end(), [](const auto& f) {
          return f.status == "placeholder";
        });
    std::vector<StartupInterval> intervals;
    size_t last_unscaled = 0;
    if (check_scale) intervals.reserve(views.size() - 1);
    for (size_t i = 0; i + 1 < views.size(); ++i) {
      if (!Connected(i + 1)) continue;
      const auto d = integrate(i);
      states[i].Velocity() = (states[i + 1].Position() - states[i].Position() -
                              .5 * seed.gravity * d.dt * d.dt -
                              states[i].Rotation() * d.position) /
                             d.dt;
      if (!connected_.empty())
        states[i + 1].Velocity() = states[i].Velocity() + seed.gravity * d.dt +
                                   states[i].Rotation() * d.velocity;
      if (check_scale) {
        if (views[i].timestamp < *cal_.mono_alignment_ns) last_unscaled = i;
        intervals.push_back({
            d.dt,
            (views[i + 1].pose.Center() - views[i].pose.Center()) * (cal_.scale / d.dt),
            states[i].Velocity(),
            seed.gravity * d.dt + states[i].Rotation() * d.velocity});
      }
    }
    if (const auto fit = EstimateStartupScale(intervals, last_unscaled, seed.gravity)) {
      RescaleStartup(*fit, cal_.scale, intervals, views, points, states);
      startup_scale_ = *fit;
      startup_scale_->pivot = views[fit->pivot].id;
    }
    if (connected_.empty())
      states.back().Velocity() = states[states.size() - 2].Velocity();
    if (config_.monocular)
      SeedMonocularGaps(views, integrate, seed.gravity, states, connected_);
    anchor_ = {states.front(), WeakTiltProjector(states)};
  }

  void SetHistoryBoundary(const std::vector<State>& states, int64_t first_time, int64_t last_time,
                          const HistoryFitOptions& options,
                          const std::vector<HistoryEdge*>& intervals,
                          HistoryFit& profile) {
    profile_ = &profile;
    motion_noise_ = Scale(imu_.noise(), options.noise);
    intervals_ = &intervals;
    history_response_ = options.gyro_response;
    fixed_ = options.fixed;
    road_height_ = options.road_height;
    road_sigma_ = options.road_sigma;
    entry_speed_ = options.entry_speed;
    anchor_ = {states.front(), WeakTiltProjector(states), .0005,
               kMonoAccelSigma};
    if (options.moving_bias) {
      rest_bias_ = options.moving_bias->Limits(last_time, motion_noise_);
      const auto [gyro, accel] = options.moving_bias->Variance(first_time, motion_noise_);
      anchor_.initial.BiasValues() = options.moving_bias->mean;
      anchor_.gyro_sigma = std::sqrt(gyro);
      anchor_.accel_sigma = std::sqrt(accel);
      // A straight segment cannot separate a constant horizontal bias
      // from pitch or roll on its own. When an earlier, excited segment
      // measured the bias, give its uncertainty room to correct tilt.
      // Keep the original gauge for an unobservable startup.
      if (config_.vehicle_motion && config_.monocular &&
          options.moving_bias->accel_sigma < .08)
        anchor_.weak_tilt_weight = VislamWindow::Gravity(config_.gravity_magnitude).norm() / (3. * anchor_.accel_sigma);
    }
  }

  GyroRotationFit ProbeRotation(double prior, const Frames& views,
                                const Points& points, const Solution& seed) {
    // Neither the trial states nor the trial pixels enter the navigation
    // estimate. Re-integrate at the installed model on the next real solve.
    rotation_trial_.Initialize(prior, views, seed.states);
    if (!rotation_trial_.Active()) return rotation_trial_;
    auto trial = seed;
    auto images = views;
    auto landmarks = points;
    // Only the small-angle calibration probe is new here. The camera
    // states and depths come from the converged fit at this exposure.
    const int iterations = config_.async_history && fixed_ ? 2 : 4;
    if (!Solve("rotation", images, landmarks, trial, .5 * config_.visual_sigma,
               iterations, {}))
      return {};
    return rotation_trial_;
  }

  void BeginRefinement(const Frames& views, const Points& points,
                       const Solution& seed) {
    motion_noise_ = Scale(imu_.noise(), config_.multiview_refinement_noise);
    gyro_.Initialize(config_.multiview_gyro_response_sigma, views, seed.states);
    right_yaw_.Initialize(config_.multiview_right_yaw_sigma_rad,
                          geometry_->camera(), *noise_, config_.visual_sigma,
                          views, points);
  }

  double RightYaw() const { return right_yaw_.angle; }

  const Matrix3* CorrectedFromRight() const {
    return camera_rotations_.count(1) ? &corrected_from_right_ : nullptr;
  }

  void SetLoops(const Frames& views, const std::vector<StereoPoseGraphEdge>& loops) {
    const auto index = [&](int id) {
      auto it = std::lower_bound(views.begin(), views.end(), id,
                                 [](const StereoFrame& f, int id) { return f.id < id; });
      return it != views.end() && it->id == id ? int(it - views.begin()) : -1;
    };
    for (auto edge : loops) {
      if (!edge.loop) continue;
      edge.from = index(edge.from);
      edge.to = index(edge.to);
      if (edge.from < 0 || edge.to <= edge.from) continue;
      loops_.push_back(edge);
    }
  }

  void ReportLoops(const std::filesystem::path& output, const Frames& views,
                   const Solution& seed) const {
    if (!config_.vehicle_motion) return;
    std::ofstream log(output / "multiview_loops.csv");
    log << "reference,current,translation_sigma_m,rotation_sigma_rad,error_m,yaw_error_rad\n";
    for (const auto& edge : loops_) {
      double r[4];
      LoopMeasurement<true> factor(edge);
      factor(seed.states.at(edge.from).pose.data(), seed.states.at(edge.to).pose.data(), r);
      log << views.at(edge.from).id << ',' << views.at(edge.to).id << ','
          << edge.translation_sigma_m << ',' << edge.rotation_sigma_rad << ','
          << Eigen::Map<Vector3>(r).norm() * edge.translation_sigma_m << ','
          << r[3] * edge.rotation_sigma_rad << '\n';
    }
    log.close();
    if (!log) throw std::runtime_error("Failed writing multiview loop diagnostics");
  }

  void ReportCalibration(const std::filesystem::path& output) const {
    if (startup_scale_) {
      std::ofstream log(output / "startup_scale.csv");
      log << "pivot_frame,ratio,agreement\n" << std::setprecision(16)
          << startup_scale_->pivot << ',' << startup_scale_->ratio << ','
          << startup_scale_->agreement << '\n';
      log.close();
      if (!log) throw std::runtime_error("Cannot write startup scale diagnostics");
    }
    gyro_.Write(output / "multiview_gyro.csv");
    if (config_.multiview_right_yaw_sigma_rad > 0.)
      right_yaw_.Write(output / "multiview_right_yaw.csv");
  }

  size_t RecoverStartup(const StereoSequence& reader,
                        const std::filesystem::path& output,
                        const Frames& frames, const Points& points,
                        size_t first, Solution& full) {
    if (!config_.monocular || !projection_.raw() ||
        !config_.rolling_shutter.value_or(false))
      return first;
    const StartupInputs input{reader, config_, cal_, imu_, motion_noise_,
                              factory_, publisher_, check_,
                              [&](int64_t a, int64_t b, const Bias& bias) {
                                return Delta(a, b, bias);
                              }};
    return RecoverMonocularStartup(input, output, frames, points, first, full);
  }

  bool Solve(const char* stage, Frames& views, Points& points, Solution& seed,
             double sigma, int iterations, const ReobservationStats& stats) {
    if (check_) check_();
    auto& states = seed.states;
    std::vector<Vector3> metric(points.size());
    std::vector<bool> used(points.size());
    WindowGeometry visual;
    visual.body_from_camera = cal_.body_from_camera;
    visual.scale = cal_.scale;
    visual.factory = &factory_;
    std::vector<AuxiliaryLandmark> auxiliary;
    CameraRotations rotations;
    ceres::Problem problem;
    const double camera_sigma = config_.multiview_camera_rotation_sigma_rad;
    double* right_rotation = nullptr;
    if (camera_sigma > 0.) {
      CameraRotationSupport support;
      for (size_t i = 0; i < views.size(); ++i)
        for (const auto& obs : views[i].observations)
          if (obs.right >= 0.)
            support.Observe(obs.point, i, {obs.right, obs.right_y});
      right_rotation = AddCameraRotation(problem, rotations, camera_rotations_, 1,
                                          camera_sigma, support);
    }
    size_t pixels = 0, auxiliary_pixels = 0, shared_pixels = 0, shared_points = 0;
    // The loss is immutable and owned once by Ceres, even when shared by
    // many factors. Keep non-unit depth information on its own factors.
    ceres::LossFunction* unit = nullptr;
    auto huber = [&](float information) {
      if (information != 1.f) return DepthWeightedHuber(2., information);
      if (!unit) unit = DepthWeightedHuber(2., 1.f);
      return unit;
    };
    const auto& noise = motion_noise_;
    gyro_.AddPrior(problem);
    rotation_trial_.AddPrior(problem);
    right_yaw_.AddPrior(problem);
    // Only a full rebuild can change camera height for the whole path.
    // The live graph has a fixed boundary in the original metric gauge.
    const double ground_height = cal_.batch_ground_height.value_or(0.);
    for (size_t i = 0; i < views.size(); ++i) {
      auto& view = views[i];
      publisher_.Stamp(view);
      double* s = states[i].pose.data();
      problem.AddParameterBlock(s, 6);
      problem.AddParameterBlock(s + 6, 9);
      if (rest_bias_) BoundRestBias(problem, s + 6, *rest_bias_);
      if ((view.ground_velocity || config_.vehicle_velocity) && i && Connected(i) &&
          std::none_of(stationary_.begin(), stationary_.end(), [&](const auto& w) {
            return view.timestamp >= w.begin && view.timestamp <= w.end;
          })) {
        if (view.ground_velocity) {
          AddGroundMotion(problem, states[i - 1], states[i],
                          views[i - 1].ground_velocity, *view.ground_velocity, ground_height);
        } else {
          const auto packet = imu_.At(view.timestamp + cal_.offset_ns);
          const double dt = (view.timestamp - views[i - 1].timestamp) * 1.e-9;
          AddVehicleVelocity(problem, states[i], *config_.vehicle_velocity,
                             packet.gyro, dt, history_response_);
        }
      }
      if (i && Connected(i)) {
        auto& prev = states[i - 1];
        const auto start = views[i - 1].timestamp;
        GyroResponseJacobian derivative;
        const auto d =
            (intervals_ && !rotation_trial_.Active())
                ? intervals_->at(i)->integration.Get(
                      imu_.Between(start + cal_.offset_ns,
                                   view.timestamp + cal_.offset_ns),
                      noise, *config_.online_vislam, prev.BiasValues(), nullptr,
                      history_response_)
                : Delta(start, view.timestamp, prev.BiasValues(), &derivative);
        double* a = prev.pose.data();
        if (rotation_trial_.Active())
          problem.AddResidualBlock(
              rotation_trial_.Motion(d, noise, derivative), nullptr, a, a + 6,
              s, s + 6, seed.gravity.data(), rotation_trial_.angle.data());
        else if (gyro_.Active())
          problem.AddResidualBlock(gyro_.Motion(d, noise, derivative), nullptr,
                                   a, a + 6, s, s + 6, seed.gravity.data(),
                                   gyro_.error.data());
        else
          problem.AddResidualBlock(MotionCost(d, noise), nullptr, a, a + 6, s,
                                   s + 6, seed.gravity.data());
      } else if (!connected_.empty()) {
        if (i + 1 == views.size() || !Connected(i + 1)) {
          // Only the six pose parameters have pixel support in a gap.
          problem.SetParameterBlockConstant(s + 6);
          if (view.observations.empty()) problem.SetParameterBlockConstant(s);
        } else if (i) {
          problem.AddResidualBlock(
              new ceres::AutoDiffCostFunction<RestartBias, 6, 9>(
                  new RestartBias{cal_.bias}), nullptr, s + 6);
        }
      }
      for (auto obs : view.observations) {
        const auto& point = points.at(obs.point);
        auto& x = metric[obs.point];
        if (!used[obs.point]) x = point.position * cal_.scale;
        used[obs.point] = true;
        obs.weight /= sigma;
        auto* loss = huber(point.depth_information);
        if (right_rotation && obs.right >= 0.)
          problem.AddResidualBlock(RotatingStereoCost(visual, obs), loss, s,
                                   x.data(), right_rotation);
        else if (right_yaw_.Active() && obs.right >= 0.)
          problem.AddResidualBlock(RightYawPixelCost(visual, obs), loss, s,
                                   x.data(), &right_yaw_.angle);
        else
          problem.AddResidualBlock(PixelCost(visual, obs), loss, s, x.data());
        ++pixels;
      }
      if (intervals_ && !intervals_->at(i)->sightings.empty()) {
        const auto& sightings = intervals_->at(i)->sightings;
        StereoFrame extra;
        extra.id = view.id;
        extra.timestamp = view.timestamp;
        for (size_t k = 0; k < sightings.size(); ++k) {
          const auto& hit = sightings[k];
          Observation o{static_cast<int>(k), hit.pixel};
          if (projection_.Visible(view.pose.Transform(hit.position), o, 1.,
                                  35.))
            extra.observations.push_back(o);
        }
        publisher_.Stamp(extra);
        for (const auto& o : extra.observations) {
          const auto& hit = sightings[o.point];
          problem.AddResidualBlock(
              ArchivedPixelCost(visual, o, hit.position, hit.whitening),
              huber(1.f), s);
        }
      }
    }
    if (!config_.auxiliary_cameras.empty()) {
      std::vector<CameraPose> world_from_body;
      world_from_body.reserve(states.size());
      for (const auto& s : states) world_from_body.push_back({s.Rotation(), s.Position()});
      auxiliary = BuildAuxiliaryLandmarks(views, world_from_body, metric,
                                           camera_rotations_);
      if (config_.auxiliary_mode == AuxiliaryMode::kShared)
        auxiliary.erase(std::remove_if(auxiliary.begin(), auxiliary.end(),
                            [](const auto& p) { return p.primary < 0; }), auxiliary.end());
      if (camera_sigma > 0.) {
        std::map<int, CameraRotationSupport> support;
        for (const auto& point : auxiliary) {
          if (point.primary < 0) continue;
          for (const auto& sample : point.samples)
            support[point.camera_id].Observe(point.primary, sample.slot, sample.pixel);
        }
        for (const auto& [id, matches] : support)
          AddCameraRotation(problem, rotations, camera_rotations_, id, camera_sigma, matches);
      }
      for (auto& point : auxiliary) {
        const auto rotation = rotations.find(point.camera_id);
        const bool shared = point.primary >= 0;
        auto& x = shared ? metric.at(point.primary) : point.position;
        if (shared) ++shared_points;
        for (const auto& sample : point.samples) {
          auto* pose = states.at(sample.slot).pose.data();
          // LK measurements lack primary subpixel patch refinement.
          const double noise = std::max(.75, sigma);
          if (rotation != rotations.end())
            problem.AddResidualBlock(RotatingAuxiliaryCost(point.model, sample.pixel, noise),
                                     huber(1.f), pose, x.data(), rotation->second.data());
          else
            problem.AddResidualBlock(AuxiliaryPixelCost(point.model, sample.pixel, noise),
                                     huber(1.f), pose, x.data());
          ++auxiliary_pixels;
          if (shared) ++shared_pixels;
        }
      }
    }
    AddStationary(problem, views, stationary_, states);
    RoadFit road;
    if (config_.vehicle_ground)
      road.Add(problem, views, states, metric, cal_.body_from_camera, road_height_, road_sigma_);
    for (const auto& edge : loops_) {
      ceres::CostFunction* cost;
      if (ResolveLoopModel(config_) == LoopModel::kGravity4DoF)
        cost = new ceres::AutoDiffCostFunction<LoopMeasurement<true>, 4, 6, 6>(
            new LoopMeasurement<true>(edge));
      else
        cost = new ceres::AutoDiffCostFunction<LoopMeasurement<false>, 6, 6, 6>(
            new LoopMeasurement<false>(edge));
      problem.AddResidualBlock(cost, new ceres::HuberLoss(3.),
                               states.at(edge.from).pose.data(), states.at(edge.to).pose.data());
    }
    problem.SetParameterBlockConstant(seed.gravity.data());
    double* first = states.front().pose.data();
    ceres_compat::SetManifold(problem, first,
                              ceres_compat::Subset(6, {3, 4, 5}));
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<NavigationAnchor, 9, 6, 9>(
            new NavigationAnchor(anchor_)),
        nullptr, first, first + 6);
    if (entry_speed_ && config_.vehicle_motion && config_.monocular) {
      const double speed = *entry_speed_;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<EntrySpeed, 1, 9>(
              new EntrySpeed{speed, std::hypot(.15, .03 * speed)}),
          new ceres::HuberLoss(2.5), first + 6);
    }
    for (size_t i = 0; i < fixed_; ++i) {
      // Car history has one boundary pose. The subset and NavigationAnchor
      // above already hold position, yaw and the unobservable tilt axes.
      // A turn can separate the other tilt axes from accelerometer bias.
      if (config_.vehicle_motion && config_.monocular && fixed_ == 1) continue;
      problem.SetParameterBlockConstant(states[i].pose.data());
      if (!config_.vehicle_motion)
        problem.SetParameterBlockConstant(states[i].pose.data() + 6);
    }
    ceres::Solver::Options options;
    // Each pixel sees exactly one landmark. Eliminate these independent
    // 3-vectors first and retain the complete pose/motion coupling.
    options.linear_solver_type = ceres::SPARSE_SCHUR;
    auto& order = options.linear_solver_ordering;
    order.reset(new ceres::ParameterBlockOrdering());
    for (size_t j = 0; j < metric.size(); ++j)
      if (used[j]) order->AddElementToGroup(metric[j].data(), 0);
    for (auto& point : auxiliary)
      if (point.primary < 0) order->AddElementToGroup(point.position.data(), 0);
    for (auto& state : states) {
      order->AddElementToGroup(state.pose.data(), 1);
      order->AddElementToGroup(state.pose.data() + 6, 1);
    }
    order->AddElementToGroup(seed.gravity.data(), 1);
    if (road.count) order->AddElementToGroup(&road.height, 1);
    if (gyro_.Active()) order->AddElementToGroup(gyro_.error.data(), 1);
    if (rotation_trial_.Active())
      order->AddElementToGroup(rotation_trial_.angle.data(), 1);
    if (right_yaw_.Active()) order->AddElementToGroup(&right_yaw_.angle, 1);
    for (auto& entry : rotations)
      order->AddElementToGroup(entry.second.data(), 1);
    options.initial_trust_region_radius = 1.e5;
    options.max_num_iterations = iterations;
    options.function_tolerance = 1.e-7;
    options.num_threads = std::clamp(config_.backend_threads, 1, 4);
    CancelCheck callback(check_);
    options.callbacks.push_back(&callback);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if (profile_) {
      profile_->auxiliary_pixels = auxiliary_pixels;
      profile_->shared_pixels = shared_pixels;
      profile_->shared_points = shared_points;
      profile_->road_points = road.count;
      profile_->road_height = road.height;
      profile_->ceres_ms += 1000. * summary.total_time_in_seconds;
      profile_->linear_ms += 1000. * summary.linear_solver_time_in_seconds;
      profile_->steps += int(summary.iterations.size());
    }
    log_ << stage << ',' << states.size() << ',' << pixels << ',' << stats.pairs
         << ',' << stats.verified_pairs << ',' << stats.linked << ','
         << stats.aligned << ',' << stats.rejected << ','
         << summary.initial_cost << ',' << summary.final_cost << ','
         << summary.num_successful_steps << ','
         << summary.num_unsuccessful_steps << ','
         << summary.total_time_in_seconds << ',' << stats.searches << ','
         << stats.refound << ',' << stats.revisit_support << ','
         << stats.wide_pairs << ',' << stats.wide_verified << ','
         << stats.wide_confirmed << ',' << stats.wide_linked << ','
         << road.count << ',' << road.height;
    if (!config_.auxiliary_cameras.empty())
      log_ << ',' << auxiliary_pixels << ',' << shared_pixels << ',' << shared_points;
    WriteCameraRotations(log_, config_, &rotations);
    log_ << '\n';
    if (!intervals_)
      std::cout << "Multiview VI " << stage << " " << states.size()
                << " states, " << pixels << " pixels. " << summary.BriefReport()
                << std::endl;
    if (!summary.IsSolutionUsable() && intervals_) return false;
    if (!summary.IsSolutionUsable())
      throw std::runtime_error("Multiview VI failed at " + std::string(stage));
    // A gyro-axis probe is a throwaway solve. Do not publish its angles.
    if (camera_sigma > 0. && !rotation_trial_.Active()) {
      camera_rotations_ = rotations;
      if (right_rotation)
        corrected_from_right_ = RotationIncrement(rotations.at(1)).transpose();
      if (profile_) profile_->camera_rotations = rotations;
    }
    for (size_t i = 0; i < views.size(); ++i)
      views[i].pose = CameraFromState(states[i], cal_);
    for (size_t j = 0; j < points.size(); ++j)
      if (used[j]) points[j].position = metric[j] / cal_.scale;
    return true;
  }

 private:
  bool Connected(size_t i) const { return connected_.empty() || connected_[i]; }
  std::vector<bool> connected_;
  std::vector<StereoPoseGraphEdge> loops_;
  std::optional<StartupScale> startup_scale_;
  const StereoConfig& config_;
  const Calibration& cal_;
  const ImuData& imu_;
  ImuNoise motion_noise_;
  GyroResponseFit gyro_;
  GyroRotationFit rotation_trial_;
  Matrix3 history_response_ = Matrix3::Identity();
  RightYawFit right_yaw_;
  CameraRotations camera_rotations_;
  Matrix3 corrected_from_right_ = Matrix3::Identity();
  const Check& check_;
  const std::vector<StationaryWindow>& stationary_;
  std::ostream& log_;
  SessionId session_;
  ViewProjection projection_;
  std::shared_ptr<const StereoObservationGeometry> geometry_;
  std::shared_ptr<const ObservationNoise> noise_;
  StereoFactorFactory factory_;
  ObservationPublisher publisher_;
  NavigationAnchor anchor_;
  std::optional<RestBiasLimits> rest_bias_;
  size_t fixed_ = 0;
  std::optional<double> road_height_;
  double road_sigma_ = 0.;
  std::optional<double> entry_speed_;
  HistoryFit* profile_ = nullptr;
  const std::vector<HistoryEdge*>* intervals_ = nullptr;
};

struct ViewSelection {
  std::vector<size_t> indices;
  // Incoming edge of each selected view. Empty denotes one continuous chain.
  std::vector<bool> connected;
};

ViewSelection SelectViews(const Frames& frames, const ImuData& imu, int64_t offset,
                          const std::filesystem::path& output,
                          const std::vector<StereoPoseGraphEdge>& loops) {
  size_t first = 0;
  while (first < frames.size() &&
         (frames[first].status == "placeholder" ||
          frames[first].timestamp + offset < imu.packets().front().timestamp))
    ++first;
  if (first + 2 >= frames.size())
    throw std::runtime_error("Insufficient IMU coverage for multiview VI");
  std::vector<bool> incoming(frames.size());
  size_t valid = 0;
  for (size_t i = first + 1; i < frames.size(); ++i) {
    incoming[i] = imu.CoversInterval(frames[i - 1].timestamp + offset,
                                     frames[i].timestamp + offset);
    valid += incoming[i];
  }
  if (!valid) throw std::runtime_error("No continuous IMU intervals for multiview VI");
  ViewSelection result;
  auto& indices = result.indices;
  std::unordered_set<int> closure;
  for (const auto& edge : loops)
    if (edge.loop) {
      closure.insert(edge.from);
      closure.insert(edge.to);
    }
  indices.push_back(first);
  for (size_t i = first + 1; i + 1 < frames.size(); ++i) {
    const auto dt = frames[i].timestamp - frames[indices.back()].timestamp;
    // Retain every visual measurement in the outage, including both
    // endpoints. Only a complete chain may be collapsed to one IMU edge.
    if (!incoming[i] || !incoming[i + 1] || closure.count(frames[i].id) ||
        (frames[i].keyframe && dt >= 199999000) || dt >= 399999000)
      indices.push_back(i);
  }
  if (indices.size() == 1) indices.push_back((first + frames.size() - 1) / 2);
  indices.push_back(frames.size() - 1);
  if (valid + 1 < frames.size() - first)
    for (const auto index : indices) result.connected.push_back(incoming[index]);

  std::ofstream log(output / "multiview_coverage.csv");
  log << "frame,timestamp_ns,imu_from_previous,selected,imu_from_previous_selected,"
         "motion_supported\n";
  auto next = indices.begin();
  for (size_t i = 0; i < frames.size(); ++i) {
    const bool selected = next != indices.end() && i == *next;
    if (selected) ++next;
    const bool motion = incoming[i] || (i + 1 < frames.size() && incoming[i + 1]);
    log << frames[i].id << ',' << frames[i].timestamp << ',' << incoming[i] << ','
        << selected << ',' << (selected && incoming[i]) << ',' << motion << '\n';
  }
  log.close();
  if (!log) throw std::runtime_error("Failed writing multiview coverage");
  return result;
}

// Leave online associations intact. A landmark supported only by skipped
// exposures follows its original host, including the change of orientation.
void Install(const ViewProjection& camera, const Solution& full,
             const Calibration& cal, const Frames& views,
             const Points& optimized, Frames& frames, Points& points) {
  std::vector<bool> accepted(points.size()), transported(points.size());
  for (const auto& v : views) {
    for (const auto& o : v.observations) {
      const Vector3 p =
          v.pose.Transform(optimized[o.point].position) * cal.scale;
      const double old_depth = camera.Depth(frames.at(v.id).pose.Transform(
                                   points[o.point].position)) *
                               cal.scale;
      const double depth = camera.Depth(p);
      if (p.allFinite() && depth > .05 && old_depth > .05 &&
          depth < 5. * old_depth && depth > .2 * old_depth)
        accepted[o.point] = true;
    }
  }
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    const CameraPose updated = CameraFromState(full.states[i], cal);
    for (const auto& o : f.observations) {
      if (transported.at(o.point)) continue;
      auto& x = points[o.point].position;
      x = accepted[o.point] ? optimized[o.point].position
                            : Inverse(updated).Transform(f.pose.Transform(x));
      transported[o.point] = true;
    }
    f.pose = updated;
  }
}
}  // namespace

HistoryFit FitHistory(const StereoSequence& reader, const StereoConfig& config,
                      const ImuData& imu, const Calibration& calibration,
                      const std::vector<StationaryWindow>& stationary,
                      Frames& views, Points& points, Solution& seed,
                      const std::vector<HistoryEdge*>& intervals,
                      const HistoryFitOptions& options, const Check& check,
                      std::ostream& log) {
  HistoryFit fit;
  if (views.size() < 3 || options.fixed >= views.size() ||
      views.size() != seed.states.size())
    return fit;
  fit.pixels = Screen(ViewProjection(reader), views, points, 1., 12.);
  if (fit.pixels < views.size() * 15 || views.back().observations.size() < 10)
    return fit;
  Batch batch(reader, config, calibration, imu, check, stationary, log);
  batch.SetHistoryBoundary(seed.states, views.front().timestamp, views.back().timestamp,
                           options, intervals, fit);
  const double sigma = .6 * config.visual_sigma;
  // A mature async history is warm-started at the last joint fit. Preserve
  // the full initialization and use a shorter inlier pass once the oldest
  // states have been fixed. No measurements are culled to meet a time limit.
  const bool warm = config.async_history && options.fixed && !options.first;
  // Single-view pinhole depth during weak excitation needs one extra
  // relinearization. Stereo disparity and the wider raw field of view
  // both give better support for a short update.
  const int warm_steps = config.monocular && !ViewProjection(reader).raw() ? 3 : 2;
  if (!batch.Solve("history", views, points, seed, sigma,
                   options.first ? 14 : warm ? warm_steps : 4, {}))
    return fit;
  if (options.polish &&
      Screen(ViewProjection(reader), views, points, 1., 1.3, 0.,
             batch.CorrectedFromRight()) > 0 &&
      !batch.Solve("inlier", views, points, seed, .5 * config.visual_sigma, warm ? 1 : 3,
                   {}))
    return fit;
  Screen(ViewProjection(reader), views, points, 1., 2.5, 0., batch.CorrectedFromRight());
  fit.supported = views.back().observations.size();
  fit.usable = fit.supported >= 10;
  if (fit.usable && options.gyro_rotation_sigma > 0.)
    fit.gyro_rotation =
        batch.ProbeRotation(options.gyro_rotation_sigma, views, points, seed);
  return fit;
}

Solution SolveMultiviewBatch(const StereoSequence& reader,
                             const std::filesystem::path& dataset,
                             const std::filesystem::path& output,
                             Frames& frames, Points& points,
                             const StereoConfig& config,
                             const std::vector<StationaryWindow>& stationary,
                             const Check& checkpoint, const Calibration& cal,
                             const std::vector<StereoPoseGraphEdge>& loops) {
  ImuData imu(dataset);
  imu.ScaleNoise(config);
  const auto selection = SelectViews(frames, imu, cal.offset_ns, output, loops);
  const auto& indices = selection.indices;
  Frames views;
  views.reserve(indices.size());
  for (const auto i : indices) views.push_back(frames[i]);
  auto optimized = points;
  Solution seed;
  ReobservationStats stats;
  std::ofstream log(output / "multiview.csv");
  if (!log) throw std::runtime_error("Cannot write multiview diagnostics");
  log << "stage,states,pixels,candidate_pairs,verified_pairs,linked,aligned,"
         "alignment_rejected,initial_cost,final_cost,accepted_steps,rejected_"
         "steps,solve_s,searches,refound,revisit_support,wide_pairs,wide_"
         "verified,wide_confirmed,wide_linked,road_points,road_height_m";
  if (!config.auxiliary_cameras.empty())
    log << ",auxiliary_pixels,shared_pixels,shared_points";
  WriteCameraRotations(log, config);
  log << '\n'
      << std::setprecision(16);
  Batch batch(reader, config, cal, imu, checkpoint, stationary, log);
  batch.Initialize(views, optimized, seed, selection.connected);
  batch.SetLoops(views, loops);
  const auto screen = [&](double gate) {
    if (!Screen(ViewProjection(reader), views, optimized, cal.scale, gate,
                batch.RightYaw(), batch.CorrectedFromRight()))
      throw std::runtime_error("No supported multiview landmarks");
  };
  const int iterations = config.global_iterations;
  const double sigma = config.visual_sigma;
  screen(40.);
  batch.Solve("metric", views, optimized, seed, sigma, iterations, stats);
  screen(2.);
  // A pose graph and long-range image searches are independent. Preserve
  // comparable refinement passes on existing tracks in an ablation.
  const bool revisit = config.vi_revisits;
  if (revisit) LinkViews(reader, views, optimized, cal.scale, checkpoint, stats);
  batch.Solve(revisit ? "links" : "local", views, optimized, seed, sigma, iterations, stats);
  screen(1.3);
  AlignTracks(reader, views, optimized, checkpoint, stats);
  batch.Solve("alignment", views, optimized, seed, sigma, iterations, stats);
  screen(1.);
  RefindTracks(reader, views, optimized, cal.scale, checkpoint, stats, revisit);
  batch.Solve("projection", views, optimized, seed, sigma * .7, iterations,
              stats);
  screen(.8);
  const bool revisited = revisit &&
      RecoverRevisits(reader, views, optimized, cal.scale, checkpoint, stats);
  if (revisited)
    batch.Solve("revisits", views, optimized, seed, sigma, iterations, stats);
  for (int round = 0; round < config.inertial_rounds; ++round) {
    if (revisited || round) screen(.8);
    if (!round) batch.BeginRefinement(views, optimized, seed);
    batch.Solve("refinement", views, optimized, seed, sigma * .5, iterations,
                stats);
  }
  screen(1.);
  batch.ReportCalibration(output);
  batch.ReportLoops(output, views, seed);
  log.close();
  if (!log) throw std::runtime_error("Failed writing multiview diagnostics");

  Solution full;
  full.gravity = seed.gravity;
  full.states.resize(frames.size());
  ExpandBatchSeed(
      frames, indices, seed,
      [&](size_t i, const Bias& bias) {
        if (checkpoint && i % 32 == 0) checkpoint();
        return batch.Delta(frames[i].timestamp, frames[i + 1].timestamp, bias);
      },
      full.states, selection.connected);
  const size_t first = indices.front();
  // A camera can start before imu0. Preserve any earlier visual pose in
  // its original anchor frame. No extrapolated IMU samples enter the graph.
  for (size_t i = 0; i < first; ++i) {
    const auto relative = Compose(frames[i].pose, Inverse(frames[first].pose));
    const auto pose = Compose(relative, views.front().pose);
    const Matrix3 r =
        pose.rotation.transpose() * cal.body_from_camera.rotation.transpose();
    full.states[i].SetPose(
        r, cal.scale * pose.Center() - r * cal.body_from_camera.translation);
  }
  if (checkpoint) checkpoint();
  Install(ViewProjection(reader), full, cal, views, optimized, frames, points);
  const size_t recovered = batch.RecoverStartup(reader, output, frames, points, first, full);
  WriteInertialSolution(output / "inertial_states.csv", frames, full, recovered);
  full.geometry_changed = full.points_changed = true;
  return full;
}
}  // namespace keyframe::inertial
