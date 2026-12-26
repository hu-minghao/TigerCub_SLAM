#include <ceres/ceres.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/inertial_residuals.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/vislam_observability.h"
#include "vislam_batch.h"
#include "vislam_factors.h"
#include "vislam_gyro_response.h"
#include "vislam_history.h"
#include "vislam_projection.h"
#include "vislam_landmark_precision.h"
#include "vislam_reobservation.h"
#include "vislam_right_yaw.h"
#include "vislam_startup_recovery.h"
#include "vislam_startup_scale.h"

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
              double yaw = 0.) {
  std::vector<TrackSupport> support(points.size());
  for (auto& f : frames) {
    auto& obs = f.observations;
    obs.erase(
        std::remove_if(
            obs.begin(), obs.end(),
            [&](const auto& o) {
              const auto& x = points.at(o.point).position;
              if (!camera.Visible(f.pose.Transform(x), o, scale, gate, yaw))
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

  void Initialize(Frames& views, Points& points, Solution& seed) {
    seed.states.resize(views.size());
    seed.gravity = VislamWindow::Gravity();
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
    const bool check_scale = config_.monocular && config_.async_history &&
        config_.rolling_shutter.value_or(false) && cal_.mono_alignment_ns &&
        std::none_of(views.begin(), views.end(), [](const auto& f) {
          return f.status == "placeholder";
        });
    std::vector<StartupInterval> intervals;
    size_t last_unscaled = 0;
    if (check_scale) intervals.reserve(views.size() - 1);
    for (size_t i = 0; i + 1 < views.size(); ++i) {
      const auto d = integrate(i);
      states[i].Velocity() = (states[i + 1].Position() - states[i].Position() -
                              .5 * seed.gravity * d.dt * d.dt -
                              states[i].Rotation() * d.position) /
                             d.dt;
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
    states.back().Velocity() = states[states.size() - 2].Velocity();
    if (config_.monocular)
      SeedMonocularGaps(views, integrate, seed.gravity, states);
    anchor_ = {states.front(), WeakTiltProjector(states)};
  }

  void SetHistoryBoundary(const std::vector<State>& states,
                          const HistoryFitOptions& options,
                          const std::vector<HistoryEdge*>& intervals,
                          HistoryFit& profile) {
    profile_ = &profile;
    motion_noise_ = Scale(imu_.noise(), options.noise);
    intervals_ = &intervals;
    history_response_ = options.gyro_response;
    fixed_ = options.fixed;
    anchor_ = {states.front(), WeakTiltProjector(states), .0005,
               kMonoAccelSigma};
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
    ceres::Problem problem;
    size_t pixels = 0;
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
    for (size_t i = 0; i < views.size(); ++i) {
      auto& view = views[i];
      publisher_.Stamp(view);
      double* s = states[i].pose.data();
      problem.AddParameterBlock(s, 6);
      problem.AddParameterBlock(s + 6, 9);
      if (i) {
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
      }
      for (auto obs : view.observations) {
        const auto& point = points.at(obs.point);
        auto& x = metric[obs.point];
        if (!used[obs.point]) x = point.position * cal_.scale;
        used[obs.point] = true;
        obs.weight /= sigma;
        auto* loss = huber(point.depth_information);
        if (right_yaw_.Active() && obs.right >= 0.)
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
    AddStationary(problem, views, stationary_, states);
    problem.SetParameterBlockConstant(seed.gravity.data());
    double* first = states.front().pose.data();
    ceres_compat::SetManifold(problem, first,
                              ceres_compat::Subset(6, {3, 4, 5}));
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<NavigationAnchor, 9, 6, 9>(
            new NavigationAnchor(anchor_)),
        nullptr, first, first + 6);
    for (size_t i = 0; i < fixed_; ++i) {
      problem.SetParameterBlockConstant(states[i].pose.data());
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
    for (auto& state : states) {
      order->AddElementToGroup(state.pose.data(), 1);
      order->AddElementToGroup(state.pose.data() + 6, 1);
    }
    order->AddElementToGroup(seed.gravity.data(), 1);
    if (gyro_.Active()) order->AddElementToGroup(gyro_.error.data(), 1);
    if (rotation_trial_.Active())
      order->AddElementToGroup(rotation_trial_.angle.data(), 1);
    if (right_yaw_.Active()) order->AddElementToGroup(&right_yaw_.angle, 1);
    options.initial_trust_region_radius = 1.e5;
    options.max_num_iterations = iterations;
    options.function_tolerance = 1.e-7;
    options.num_threads = std::clamp(config_.backend_threads, 1, 4);
    CancelCheck callback(check_);
    options.callbacks.push_back(&callback);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if (profile_) {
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
         << stats.wide_confirmed << ',' << stats.wide_linked << '\n';
    if (!intervals_)
      std::cout << "Multiview VI " << stage << " " << states.size()
                << " states, " << pixels << " pixels. " << summary.BriefReport()
                << std::endl;
    if (!summary.IsSolutionUsable() && intervals_) return false;
    if (!summary.IsSolutionUsable())
      throw std::runtime_error("Multiview VI failed at " + std::string(stage));
    for (size_t i = 0; i < views.size(); ++i)
      views[i].pose = CameraFromState(states[i], cal_);
    for (size_t j = 0; j < points.size(); ++j)
      if (used[j]) points[j].position = metric[j] / cal_.scale;
    return true;
  }

 private:
  std::optional<StartupScale> startup_scale_;
  const StereoConfig& config_;
  const Calibration& cal_;
  const ImuData& imu_;
  ImuNoise motion_noise_;
  GyroResponseFit gyro_;
  GyroRotationFit rotation_trial_;
  Matrix3 history_response_ = Matrix3::Identity();
  RightYawFit right_yaw_;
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
  size_t fixed_ = 0;
  HistoryFit* profile_ = nullptr;
  const std::vector<HistoryEdge*>* intervals_ = nullptr;
};

std::vector<size_t> SelectViews(const Frames& frames, const ImuData& imu,
                                int64_t offset) {
  size_t first = 0;
  while (first < frames.size() &&
         (frames[first].status == "placeholder" ||
          frames[first].timestamp + offset < imu.packets().front().timestamp))
    ++first;
  if (first + 2 >= frames.size() ||
      frames.back().timestamp + offset > imu.packets().back().timestamp)
    throw std::runtime_error("Insufficient IMU coverage for multiview VI");
  std::vector<size_t> indices{first};
  for (size_t i = first + 1; i + 1 < frames.size(); ++i) {
    const auto dt = frames[i].timestamp - frames[indices.back()].timestamp;
    if ((frames[i].keyframe && dt >= 199999000) || dt >= 399999000)
      indices.push_back(i);
  }
  if (indices.size() == 1) indices.push_back((first + frames.size() - 1) / 2);
  indices.push_back(frames.size() - 1);
  return indices;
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
  batch.SetHistoryBoundary(seed.states, options, intervals, fit);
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
      Screen(ViewProjection(reader), views, points, 1., 1.3) > 0 &&
      !batch.Solve("inlier", views, points, seed, .5 * config.visual_sigma, warm ? 1 : 3,
                   {}))
    return fit;
  Screen(ViewProjection(reader), views, points, 1., 2.5);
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
                             const Check& checkpoint, const Calibration& cal) {
  ImuData imu(dataset);
  imu.ScaleNoise(config);
  const auto indices = SelectViews(frames, imu, cal.offset_ns);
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
         "verified,wide_confirmed,wide_linked\n"
      << std::setprecision(16);
  Batch batch(reader, config, cal, imu, checkpoint, stationary, log);
  batch.Initialize(views, optimized, seed);
  const auto screen = [&](double gate) {
    if (!Screen(ViewProjection(reader), views, optimized, cal.scale, gate,
                batch.RightYaw()))
      throw std::runtime_error("No supported multiview landmarks");
  };
  const int iterations = config.global_iterations;
  const double sigma = config.visual_sigma;
  screen(40.);
  batch.Solve("metric", views, optimized, seed, sigma, iterations, stats);
  screen(2.);
  LinkViews(reader, views, optimized, cal.scale, checkpoint, stats);
  batch.Solve("links", views, optimized, seed, sigma, iterations, stats);
  screen(1.3);
  AlignTracks(reader, views, optimized, checkpoint, stats);
  batch.Solve("alignment", views, optimized, seed, sigma, iterations, stats);
  screen(1.);
  RefindTracks(reader, views, optimized, cal.scale, checkpoint, stats);
  batch.Solve("projection", views, optimized, seed, sigma * .7, iterations,
              stats);
  screen(.8);
  const bool revisited =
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
      full.states);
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
