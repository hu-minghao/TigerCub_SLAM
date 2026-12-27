#include "tiger_vslam/depth_loss.h"
#include <ceres/ceres.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "tiger_vslam/camera_projection_cost.h"
#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/inertial_batch.h"
#include "tiger_vslam/inertial_residuals.h"
#include "tiger_vslam/vislam_calibration.h"
#include "tiger_vslam/vislam_observability.h"
#include "vislam_batch.h"

namespace keyframe {
namespace {
using Bias = inertial::Bias;
using State = inertial::State;
Matrix3 Skew(const Vector3& a) {
  Matrix3 h;
  h << 0, -a.z(), a.y(), a.z(), 0, -a.x(), -a.y(), a.x(), 0;
  return h;
}
Matrix3 Rotation(const double* x) {
  const Eigen::Map<const Vector3> a(x);
  const double t = a.norm();
  if (t < 1e-12) return Matrix3::Identity();
  return Eigen::AngleAxisd(t, a / t).toRotationMatrix();
}
Matrix3 Right(const Vector3& a) {
  const double t = a.norm();
  const Matrix3 h = Skew(a);
  if (t < 1e-5) return Matrix3::Identity() - .5 * h + h * h / 6;
  return Matrix3::Identity() - (1 - std::cos(t)) / (t * t) * h +
         (t - std::sin(t)) / (t * t * t) * h * h;
}

// Raw fisheye projection in the full-batch solve. The state is
// [rotation(W<-B), position(W), velocity, biases] (or 9D without biases);
// the camera model cost owns the physical lens projection and noise
// whitening. Geometry and lever arm match NavigationReprojection.
class ModelReprojectionCost final : public ceres::CostFunction {
 public:
  ModelReprojectionCost(
      const std::shared_ptr<const StereoModelContext>& model,
      const Observation& observation, double sigma,
      const Matrix3& body_from_camera, const Vector3& camera_in_body,
      int state_size)
      : projection_(MakeProjection(model, observation)),
        camera_from_body_{body_from_camera.transpose(),
                          -body_from_camera.transpose() * camera_in_body},
        inv_sigma_(sigma > 0 ? 1. / sigma : 1.),
        state_size_(state_size) {
    set_num_residuals(projection_->num_residuals());
    *mutable_parameter_block_sizes() = {state_size_, 3};
  }
  bool Evaluate(double const* const* p, double* residual,
                double** jac) const override {
    const Matrix3 body_from_world = Rotation(p[0]).transpose();
    const Vector3 b = body_from_world * (Eigen::Map<const Vector3>(p[1]) -
                                         Eigen::Map<const Vector3>(p[0] + 3));
    const Vector3 pc = camera_from_body_.Transform(b);
    const double identity[6]{};
    const double* params[] = {identity, pc.data()};
    double data[12] = {};
    double* inner[] = {nullptr, data};
    if (!projection_->Evaluate(params, residual, jac ? inner : nullptr))
      return false;
    const int n = num_residuals();
    for (int k = 0; k < n; ++k) residual[k] *= inv_sigma_;
    if (!jac) return true;
    const Eigen::Matrix<double, Eigen::Dynamic, 3, 0, 4, 3> d =
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 3,
                                       Eigen::RowMajor>>(data, n, 3) *
        camera_from_body_.rotation * inv_sigma_;
    if (jac[0]) {
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                               Eigen::RowMajor>> j(jac[0], n, state_size_);
      j.leftCols<3>() =
          d * Skew(b) * Right(Eigen::Map<const Vector3>(p[0]));
      j.middleCols<3>(3) = -d * body_from_world;
      if (state_size_ > 6) j.rightCols(state_size_ - 6).setZero();
    }
    if (jac[1])
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3,
                               Eigen::RowMajor>>(jac[1], n, 3) =
          d * body_from_world;
    return true;
  }

 private:
  static std::unique_ptr<ceres::CostFunction> MakeProjection(
      const std::shared_ptr<const StereoModelContext>& model,
      const Observation& observation) {
    StereoProjectionCosts costs(model);
    return costs.MakeCost(observation);
  }
  std::unique_ptr<ceres::CostFunction> projection_;
  CameraPose camera_from_body_;
  double inv_sigma_;
  int state_size_;
};

using inertial::NavigationAnchor;
class Checkpoint : public ceres::IterationCallback {
 public:
  Checkpoint(const std::function<void()>& callback,
             std::function<void(int)> progress, std::ostream& diagnostics)
      : callback_(callback),
        progress_(std::move(progress)),
        diagnostics_(diagnostics) {}
  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary& iteration) override {
    std::cout << "Inertial iteration " << iteration.iteration << ": cost "
              << iteration.cost << std::endl;
    diagnostics_ << iteration.iteration << ',' << iteration.cost << ','
                 << iteration.cost_change << ',' << iteration.gradient_max_norm
                 << ',' << iteration.step_norm << ','
                 << iteration.relative_decrease << ','
                 << iteration.trust_region_radius << ','
                 << iteration.linear_solver_iterations << ','
                 << iteration.step_is_successful << '\n';
    diagnostics_.flush();
    if (!diagnostics_)
      throw std::runtime_error("Cannot write solver iterations");
    if (progress_ && iteration.iteration % 5 == 0)
      progress_(iteration.iteration);
    if (callback_) callback_();
    return ceres::SOLVER_CONTINUE;
  }

 private:
  const std::function<void()>& callback_;
  std::function<void(int)> progress_;
  std::ostream& diagnostics_;
};

}  // namespace

inertial::Solution SolveInertialBatch(
    const EurocReader& reader, const std::filesystem::path& dataset,
    const std::filesystem::path& output, std::vector<StereoFrame>& frames,
    std::vector<Landmark>& points, const StereoConfig& config,
    const std::vector<StationaryWindow>& stationary,
    const std::function<void()>& checkpoint,
    const inertial::Calibration* calibrated,
    const std::vector<StereoPoseGraphEdge>& loops) {
  if (frames.size() < 3)
    throw std::runtime_error("Inertial optimization needs three frames");
  if (calibrated && (!config.online_vislam || config.constant_inertial_bias))
    throw std::invalid_argument("Invalid calibrated IMU batch configuration");
  if (config.inertial_solver == "multiview") {
    if (!calibrated || reader.imageMode() != config.image_mode)
      throw std::invalid_argument(
          "Multiview VI needs calibration in the working camera model");
    return inertial::SolveMultiviewBatch(reader, dataset, output, frames,
                                         points, config, stationary,
                                         checkpoint, *calibrated, loops);
  }
  if (calibrated && config.monocular &&
      frames.front().status == "placeholder") {
    // A verified takeoff pair may start after both sensors start recording.
    // These leading slots have no visual anchor and can precede imu0. Keep
    // their frame IDs, but never integrate or publish measurements for them.
    const auto first = std::find_if(frames.begin(), frames.end(),
                                    [](const StereoFrame& f) {
                                      return f.status != "placeholder";
                                    });
    std::vector<StereoFrame> supported(first, frames.end());
    auto result = SolveInertialBatch(reader, dataset, output, supported, points,
                                     config, stationary, checkpoint, calibrated);
    result.states.insert(result.states.begin(), first - frames.begin(), State{});
    std::move(supported.begin(), supported.end(), first);
    return result;
  }
  const int iterations = config.global_iterations;
  const double visual_sigma = config.visual_sigma;
  const bool constant_bias = config.constant_inertial_bias;
  const double gravity_sigma = config.gravity_sigma;
  ImuData imu(dataset);
  if (config.online_vislam) imu.ScaleNoise(config);
  const double scale = calibrated ? calibrated->scale : 1.;
  const int64_t offset = calibrated ? calibrated->offset_ns : 0;
  const auto integrate =
      calibrated && config.online_vislam == PreintegrationMethod::kTangent
          ? TangentPreintegrate
          : Preintegrate;
  // Metric point parameters, IMU lever arm and gravity are all in metres.
  // Scale the stereo baseline with the visual map to preserve pixel geometry.
  Camera camera = reader.camera();
  camera.baseline *= scale;
  Matrix3 body_from_rectified =
      reader.body_from_camera().topLeftCorner<3, 3>() *
      reader.rectification().transpose();
  Vector3 camera_in_body = reader.body_from_camera().topRightCorner<3, 1>();
  if (calibrated) {
    body_from_rectified = calibrated->body_from_camera.rotation;
    camera_in_body = calibrated->body_from_camera.translation;
  }
  const Matrix3 rectified_from_body = body_from_rectified.transpose();
  Matrix3 body_from_physical = reader.body_from_camera().topLeftCorner<3, 3>();
  if (calibrated) body_from_physical = body_from_rectified * reader.rectification();
  std::vector<State> states(frames.size());
  std::vector<std::vector<ImuSample>> intervals;
  intervals.reserve(frames.size() - 1);
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& state = states[i];
    const Matrix3 rotation =
        frames[i].pose.rotation.transpose() * rectified_from_body;
    const Eigen::AngleAxisd axis(rotation);
    const Vector3 vector = axis.axis() * axis.angle();
    const Vector3 position =
        scale * frames[i].pose.Center() - rotation * camera_in_body;
    for (int k = 0; k < 3; ++k) {
      state.pose[k] = vector[k];
      state.pose[k + 3] = position[k];
    }
    if (i) {
      intervals.push_back(imu.Between(frames[i - 1].timestamp + offset,
                                      frames[i].timestamp + offset));
    }
  }
  Vector3 gravity;
  if (calibrated) {
    gravity = inertial::VislamWindow::Gravity(config.gravity_magnitude);
    for (auto& state : states) state.BiasValues() = calibrated->bias;
    for (size_t i = 0; i < intervals.size(); ++i) {
      const auto d = integrate(intervals[i], imu.noise(), calibrated->bias);
      states[i].Velocity() =
          (states[i + 1].Position() - states[i].Position() -
           .5 * gravity * d.dt * d.dt - states[i].Rotation() * d.position) /
          d.dt;
    }
    states.back().Velocity() = states[states.size() - 2].Velocity();
    if (config.monocular)
      inertial::SeedMonocularGaps(frames, [&](size_t k) {
        return integrate(intervals[k], imu.noise(), calibrated->bias);
      }, gravity, states);
  } else {
    gravity = inertial::InitializeNavigation(states, frames, intervals, imu,
                                             config, stationary);
  }
  NavigationAnchor anchor{states.front(), Eigen::Matrix2d::Zero()};
  if (calibrated) anchor.weak_tilt = inertial::WeakTiltProjector(states);
  Bias shared_bias = states.front().BiasValues();
  // Solver point parameters contain only residual-participating IDs. Stage
  // them once and compare at writeback; do not copy the archival point vector.
  std::unordered_map<int, size_t> point_slots;
  std::vector<int> point_ids;
  std::vector<Vector3> positions;
  // A lone monocular ray has no depth. Such points have no reduced
  // information for the poses and would make a Schur block singular.
  std::unordered_map<int, int> first_view;
  if (config.monocular)
    for (const auto& frame : frames)
      for (const auto& obs : frame.observations) {
        auto [it, inserted] = first_view.emplace(obs.point, frame.id);
        if (!inserted && it->second != frame.id) it->second = -1;
      }
  if (config.inertial_rounds > 0)
    for (const auto& frame : frames)
      for (const auto& feature : frame.observations) {
        if (config.monocular && first_view.at(feature.point) >= 0) continue;
        const auto inserted =
            point_slots.emplace(feature.point, positions.size());
        if (!inserted.second) continue;
        point_ids.push_back(feature.point);
        positions.push_back(scale * points.at(feature.point).position);
      }
  bool geometry_changed = false, points_changed = false;
  if (calibrated && config.inertial_solver == "staged" && frames.size() >= 12) {
    // Solve the long-wavelength motion first. Prefer real keyframes,
    // inserting an ordinary IMU state when the chronological gap grows.
    // There is no coarse pose factor or marginalized prior in the final BA.
    std::vector<size_t> indices{0};
    for (size_t i = 1; i + 1 < frames.size(); ++i) {
      const auto elapsed = frames[i].timestamp - frames[indices.back()].timestamp;
      if ((frames[i].keyframe && elapsed >= 199999000) || elapsed >= 399999000)
        indices.push_back(i);
    }
    indices.push_back(frames.size() - 1);
    if (indices.size() >= 3 && indices.size() < frames.size()) {
      std::vector<StereoFrame> selected;
      for (size_t i : indices) selected.push_back(frames[i]);
      auto reduced = config;
      reduced.inertial_solver = indices.size() <= 750 ? "sparse" : "jacobi";
      reduced.inertial_rounds = 1;
      auto seed_points = points;
      const auto coarse_output = output / "coarse";
      std::filesystem::create_directories(coarse_output);
      const auto seed = SolveInertialBatch(
          reader, dataset, coarse_output, selected, seed_points, reduced,
          stationary, checkpoint, calibrated);
      inertial::ExpandBatchSeed(frames, indices, seed,
                      [&](size_t k, const Bias& bias) {
                        return integrate(intervals[k], imu.noise(), bias);
                      }, states);
      // Short tracks absent from the sparse problem follow their host.
      // Check depth and displacement at the host before reusing a coarse point.
      std::vector<bool> seeded(positions.size(), false);
      for (size_t i = 0; i < frames.size(); ++i) {
        const auto& s = states[i];
        const Matrix3 rotation = s.Rotation() * body_from_rectified;
        const Vector3 center = s.Position() + s.Rotation() * camera_in_body;
        for (const auto& feature : frames[i].observations) {
          const auto it = point_slots.find(feature.point);
          if (it == point_slots.end() || seeded[it->second]) continue;
          const size_t slot = it->second;
          seeded[slot] = true;
          const auto& original = points.at(feature.point).position;
          const Vector3 local = scale * frames[i].pose.Transform(original);
          const auto& candidate = seed_points.at(feature.point).position;
          const Vector3 projected = rotation.transpose() * (scale * candidate - center);
          positions[slot] = (candidate != original && projected.z() > .01 &&
                             (projected - local).norm() < .5 * local.norm())
                                ? Vector3(scale * candidate)
                                : Vector3(rotation * local + center);
        }
      }
    }
  }
  // Reintegrate at the updated biases between outer rounds; first-order bias
  // corrections then remain local even when raw sensor biases are substantial.
  for (int round = 0; round < config.inertial_rounds; ++round) {
    if (checkpoint) checkpoint();
    ceres::Problem problem;
    size_t visual_observations = 0;
    auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
    for (size_t i = 0; i < frames.size(); ++i) {
      auto& state = states[i];
      problem.AddParameterBlock(state.pose.data(), constant_bias ? 9 : 15);
      ordering->AddElementToGroup(state.pose.data(), 1);
      for (const auto& feature : frames[i].observations) {
        const auto slot = point_slots.find(feature.point);
        if (slot == point_slots.end()) continue;
        double* point = positions.at(slot->second).data();
        ceres::CostFunction* visual = nullptr;
        if (config.image_mode == StereoImageMode::kRawModel) {
          visual = new ModelReprojectionCost(
              reader.model(), feature, visual_sigma, body_from_physical,
              camera_in_body, constant_bias ? 9 : 15);
        } else {
          visual =
              constant_bias
                  ? static_cast<ceres::CostFunction*>(
                        new ceres::AutoDiffCostFunction<NavigationReprojection,
                                                        3, 9, 3>(
                            new NavigationReprojection{
                                {camera, rectified_from_body, camera_in_body,
                                 feature, visual_sigma}}))
                  : static_cast<ceres::CostFunction*>(
                        new ceres::AutoDiffCostFunction<NavigationReprojection,
                                                        3, 15, 3>(
                            new NavigationReprojection{
                                {camera, rectified_from_body, camera_in_body,
                                 feature, visual_sigma}}));
        }
        problem.AddResidualBlock(visual,
                                 DepthWeightedHuber(
                                     2., points.at(feature.point).depth_information),
                                 state.pose.data(), point);
        ++visual_observations;
        ordering->AddElementToGroup(point, 0);
      }
      if (!i) continue;
      auto& previous = states[i - 1];
      const auto integration =
          integrate(intervals[i - 1], imu.noise(), previous.BiasValues());
      if (constant_bias) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<SharedBiasResidual, 15, 9, 9, 6, 3>(
                new SharedBiasResidual{{integration, imu.noise()}}),
            nullptr, previous.pose.data(), state.pose.data(),
            shared_bias.data(), gravity.data());
      } else
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<NavigationResidual, 15, 15, 15, 3>(
                new NavigationResidual{
                    {integration, imu.noise(), calibrated != nullptr}}),
            nullptr, previous.pose.data(), state.pose.data(), gravity.data());
    }
    for (const auto& window : stationary) {
      auto first = std::lower_bound(frames.begin(), frames.end(), window.begin,
                                    [](const StereoFrame& frame, int64_t time) {
                                      return frame.timestamp < time;
                                    });
      auto last = std::upper_bound(frames.begin(), frames.end(), window.end,
                                   [](int64_t time, const StereoFrame& frame) {
                                     return time < frame.timestamp;
                                   });
      if (first == last) continue;
      const size_t a = first - frames.begin(), b = last - frames.begin() - 1;
      const size_t middle = (a + b) / 2;
      ceres::CostFunction* velocity =
          constant_bias
              ? static_cast<ceres::CostFunction*>(
                    new ceres::AutoDiffCostFunction<StationaryVelocity, 3, 9>(
                        new StationaryVelocity))
              : static_cast<ceres::CostFunction*>(
                    new ceres::AutoDiffCostFunction<StationaryVelocity, 3, 15>(
                        new StationaryVelocity));
      problem.AddResidualBlock(velocity, new ceres::HuberLoss(3),
                               states[middle].pose.data());
      if (a == b) continue;
      ceres::CostFunction* rotation =
          constant_bias
              ? static_cast<ceres::CostFunction*>(
                    new ceres::AutoDiffCostFunction<StationaryRotation, 3, 9,
                                                    9>(new StationaryRotation))
              : static_cast<ceres::CostFunction*>(
                    new ceres::AutoDiffCostFunction<StationaryRotation, 3, 15,
                                                    15>(
                        new StationaryRotation));
      problem.AddResidualBlock(rotation, new ceres::HuberLoss(3),
                               states[a].pose.data(), states[b].pose.data());
    }
    ordering->AddElementToGroup(gravity.data(), 1);
    if (calibrated) {
      problem.SetParameterBlockConstant(gravity.data());
      ceres_compat::SetManifold(problem, states.front().pose.data(),
                                ceres_compat::Subset(15, {3, 4, 5}));
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<NavigationAnchor, 9, 15>(
              new NavigationAnchor(anchor)),
          nullptr, states.front().pose.data());
    } else {
      ceres_compat::SetManifold(
          problem, states.front().pose.data(),
          ceres_compat::Subset(constant_bias ? 9 : 15, {0, 1, 2, 3, 4, 5}));
      if (gravity_sigma == 0)
        ceres_compat::SetManifold(problem, gravity.data(),
                                  ceres_compat::Sphere(3));
      else
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<GravityNorm, 1, 3>(
                new GravityNorm{gravity_sigma}),
            nullptr, gravity.data());
      if (constant_bias) {
        ordering->AddElementToGroup(shared_bias.data(), 1);
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<BiasPrior, 6, 6>(new BiasPrior),
            nullptr, shared_bias.data());
      } else
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<NavigationBiasPrior, 6, 15>(
                new NavigationBiasPrior),
            nullptr, states.front().pose.data());
    }
    ceres::Solver::Options options;
    options.max_num_iterations = iterations;
    options.linear_solver_type =
        states.size() < 400 ? ceres::SPARSE_SCHUR : ceres::ITERATIVE_SCHUR;
    options.preconditioner_type = ceres::SCHUR_JACOBI;
    if (config.inertial_solver == "sparse")
      options.linear_solver_type = ceres::SPARSE_SCHUR;
    else if (config.inertial_solver == "jacobi" ||
             config.inertial_solver == "cluster")
      options.linear_solver_type = ceres::ITERATIVE_SCHUR;
    if (config.inertial_solver == "cluster") {
      options.preconditioner_type = ceres::CLUSTER_TRIDIAGONAL;
      options.visibility_clustering_type = ceres::SINGLE_LINKAGE;
    }
    options.linear_solver_ordering = ordering;
    options.max_linear_solver_iterations = 200;
    options.num_threads = 2;
    options.function_tolerance = 1e-7;
    options.gradient_tolerance = 1e-9;
    options.update_state_every_iteration = true;
    std::ofstream diagnostics(output / ("inertial_iterations_round_" +
                                        std::to_string(round) + ".csv"));
    diagnostics
        << "iteration,cost,cost_change,gradient_max_norm,step_norm,relative_"
           "decrease,trust_region_radius,linear_iterations,accepted\n"
        << std::setprecision(17);
    Checkpoint callback(
        checkpoint,
        [&](int iteration) {
          const auto path =
              output / ("inertial_round_" + std::to_string(round) + "_iter_" +
                        std::to_string(iteration) + ".csv");
          std::ofstream progress(path);
          if (!progress)
            throw std::runtime_error("Cannot write inertial progress");
          progress << "timestamp_ns,tx,ty,tz,qx,qy,qz,qw,valid\n"
                   << std::setprecision(16);
          for (size_t i = 0; i < states.size(); ++i) {
            const Vector3 position =
                states[i].Position() + states[i].Rotation() * camera_in_body;
            const Eigen::Quaterniond q(states[i].Rotation() * body_from_physical);
            progress << frames[i].timestamp << "," << position.x() << ","
                     << position.y() << "," << position.z() << "," << q.x()
                     << "," << q.y() << "," << q.z() << "," << q.w() << ",1\n";
          }
        },
        diagnostics);
    options.callbacks.push_back(&callback);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    std::cout << (config.monocular ? "Mono" : "Stereo") << " inertial round "
              << round + 1 << ": "
              << summary.BriefReport() << std::endl;
    std::ofstream report(
        output / ("inertial_solver_round_" + std::to_string(round) + ".txt"));
    report << summary.FullReport()
           << "\nVI states: " << states.size()
           << "\nVisual observations: " << visual_observations
           << "\nLandmarks: " << positions.size()
           << "\nIMU intervals: " << intervals.size() << "\n";
    if (!report)
      throw std::runtime_error("Cannot write inertial solver report");
    if (!summary.IsSolutionUsable())
      throw std::runtime_error("Visual inertial optimization failed");
    for (size_t slot = 0; slot < positions.size(); ++slot) {
      auto& position = points[point_ids[slot]].position;
      const Vector3 map_point = positions[slot] / scale;
      points_changed |= position != map_point;
      position = map_point;
    }
    for (size_t i = 0; i < frames.size(); ++i) {
      if (constant_bias) states[i].BiasValues() = shared_bias;
      const Matrix3 rotation = states[i].Rotation() * body_from_rectified;
      const Vector3 center =
          states[i].Position() + states[i].Rotation() * camera_in_body;
      const CameraPose pose{rotation.transpose(),
                            -rotation.transpose() * center / scale};
      geometry_changed |= frames[i].pose.rotation != pose.rotation ||
                          frames[i].pose.translation != pose.translation;
      frames[i].pose = pose;
    }
  }
  inertial::Solution result{std::move(states), gravity,
                            geometry_changed || points_changed, points_changed, {}};
  WriteInertialSolution(output / "inertial_states.csv", frames, result);
  return result;
}
}  // namespace keyframe
