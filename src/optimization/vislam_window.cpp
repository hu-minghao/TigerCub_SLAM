#include "tiger_vslam/vislam_window.h"

#include <ceres/ceres.h>

#include <Eigen/QR>

#include "tiger_vslam/inertial_residuals.h"
#include "vislam_factors.h"

namespace keyframe::inertial {
Eigen::MatrixXd Eliminate(const Eigen::MatrixXd& augmented, int drop) {
  const int keep = augmented.cols() - drop - 1;
  if (drop < 0 || keep <= 0)
    throw std::invalid_argument("Invalid marginalization dimensions");
  Eigen::MatrixXd reduced = augmented.rightCols(keep + 1);
  if (drop) {
    const auto qr = augmented.leftCols(drop).colPivHouseholderQr();
    const int rows = augmented.rows() - qr.rank();
    reduced = (qr.householderQ().adjoint() * reduced).eval().bottomRows(rows);
  }
  // Discard only constant rows. Pad underdetermined factors with zero rows.
  Eigen::MatrixXd result = Eigen::MatrixXd::Zero(keep, keep + 1);
  const int rows = std::min<int>(keep, reduced.rows());
  if (rows)
    result.topRows(rows) = reduced.householderQr()
                               .matrixQR()
                               .topRows(rows)
                               .triangularView<Eigen::Upper>();
  return result;
}

namespace {
template <int N>
struct AnchoredCost {
  LinearFactor<N> factor;
  template <class T>
  bool operator()(const T* x, T* residual) const {
    Eigen::Matrix<T, N, 1> dx;
    T inv[3], q0[4], q[4], error[4];
    for (int i = 0; i < 3; ++i) inv[i] = T(-factor.reference.pose[i]);
    ceres::AngleAxisToQuaternion(inv, q0);
    ceres::AngleAxisToQuaternion(x, q);
    ceres::QuaternionProduct(q0, q, error);
    ceres::QuaternionToAngleAxis(error, dx.data());
    for (int i = 3; i < N; ++i) dx[i] = x[i] - T(factor.reference.pose[i]);
    for (int i = 0; i < N; ++i) {
      residual[i] = T(factor.offset[i]);
      for (int j = 0; j < N; ++j) residual[i] += T(factor.root(i, j)) * dx[j];
    }
    return true;
  }
};

}  // namespace

std::optional<CameraPose> VislamWindow::AlignGravity(
    const ImuNoise& noise, PreintegrationMethod method,
    const std::optional<Vector3>& measured_gravity) {
  if (frames.size() < 4 || prior) return std::nullopt;
  if (measured_gravity) {
    const Vector3 g = *measured_gravity;
    if (!g.allFinite() || std::abs(g.norm() - 9.81) > 1.5) return std::nullopt;
    const Vector3 origin = frames.front().state.Position();
    const Matrix3 rotation =
        Eigen::Quaterniond::FromTwoVectors(g, Gravity()).toRotationMatrix();
    const CameraPose aligned{rotation, -rotation * origin};
    for (auto& f : frames) {
      f.state.SetPose(rotation * f.state.Rotation(),
                      aligned.Transform(f.state.Position()));
      f.state.Velocity().setZero();
      f.visual.reference = f.state;
      f.visual.root.rightCols<3>() *= rotation.transpose();
    }
    return aligned;
  }
  const auto integrate = method == PreintegrationMethod::kTangent
                             ? TangentPreintegrate
                             : Preintegrate;
  // p_i - p_0 - double integral(R a) = t_i v_0 + t_i^2 g/2.
  const Vector3 origin = frames.front().state.Position();
  Eigen::MatrixXd design(frames.size() - 1, 2), rhs(frames.size() - 1, 3);
  double t = 0;
  Vector3 dp = Vector3::Zero(), dv = Vector3::Zero();
  for (size_t i = 1; i < frames.size(); ++i) {
    const auto& prev = frames[i - 1].state;
    const auto d = integrate(frames[i].from_previous, noise, prev.BiasValues());
    dp += dv * d.dt + prev.Rotation() * d.position;
    dv += prev.Rotation() * d.velocity;
    t += d.dt;
    design.row(i - 1) << t, .5 * t * t;
    rhs.row(i - 1) = (frames[i].state.Position() - origin - dp).transpose();
    frames[i].state.Velocity() = dv;
  }
  const Eigen::MatrixXd estimate = design.colPivHouseholderQr().solve(rhs);
  const Vector3 g = estimate.row(1).transpose();
  if (!g.allFinite() || std::abs(g.norm() - 9.81) > 1.5) return std::nullopt;
  const Matrix3 rotation =
      Eigen::Quaterniond::FromTwoVectors(g, Gravity()).toRotationMatrix();
  const CameraPose aligned{rotation, -rotation * origin};
  const Vector3 v0 = estimate.row(0).transpose();
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    f.state.SetPose(rotation * f.state.Rotation(),
                    aligned.Transform(f.state.Position()));
    f.state.Velocity() = rotation * (v0 + f.state.Velocity()) +
                         (i ? design(i - 1, 0) : 0.) * Gravity();
    f.visual.reference = f.state;
    // Right rotation increments are body-local and need no transport.
    f.visual.root.rightCols<3>() *= rotation.transpose();
  }
  return aligned;
}

bool VislamWindow::Solve(const ImuNoise& noise, PreintegrationMethod method,
                         WindowGeometry* geometry, int iterations) {
  if (frames.size() < 2 || keyframe_capacity < 2 ||
      frames.size() > keyframe_capacity + kRecentOrdinary + 1 || iterations < 1)
    return false;
  dropped_id = expired_id = -1;
  ceres::Problem problem;
  auto order = std::make_shared<ceres::ParameterBlockOrdering>();
  for (auto& f : frames) {
    problem.AddParameterBlock(f.state.pose.data(), 15);
    order->AddElementToGroup(f.state.pose.data(), 1);
  }
  ceres::ResidualBlockId previous_prior;
  double* first = frames.front().state.pose.data();
  if (prior) {
    if (prior->ids.size() >= frames.size()) return false;
    std::vector<double*> params;
    for (size_t i = 0; i < prior->ids.size(); ++i) {
      if (prior->ids[i] != frames[i].id) return false;
      params.push_back(frames[i].state.pose.data());
    }
    previous_prior =
        problem.AddResidualBlock(PriorCost(*prior), nullptr, params);
  } else {
    LinearFactor<15> start;
    start.reference = frames.front().state;
    start.reference.BiasValues() = bias_center;
    start.root.diagonal().tail<6>() << 50, 50, 50, 2, 2, 2;
    previous_prior = problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<AnchoredCost<15>, 15, 15>(
            new AnchoredCost<15>{start}),
        nullptr, first);
  }
  Vector3 gravity = Gravity();
  problem.AddParameterBlock(gravity.data(), 3);
  problem.SetParameterBlockConstant(gravity.data());
  order->AddElementToGroup(gravity.data(), 1);
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    if (!f.visual.root.isZero())
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<AnchoredCost<6>, 6, 15>(
              new AnchoredCost<6>{f.visual}),
          nullptr, f.state.pose.data());
    if (f.stationary)
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<StationaryVelocity, 3, 15>(
              new StationaryVelocity),
          new ceres::HuberLoss(2.), f.state.pose.data());
    if (!i || (f.from_previous.empty() && prior && i < prior->ids.size()))
      continue;
    auto& previous = frames[i - 1].state;
    const auto integrate = method == PreintegrationMethod::kTangent
                               ? TangentPreintegrate
                               : Preintegrate;
    // Reintegrate live edges at their own optimized gyro and accel biases.
    const auto delta = integrate(f.from_previous, noise, previous.BiasValues());
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<NavigationResidual, 15, 15, 15, 3>(
            new NavigationResidual{{delta, noise, true}}),
        nullptr, previous.pose.data(), f.state.pose.data(), gravity.data());
  }
  std::vector<TrackRows> tracks;
  bool has_points = false;
  if (geometry) {
    for (auto& t : geometry->tracks) {
      if (t.observations.empty()) continue;
      auto& track = tracks.emplace_back(TrackRows{&t, {}});
      problem.AddParameterBlock(t.position.data(), 3);
      order->AddElementToGroup(t.position.data(), 0);
      if (t.fixed)
        problem.SetParameterBlockConstant(t.position.data());
      else
        has_points = true;
      for (const auto& [i, obs] : t.observations) {
        track.rows.push_back(problem.AddResidualBlock(
            PixelCost(*geometry, obs), new ceres::HuberLoss(2.5),
            frames.at(i).state.pose.data(), t.position.data()));
      }
    }
  }
  ceres::Solver::Options options;
  options.linear_solver_type =
      has_points ? ceres::SPARSE_SCHUR : ceres::SPARSE_NORMAL_CHOLESKY;
  if (has_points) options.linear_solver_ordering = order;
  options.max_num_iterations = iterations;
  options.initial_trust_region_radius = 1e8;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  if (!summary.IsSolutionUsable()) return false;
  for (auto& frame : frames) {
    auto& s = frame.state;
    if (!Eigen::Map<const Eigen::VectorXd>(s.pose.data(), 15).allFinite() ||
        s.BiasValues().head<3>().norm() > .3 ||
        s.BiasValues().tail<3>().norm() > 3)
      return false;
    s.SetPose(s.Rotation(), s.Position());
  }
  if (geometry) {
    geometry->solved.clear();
    for (auto& f : frames) geometry->solved.push_back(f.state);
  }
  const auto drop = geometry ? SelectRemoval(*geometry) : SelectRemoval({});
  std::vector<size_t> drops;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (drop && i == *drop) {
      dropped_id = frames[i].id;
      drops.push_back(i);
    } else if (!frames[i].keyframe &&
               frames.back().id - frames[i].id >= kRecentSpan) {
      expired_id = frames[i].id;
      drops.push_back(i);
    }
  }
  if (!drops.empty() &&
      !Marginalize(problem, *this, drops, previous_prior, tracks))
    return false;
  return true;
}
}  // namespace keyframe::inertial
