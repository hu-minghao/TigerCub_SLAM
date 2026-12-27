#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/vislam_window.h"

#include <ceres/ceres.h>
#include <ceres/normal_prior.h>
#include <Eigen/Cholesky>

#include <Eigen/QR>
#include <chrono>

#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/inertial_residuals.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/vislam_observability.h"
#include "vislam_factors.h"
#include "vislam_gnss.h"
#include "vislam_inverse_depth.h"
#include "vislam_vehicle.h"

namespace keyframe::inertial {
const Preintegration& ImuEdgeCache::Get(const std::vector<ImuSample>& samples,
                                        const ImuNoise& noise,
                                        PreintegrationMethod method,
                                        const Bias& bias, bool* reused,
                                        const Matrix3& gyro_response) {
  const auto matches = [&](const Entry& e) {
    if (method != e.method || gyro_response != e.gyro_response ||
        e.noise.gyro != noise.gyro ||
        e.noise.acceleration != noise.acceleration ||
        e.noise.gyro_walk != noise.gyro_walk ||
        e.noise.acceleration_walk != noise.acceleration_walk ||
        samples.size() != e.samples.size())
      return false;
    // InertialResidual applies the stored bias Jacobian exactly once. Limit
    // both the bias change and its cumulative effect on long intervals.
    const Bias db = bias - e.delta.bias;
    if (!db.allFinite() || db.head<3>().norm() > .001 ||
        db.tail<3>().norm() > .02 || db.head<3>().norm() * e.delta.dt > .0002 ||
        db.tail<3>().norm() * e.delta.dt > .005)
      return false;
    return std::equal(samples.begin(), samples.end(), e.samples.begin(),
                      [](const ImuSample& a, const ImuSample& b) {
                        return a.timestamp == b.timestamp &&
                               a.interpolated == b.interpolated &&
                               a.gyro == b.gyro &&
                               a.acceleration == b.acceleration;
                      });
  };
  const bool hit = entry_ && matches(*entry_);
  if (reused) *reused = hit;
  if (!hit) {
    const auto integrate = method == PreintegrationMethod::kTangent
                               ? TangentPreintegrate
                               : Preintegrate;
    const auto delta = gyro_response.isIdentity(0.)
                           ? integrate(samples, noise, bias)
                           : PreintegrateWithGyroResponse(
                                 samples, noise, bias, method, gyro_response);
    entry_ = std::make_shared<Entry>(
        Entry{samples, noise, method, gyro_response, delta});
  }
  return entry_->delta;
}

Eigen::Matrix<double, 9, 1> ClockDerivative(
    const Preintegration& d, const ImuSample& start, const ImuSample& end,
    const Matrix3& gyro_response) {
  const Vector3 w = gyro_response * (start.gyro - d.bias.head<3>());
  const Vector3 a = start.acceleration - d.bias.tail<3>();
  Eigen::Matrix<double, 9, 1> j;
  j.head<3>() = gyro_response * (end.gyro - d.bias.head<3>()) -
                d.rotation.conjugate() * w;
  j.segment<3>(3) = d.rotation * (end.acceleration - d.bias.tail<3>()) - a -
                    w.cross(d.velocity);
  j.tail<3>() = d.velocity - a * d.dt - w.cross(d.position);
  return j;
}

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
struct MotionEdge {
  InertialResidual factor;
  template <class T>
  bool operator()(const T* a, const T* va, const T* b, const T* vb, const T* g,
                  T* residual) const {
    return factor(a, va, va + 3, b, vb, vb + 3, g, residual);
  }
};

// Shift both integration endpoints by the same clock increment. dt stays
// fixed. Rotation uses the same right tangent as the gyro bias correction.
struct ClockEdge {
  InertialResidual factor;
  double origin;
  Eigen::Matrix<double, 9, 1> derivative;
  template <class T>
  bool operator()(const T* a, const T* va, const T* b, const T* vb, const T* g,
                  const T* clock, T* residual) const {
    const T shift = *clock - T(origin);
    const Eigen::Matrix<T, 9, 1> correction = derivative.cast<T>() * shift;
    return factor(a, va, va + 3, b, vb, vb + 3, g, residual, correction.data());
  }
};

struct RigPrior {
  double sigma;
  template <class T>
  bool operator()(const T* rotation, const T* translation, const T* shift,
                  T* residual) const {
    for (int i = 0; i < 3; ++i) {
      residual[i] = rotation[i] / T(.01);
      residual[i + 3] = translation[i] / T(.01);
    }
    residual[6] = *shift / T(sigma);
    return true;
  }
};

struct StoppedMotion {
  template <class T>
  bool operator()(const T* motion, T* residual) const {
    for (int k = 0; k < 3; ++k) residual[k] = motion[k] / T(.02);
    return true;
  }
};

struct AnchoredCost {
  static constexpr int N = 6;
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

ceres::CostFunction* MotionCost(const Preintegration& delta, const ImuNoise& noise) {
  return new ceres::AutoDiffCostFunction<MotionEdge, 15, 6, 9, 6, 9, 3>(
      new MotionEdge{{delta, noise, true}});
}

ceres::CostFunction* StoppedCost() {
  return new ceres::AutoDiffCostFunction<StoppedMotion, 3, 9>(
      new StoppedMotion);
}

std::optional<CameraPose> VislamWindow::AlignGravity(
    const ImuNoise& noise, PreintegrationMethod method,
    const std::optional<Vector3>& measured_gravity,
    const std::optional<Vector3>& initial_velocity) {
  if (frames.size() < 4 || prior) return std::nullopt;
  if (initial_velocity && (!measured_gravity || !initial_velocity->allFinite()))
    return std::nullopt;
  if (measured_gravity && !initial_velocity) {
    const Vector3 g = *measured_gravity;
    if (!g.allFinite() || std::abs(g.norm() - gravity_magnitude) > 1.5) return std::nullopt;
    const Vector3 origin = frames.front().state.Position();
    const Matrix3 rotation =
        Eigen::Quaterniond::FromTwoVectors(g, LocalGravity()).toRotationMatrix();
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
  const Vector3 g = measured_gravity.value_or(estimate.row(1).transpose());
  if (!g.allFinite() || std::abs(g.norm() - gravity_magnitude) > 1.5) return std::nullopt;
  const Matrix3 rotation =
      Eigen::Quaterniond::FromTwoVectors(g, LocalGravity()).toRotationMatrix();
  const CameraPose aligned{rotation, -rotation * origin};
  const Vector3 v0 = initial_velocity.value_or(estimate.row(0).transpose());
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    f.state.SetPose(rotation * f.state.Rotation(),
                    aligned.Transform(f.state.Position()));
    f.state.Velocity() = rotation * (v0 + f.state.Velocity()) +
                         (i ? design(i - 1, 0) : 0.) * LocalGravity();
    f.visual.reference = f.state;
    // Right rotation increments are body-local and need no transport.
    f.visual.root.rightCols<3>() *= rotation.transpose();
  }
  return aligned;
}

namespace {
struct WeakBiasCost final : ceres::SizedCostFunction<3, 9> {
  Matrix3 root;
  Vector3 center;
  bool Evaluate(double const* const* x, double* residual,
                double** jac) const override {
    Eigen::Map<Vector3> error(residual);
    error = root * (Eigen::Map<const Vector3>(x[0] + 6) - center);
    if (jac && jac[0]) {
      Eigen::Map<Eigen::Matrix<double, 3, 9, Eigen::RowMajor>> j(jac[0]);
      j.setZero();
      j.rightCols<3>() = root;
    }
    return true;
  }
};

struct TrackCheck {
  Vector3 original;
  std::vector<ceres::ResidualBlockId> fixed_rows;
};

// Test each measurement in the same camera model and units as visual BA.
// Remove the Ceres row as well as its bookkeeping before collecting QR rows.
void RejectPixels(ceres::Problem& problem, VislamWindow& window,
                  WindowGeometry& geometry, std::vector<TrackRows>& tracks,
                  std::vector<TrackCheck>& checks) {
  const auto camera = [&](const State& state, const CameraPose& extrinsic) {
    auto pose = Inverse(Compose({state.Rotation(), state.Position()},
                                extrinsic));
    pose.translation /= geometry.scale;
    return pose;
  };
  std::vector<CameraPose> live, fixed;
  const auto bc = window.rig ? window.rig->Pose() : geometry.body_from_camera;
  for (const auto& f : window.frames) live.push_back(camera(f.state, bc));
  for (const auto& s : geometry.fixed_states)
    fixed.push_back(camera(s, geometry.body_from_camera));
  for (size_t k = 0; k < tracks.size(); ++k) {
    auto& rows = tracks[k];
    auto& t = *rows.track;
    const auto filter = [&](auto& views, auto& blocks, bool historical) {
      size_t keep = 0;
      for (size_t j = 0; j < views.size(); ++j) {
        const auto& [i, obs] = views[j];
        if (!geometry.factory->Inlier((historical ? fixed : live).at(i), obs,
                                      {t.position / geometry.scale}, 2.5)) {
          if (historical)
            window.boundary.at(i).measurements.erase(MeasurementKey(obs));
          else
            window.frames.at(i).rejected.insert(MeasurementKey(obs));
          if (blocks[j]) problem.RemoveResidualBlock(blocks[j]);
          ++geometry.rejected;
          continue;
        }
        if (j != keep) {
          views[keep] = views[j];
          blocks[keep] = blocks[j];
        }
        ++keep;
      }
      views.resize(keep);
      blocks.resize(keep);
    };
    const auto before = geometry.rejected;
    filter(t.observations, rows.rows, false);
    if (t.fixed) continue;
    filter(t.boundary, checks[k].fixed_rows, true);
    // A point shared with the historical map must retain support after
    // robust filtering. Validation pixels never enter Ceres or the prior.
    const bool lost_anchor = t.requires_boundary && t.boundary.empty();
    const bool inconsistent = std::any_of(
        t.validation.begin(), t.validation.end(), [&](const auto& view) {
          return !geometry.factory->Inlier(fixed.at(view.first), view.second,
                                           {t.position / geometry.scale}, 2.5);
        });
    if (lost_anchor || inconsistent) ++geometry.blocked_points;
    if (!lost_anchor && !inconsistent && before == geometry.rejected &&
        t.HasStereo()) continue;
    if (lost_anchor || inconsistent || t.observations.empty() ||
        t.observations.size() + t.boundary.size() < 2 ||
        !geometry.HasDepth(t, window.frames)) {
      // Never publish a point supported only by a rejected stereo pair.
      for (auto block : checks[k].fixed_rows)
        if (block) problem.RemoveResidualBlock(block);
      checks[k].fixed_rows.clear();
      t.boundary.clear();
      t.position = checks[k].original;
      t.fixed = true;
      problem.SetParameterBlockConstant(t.position.data());
      // Freezing a singleton at its original XYZ would turn its own
      // initialization error into a spurious constraint on the camera.
      for (auto block : rows.rows)
        if (block) problem.RemoveResidualBlock(block);
      rows.rows.clear();
      t.observations.clear();
    }
  }
}

class IterationControl final : public ceres::IterationCallback {
 public:
  IterationControl(double budget_ms, std::function<void()> checkpoint,
                   VislamWindow::SolveStats& stats)
      : deadline_(
            budget_ms > 0
                ? std::optional<std::chrono::steady_clock::time_point>(
                      std::chrono::steady_clock::now() +
                      std::chrono::duration_cast<
                          std::chrono::steady_clock::duration>(
                          std::chrono::duration<double, std::milli>(budget_ms)))
                : std::nullopt),
        checkpoint_(std::move(checkpoint)),
        stats_(stats) {}
  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary& step) override {
    if (checkpoint_) checkpoint_();
    if (!step.iteration) accepted_ = 0;
    if (step.iteration && step.step_is_successful) ++accepted_;
    if (deadline_ && std::chrono::steady_clock::now() >= *deadline_) {
      stats_.timed_out = true;
      // SOLVER_ABORT leaves the input untouched. Never report an untouched
      // prediction as a successful optimization.
      return accepted_ ? ceres::SOLVER_TERMINATE_SUCCESSFULLY
                       : ceres::SOLVER_ABORT;
    }
    if (stats_.warm && !stats_.polished && accepted_ >= 2 &&
        accepted_ == step.iteration && step.relative_decrease > .75 &&
        step.step_norm < .025 && step.cost_change >= 0 &&
        step.cost_change <= 1e-4 * step.cost) {
      stats_.early_stop = true;
      return ceres::SOLVER_TERMINATE_SUCCESSFULLY;
    }
    return ceres::SOLVER_CONTINUE;
  }

 private:
  std::optional<std::chrono::steady_clock::time_point> deadline_;
  std::function<void()> checkpoint_;
  VislamWindow::SolveStats& stats_;
  int accepted_ = 0;
};
}  // namespace

ceres::CostFunction* PoseAnchorCost(const LinearFactor<6>& factor) {
  return new ceres::AutoDiffCostFunction<AnchoredCost, 6, 6>(
      new AnchoredCost{factor});
}

bool VislamWindow::Solve(const ImuNoise& noise, PreintegrationMethod method,
                         WindowGeometry* geometry, int iterations,
                         double time_budget_ms,
                         const std::function<void()>& checkpoint,
                         WindowUpdate update, int backend_threads,
                         const Matrix3& gyro_response) {
  // Ceres orders blocks within a group by address. Window frames are in
  // a deque, so a rebuilt prior can otherwise change the ordering of the
  // reduced system. Keep the landmark elimination group and order navigation
  // blocks by timestamp for monocular VI.
  const bool mono = geometry && geometry->factory && geometry->factory->geometry() &&
                    geometry->factory->geometry()->workingModel()->monocular();
  // The isolated snapshot API owns its own receiver parameters. A live
  // window already carries the same rows and their marginal prior.
  if (gnss && geometry && geometry->gnss) return false;
  if (frames.size() < 2 || keyframe_capacity < 2 || recent_full_states == 1 ||
      frames.size() > keyframe_capacity + kRecentOrdinary + (mono ? 2 : 1) || iterations < 1)
    return false;
  const bool clean_start = !stats.polished && !stats.timed_out;
  stats = {};
  if (geometry && geometry->relative) *geometry->relative = {};
  dropped_id = expired_id = -1;
  ceres::Problem problem;
  auto order = std::make_shared<ceres::ParameterBlockOrdering>();
  const size_t compact = PoseOnlyCount();
  if (prior) {
    const auto n = prior->ids.size();
    if (prior->rig.has_value() != rig.has_value()) return false;
    if (prior->gnss && !gnss) return false;
    for (const auto& clock : prior->clocks)
      if (!gnss || !gnss->clocks.count(clock.first)) return false;
    const int cols = prior->Column(n) + prior->SharedColumns();
    if (!n || compact >= n || n >= frames.size() ||
        n != prior->reference.size() || prior->root.cols() != cols ||
        prior->root.rows() != cols || prior->offset.size() != cols)
      return false;
  }
  const auto dimension = [&](size_t i) { return i < compact ? 6 : 15; };
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    if (i < compact && !f.keyframe) return false;
    // Keep the state contiguous for propagation and QR. In Ceres only
    // motion factors and the prior need the nine velocity and bias columns.
    double* pose = f.state.pose.data();
    problem.AddParameterBlock(pose, 6);
    order->AddElementToGroup(pose, mono ? 1 + 2 * i : 1);
    if (i >= compact) {
      problem.AddParameterBlock(pose + 6, 9);
      if (geometry && geometry->rest_bias)
        BoundRestBias(problem, pose + 6, *geometry->rest_bias);
      order->AddElementToGroup(pose + 6, mono ? 2 + 2 * i : 1);
    }
  }
  double* x = rig ? rig->x.data() : nullptr;
  if (rig) {
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<RigPrior, 7, 3, 3, 1>(
            new RigPrior{rig->clock_sigma}),
        nullptr, x, x + 3, x + 6);
    const auto configure = [&](double* block, bool active, int n, double step,
                               double limit) {
      order->AddElementToGroup(block, mono ? 1 + 2 * frames.size() : 1);
      if (!active || update == WindowUpdate::kLatest) {
        problem.SetParameterBlockConstant(block);
        return;
      }
      for (int k = 0; k < n; ++k) {
        problem.SetParameterLowerBound(block, k,
                                       std::max(-limit, block[k] - step));
        problem.SetParameterUpperBound(block, k,
                                       std::min(limit, block[k] + step));
      }
    };
    configure(x, rig->rotation, 3, .0005, .015);
    configure(x + 3, rig->translation, 3, .0005, .015);
    configure(x + 6, rig->clock, 1, .0002, .01);
  }
  std::vector<ceres::ResidualBlockId> previous_prior;
  double* first = frames.front().state.pose.data();
  if (prior) {
    std::vector<double*> params;
    for (size_t i = 0; i < prior->ids.size(); ++i) {
      if (prior->ids[i] != frames[i].id) return false;
      params.push_back(frames[i].state.pose.data());
    }
    previous_prior =
        AddPriorCosts(problem, *prior, params, x, gnss ? &*gnss : nullptr);
  } else {
    // A restart anchor enters QR exactly once, like the original bias prior.
    Eigen::VectorXd center = Eigen::VectorXd::Zero(9);
    center.tail<6>() = bias_center;
    Eigen::MatrixXd root = Eigen::MatrixXd::Zero(restart_velocity ? 9 : 6, 9);
    if (restart_covariance) {
      Eigen::LLT<BiasMatrix> llt(*restart_covariance);
      if (llt.info() != Eigen::Success) return false;
      root.topRightCorner<6, 6>() = llt.matrixL().solve(BiasMatrix::Identity());
    } else {
      root.topRightCorner<6, 6>().diagonal() << 50., 50., 50., 2., 2., 2.;
    }
    if (restart_velocity) {
      if (!(restart_speed_sigma > 0)) return false;
      center.head<3>() = *restart_velocity;
      root.bottomLeftCorner<3, 3>().diagonal().setConstant(1 /
                                                           restart_speed_sigma);
    }
    previous_prior.push_back(problem.AddResidualBlock(
        new ceres::NormalPrior(root, center), nullptr, first + 6));
  }
  Vector3 gravity = LocalGravity();
  problem.AddParameterBlock(gravity.data(), 3);
  problem.SetParameterBlockConstant(gravity.data());
  order->AddElementToGroup(gravity.data(), 1);
  std::vector<MotionRows> motion(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& f = frames[i];
    if (!f.visual.root.isZero()) {
      problem.AddResidualBlock(PoseAnchorCost(f.visual), nullptr,
                               f.state.pose.data());
    }
    // ZUPT and both incident IMU edges were absorbed when this keyframe
    // lost its motion variables. The pose anchor and pixels remain live.
    if (i < compact) {
      if (!f.from_previous.empty()) return false;
      continue;
    }
    if (f.stationary) {
      motion[i].velocity = problem.AddResidualBlock(
          StoppedCost(),
          new ceres::HuberLoss(2.), f.state.pose.data() + 6);
    } else if (f.ground_velocity) {
      motion[i].velocity = AddGroundVelocity(problem, f.state, *f.ground_velocity);
      ++stats.vehicle_factors;
    } else if (vehicle_velocity) {
      if (f.from_previous.size() >= 2) {
        const auto& end = f.from_previous.back();
        const double dt = (end.timestamp - f.from_previous.front().timestamp) * 1.e-9;
        if (dt > 0.) f.vehicle = WindowFrame::VehicleSample{end.gyro, dt};
      }
      if (f.vehicle) {
        motion[i].velocity = AddVehicleVelocity(problem, f.state, *vehicle_velocity,
                                                f.vehicle->gyro, f.vehicle->dt, gyro_response);
        ++stats.vehicle_factors;
      }
    }
    if (!i || (f.from_previous.empty() && prior && i < prior->ids.size()))
      continue;
    if (i == compact || f.from_previous.empty()) return false;
    auto& previous = frames[i - 1].state;
    bool reused;
    // A newly locked sensor response invalidates all live integrations.
    // Retired intervals stay at their original QR linearization.
    const auto& delta = f.integration.Get(f.from_previous, noise, method,
                                          previous.BiasValues(), &reused,
                                          gyro_response);
    if (reused)
      ++stats.reused;
    else
      ++stats.integrated;
    if (clean_start && prior && geometry && i + 1 == frames.size() &&
        delta.dt <= .1 && (delta.bias - previous.BiasValues()).isZero()) {
      const auto predicted = Propagate(previous, delta, LocalGravity());
      stats.warm = (predicted.Position() - f.state.Position()).norm() < .025 &&
                   Eigen::AngleAxisd(predicted.Rotation().transpose() *
                                     f.state.Rotation())
                           .angle() < .01;
    }
    if (rig) {
      const auto& packets = f.from_previous;
      motion[i].from_previous = problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<ClockEdge, 15, 6, 9, 6, 9, 3, 1>(
              new ClockEdge{
                  {delta, noise, true},
                  x[6],
                  ClockDerivative(delta, packets.front(), packets.back(),
                                  gyro_response)}),
          nullptr, previous.pose.data(), previous.pose.data() + 6,
          f.state.pose.data(), f.state.pose.data() + 6, gravity.data(), x + 6);
      continue;
    }
    motion[i].from_previous = problem.AddResidualBlock(
        MotionCost(delta, noise),
        nullptr, previous.pose.data(), previous.pose.data() + 6,
        f.state.pose.data(), f.state.pose.data() + 6, gravity.data());
  }
  weak_axes = 0;
  if (accel_reference) {
    std::vector<State> recent;
    for (size_t i = compact; i < frames.size(); ++i)
      recent.push_back(frames[i].state);
    const auto weak = WeakTiltProjector(recent);
    weak_axes = std::lround(weak.trace());
    if (weak_axes) {
      // Only the newest state sees this temporary regularizer. It is never
      // retired or folded into the motion prior, so information cannot stack.
      auto* cost = new WeakBiasCost;
      Eigen::Matrix<double, 3, 2> tangent;
      const Matrix3 r = recent.back().Rotation();
      tangent.col(0) = -r.row(1).transpose();
      tangent.col(1) = r.row(0).transpose();
      cost->root = tangent * weak * tangent.transpose() / .025;
      cost->center = *accel_reference;
      problem.AddResidualBlock(cost, nullptr,
                               frames.back().state.pose.data() + 6);
    }
  }
  std::vector<TrackRows> tracks;
  std::vector<TrackCheck> checks;
  // In a conditional update historical pixels have no free parameters.
  // Keep their associations for gating and construct only the rows that
  // will actually enter the Schur/QR prior once the drops are known.
  const bool defer = mono && !rig && update == WindowUpdate::kLatest;
  bool has_points = false;
  if (geometry) {
    if (geometry->fixed_states.size() != boundary.size()) return false;
    geometry->rejected = geometry->held_out = geometry->blocked_points = 0;
    tracks.reserve(geometry->tracks.size());
    checks.reserve(geometry->tracks.size());
    // Ceres accepts a shared loss pointer and deletes it once per problem.
    ceres::LossFunction* unit_loss = nullptr;
    const auto pixel_loss = [&](float information) {
      if (information != 1.f) return DepthWeightedHuber(2.5, information);
      if (!unit_loss) unit_loss = DepthWeightedHuber(2.5, 1.f);
      return unit_loss;
    };
    if (!defer) {
      for (auto& s : geometry->fixed_states) {
        problem.AddParameterBlock(s.pose.data(), 6);
        problem.SetParameterBlockConstant(s.pose.data());
        order->AddElementToGroup(s.pose.data(), 1);
      }
    }
    for (auto& t : geometry->tracks) {
      if (t.observations.empty()) continue;
      auto& track = tracks.emplace_back(TrackRows{&t, {}});
      auto& check = checks.emplace_back(TrackCheck{t.position, {}});
      track.rows.reserve(t.observations.size());
      problem.AddParameterBlock(t.position.data(), 3);
#ifdef VSLAM_EXPERIMENTAL_MONO_INVERSE_DEPTH
      if (mono && !t.fixed) {
        // Re-anchor on every window rebuild. No eliminated host is needed.
        const auto& host = frames.at(t.observations.front().first).state;
        const auto anchor = Compose({host.Rotation(), host.Position()},
                                    geometry->body_from_camera);
        const double depth = anchor.rotation.col(2).dot(t.position - anchor.translation);
        if (depth > 1e-4)
          ceres_compat::SetManifold(problem, t.position.data(),
                                    new InverseDepth(anchor));
      }
#endif
      if (!defer) order->AddElementToGroup(t.position.data(), 0);
      if (t.fixed)
        problem.SetParameterBlockConstant(t.position.data());
      else
        has_points = true;
      if (!t.fixed) {
        geometry->held_out += t.validation.size();
        check.fixed_rows.reserve(t.boundary.size());
        for (const auto& [i, obs] : t.boundary) {
          if (!boundary.at(i).measurements.count(MeasurementKey(obs)))
            return false;
          if (defer) {
            check.fixed_rows.push_back(nullptr);
            continue;
          }
          check.fixed_rows.push_back(problem.AddResidualBlock(
              PixelCost(*geometry, obs), pixel_loss(t.depth_information),
              geometry->fixed_states.at(i).pose.data(), t.position.data()));
        }
      }
      for (const auto& [i, obs] : t.observations) {
        if (defer && i + 1 != frames.size()) {
          track.rows.push_back(nullptr);
          continue;
        }
        auto* pose = frames.at(i).state.pose.data();
        auto* cost = PixelCost(*geometry, obs, rig ? &*rig : nullptr);
        auto* loss = pixel_loss(t.depth_information);
        track.rows.push_back(rig ? problem.AddResidualBlock(cost, loss, pose,
                                                            t.position.data(),
                                                            x, x + 3)
                                 : problem.AddResidualBlock(cost, loss, pose,
                                                            t.position.data()));
      }
    }
  }
  if (gnss && !GnssWindow::AddLive(problem, *order, *this,
                                   update == WindowUpdate::kLatest))
    return false;
  if (geometry && geometry->gnss &&
      (update != WindowUpdate::kJoint ||
       !geometry->gnss->AddFactors(problem, *order, *this)))
    return false;
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  stats.latest_only = update == WindowUpdate::kLatest;
  // A conditional solve changes just the newest navigation state. Keep the
  // navigation graph so QR still sees all cross-correlations afterwards.
  const auto set_history_constant = [&](bool freeze) {
    const auto set = [&](double* data) {
      if (freeze)
        problem.SetParameterBlockConstant(data);
      else
        problem.SetParameterBlockVariable(data);
    };
    for (size_t i = 0; i + 1 < frames.size(); ++i) {
      auto* pose = frames[i].state.pose.data();
      set(pose);
      if (i >= compact) set(pose + 6);
    }
    for (auto& rows : tracks)
      if (!rows.track->fixed) set(rows.track->position.data());
  };
  if (stats.latest_only) {
    set_history_constant(true);
    options.linear_solver_type = ceres::DENSE_QR;
  } else if (has_points) {
    // The mixed window has a small, densely coupled reduced system. Bound
    // dense storage by the navigation dimension, excluding fixed cameras.
    // Bound parallelism to one helper for large joint solves. Small and
    // conditional problems finish faster without creating a worker.
    if (backend_threads > 1 && problem.NumResidualBlocks() >= 1500)
      options.num_threads = 2;
    const size_t nav = compact * 6 + (frames.size() - compact) * 15;
    options.linear_solver_type =
        nav <= 162 ? ceres::DENSE_SCHUR : ceres::SPARSE_SCHUR;
    options.linear_solver_ordering = order;
  }
  const bool split = !tracks.empty() && iterations >= 3;
  options.max_num_iterations = iterations - int(split);
  options.initial_trust_region_radius = 1e8;
  stats.warm = stats.warm && split && tracks.size() >= 30;
  IterationControl control(time_budget_ms, checkpoint, stats);
  options.callbacks.push_back(&control);
  const auto solve = [&] {
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    stats.ceres_ms += 1e3 * summary.total_time_in_seconds;
    stats.linear_ms += 1e3 * summary.linear_solver_time_in_seconds;
    stats.steps += std::max(0, summary.num_successful_steps - 1);
    return summary;
  };
  const auto summary = solve();
  if (!summary.IsSolutionUsable()) return false;
  if (!tracks.empty()) {
    RejectPixels(problem, *this, *geometry, tracks, checks);
    const bool changed = geometry->rejected || geometry->blocked_points;
    if (split && !stats.timed_out &&
        (changed || (!stats.early_stop &&
                     summary.termination_type != ceres::CONVERGENCE))) {
      // Give the remaining steps to the clean problem after outlier removal.
      stats.polished = true;
      options.max_num_iterations =
          stats.early_stop ? std::max(1, iterations - stats.steps) : 1;
      if (!solve().IsSolutionUsable()) return false;
      RejectPixels(problem, *this, *geometry, tracks, checks);
    }
  }
  // RejectPixels may have permanently frozen unsupported tracks.
  if (stats.latest_only) set_history_constant(false);
  for (size_t i = 0; i < frames.size(); ++i) {
    auto& s = frames[i].state;
    if (!Eigen::Map<const Eigen::VectorXd>(s.pose.data(), dimension(i))
             .allFinite() ||
        (i >= compact && (s.BiasValues().head<3>().norm() > .3 ||
                          s.BiasValues().tail<3>().norm() > 3)))
      return false;
    if (!stats.latest_only || i + 1 == frames.size())
      s.SetPose(s.Rotation(), s.Position());
  }
  if (rig && !rig->x.allFinite()) return false;
  if (gnss &&
      (!gnss->x.allFinite() ||
       (gnss->x.tail<3>() - gnss->surveyed_arm).norm() > 3. * gnss->arm_sigma))
    return false;
  if (gnss)
    for (const auto& [time, clock] : gnss->clocks)
      if (!clock.x.allFinite()) return false;
  if (geometry) {
    if (rig) geometry->body_from_camera = rig->Pose();
    geometry->solved.clear();
    for (auto& f : frames) geometry->solved.push_back(f.state);
    if (geometry->relative && !stats.latest_only && frames.size() >= 2) {
      auto& i = frames[frames.size() - 2];
      auto& j = frames.back();
      *geometry->relative = {i.id, j.id, RelativeMarginal(problem, i.state, j.state)};
    }
  }
  // Only the isolated snapshot API skips the live window's QR update.
  if (geometry && geometry->gnss) return true;
  const auto start = std::chrono::steady_clock::now();
  // A latest-only step freezes all previous poses and points. If the
  // best baseline falls below the temporal depth gate, give the next
  // joint solve one chance to relinearize before retiring a keyframe.
  // A second overflow forces removal even if tracking is still weak.
  const auto drop = geometry ? SelectRemoval(*geometry) : SelectRemoval({});
  const bool drop_keyframe = drop && frames[*drop].keyframe;
  const size_t keys = std::count_if(frames.begin(), frames.end(),
                                   [](const WindowFrame& f) { return f.keyframe; });
  const bool defer_keyframe = mono && stats.latest_only && drop_keyframe &&
                              keys == keyframe_capacity + 1 && median_parallax < .01;
  // The incoming frame may fill the ordinary queue while a keyframe
  // eviction is pending. Marginalize both in a single QR update.
  bool excess = mono && frames.size() - keys > kRecentOrdinary &&
                (!drop || drop_keyframe);
  std::vector<size_t> drops;
  for (size_t i = 0; i < frames.size(); ++i) {
    if (!defer_keyframe && drop == i) {
      dropped_id = frames[i].id;
      drops.push_back(i);
    } else if (!frames[i].keyframe &&
               (excess || frames.back().VisualIndex() -
                              frames[i].VisualIndex() >= kRecentSpan)) {
      excess = false;
      expired_id = frames[i].id;
      drops.push_back(i);
    }
  }
  if ((!drops.empty() ||
       (recent_full_states && frames.size() > compact + recent_full_states)) &&
      !Marginalize(problem, *this, drops, previous_prior, tracks, motion,
                   mono && !rig ? geometry : nullptr))
    return false;
  stats.marginalization_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
  return true;
}
}  // namespace keyframe::inertial
