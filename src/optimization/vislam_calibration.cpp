#include "tiger_vslam/vislam_calibration.h"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>

#include "vislam_rig.h"

namespace keyframe::inertial {
namespace {
Vector3 LogRotation(const Matrix3& r) {
  const Eigen::AngleAxisd a(r);
  return a.axis() * a.angle();
}
Matrix3 ExpRotation(const Vector3& v) {
  if (v.norm() < 1e-12) return Matrix3::Identity();
  return Eigen::AngleAxisd(v.norm(), v.normalized()).toRotationMatrix();
}

// Check sensitivity after eliminating nuisance columns, without including
// prior rows. A stationary or single-axis startup must not invent calibration.
double Sensitivity(const Eigen::MatrixXd& nuisance, const Eigen::MatrixXd& target) {
  const Eigen::MatrixXd projected =
      target - nuisance * nuisance.colPivHouseholderQr().solve(target);
  return projected.jacobiSvd().singularValues().minCoeff();
}

bool Observable(const Eigen::MatrixXd& nuisance, const Eigen::MatrixXd& target,
                double threshold) {
  return Sensitivity(nuisance, target) > threshold;
}


bool DetectStationaryStartup(const std::vector<StereoFrame>& poses,
                             const ImuData& imu, int64_t offset_ns,
                             Vector3* gyro_mean, Vector3* accel_mean) {
  if (poses.size() < 3) return false;
  const Vector3 origin = poses.front().pose.Center();
  for (const auto& pose : poses) {
    if ((pose.pose.Center() - origin).norm() > .05) return false;
    const Eigen::AngleAxisd angle(pose.pose.rotation *
                                  poses.front().pose.rotation.transpose());
    if (std::abs(angle.angle()) > .05) return false;
  }
  const auto samples = imu.Between(poses.front().timestamp + offset_ns,
                                   poses.back().timestamp + offset_ns);
  if (samples.size() < 3) return false;
  Vector3 gyro = Vector3::Zero(), accel = Vector3::Zero();
  for (const auto& s : samples) {
    gyro += s.gyro;
    accel += s.acceleration;
  }
  gyro /= double(samples.size());
  accel /= double(samples.size());
  double gyro_var = 0, accel_var = 0;
  for (const auto& s : samples) {
    gyro_var += (s.gyro - gyro).squaredNorm();
    accel_var += (s.acceleration - accel).squaredNorm();
  }
  gyro_var = std::sqrt(gyro_var / samples.size());
  accel_var = std::sqrt(accel_var / samples.size());
  if (gyro_var > .05 || accel_var > .5 || gyro.norm() > .3) return false;
  *gyro_mean = gyro;
  *accel_mean = accel;
  return true;
}

void FitStationary(const std::vector<StereoFrame>& poses,
                   const ImuData& imu, int64_t offset_ns, Calibration& cal) {
  Vector3 gyro, accel;
  if (!DetectStationaryStartup(poses, imu, offset_ns, &gyro, &accel)) return;
  cal.bias.head<3>() = gyro;
  cal.bias.tail<3>().setZero();
  cal.scale = 1.;
  cal.scale_observable = false;
  cal.offset_observable = false;
  cal.rotation_observable = false;
  cal.translation_observable = false;
  cal.acceleration_observable = false;
  cal.stationary = true;
  const auto first_body = Inverse(Compose(cal.body_from_camera, poses.front().pose));
  cal.gravity_local = -first_body.rotation * accel;
}

void FitGyroBias(const std::vector<StereoFrame>& poses, const ImuData& imu,
                 StereoConfig& config, Calibration& cal, bool short_window) {
  const auto integrate = *config.online_vislam == PreintegrationMethod::kTangent
                             ? TangentPreintegrate
                             : Preintegrate;
  const int pairs = static_cast<int>(poses.size()) - 1;
  Eigen::MatrixXd j(3 * pairs, 3);
  Eigen::VectorXd e(3 * pairs);
  const bool check_rig = config.vehicle_motion &&
      (config.EstimateRotation() || config.EstimateTranslation() || config.estimate_time_offset);
  RigSchedule motion;
  RigState rig;
  rig.nominal_ns = cal.offset_ns;
  bool rotation = false, translation = false, clock = false;
  for (int i = 1; i <= pairs; ++i) {
    const auto& previous = poses[i - 1];
    const auto& current = poses[i];
    const auto packets = imu.Between(previous.timestamp + cal.offset_ns,
                                     current.timestamp + cal.offset_ns);
    const auto delta = integrate(packets, imu.noise(), cal.bias);
    if (check_rig && motion.Observe(config, delta, packets, rig)) {
      rotation |= rig.rotation;
      translation |= rig.translation;
      clock |= rig.clock;
    }
    const Matrix3 visual =
        previous.pose.rotation * current.pose.rotation.transpose();
    const Matrix3 bc = cal.body_from_camera.rotation;
    j.block<3, 3>(3 * (i - 1), 0) =
        -delta.bias_jacobian.topLeftCorner<3, 3>();
    e.segment<3>(3 * (i - 1)) =
        LogRotation(delta.rotation.toRotationMatrix().transpose() * bc *
                    visual * bc.transpose());
    if (short_window) {
      // Limit the leverage of a single visual rotation in a rapid turn.
      // The displacement fit below uses the corrected IMU attitude.
      auto error = e.segment<3>(3 * (i - 1));
      const double weight = std::sqrt(.003 / std::max(.003, error.norm()));
      j.middleRows<3>(3 * (i - 1)) *= weight;
      error *= weight;
    }
  }
  // A sub-second window cannot separate all rotation noise from gyro bias.
  // Use 3 mrad rotation noise and a 0.01 rad/s bias prior for that window.
  const double regularization = short_window ? .09 : .01;
  const Matrix3 system = j.transpose() * j + regularization * Matrix3::Identity();
  const Vector3 bias = system.ldlt().solve(-j.transpose() * e);
  if (bias.allFinite() && bias.norm() < .3) cal.bias.head<3>() += bias;
  if (check_rig) {
    // These switches belong only to this startup fit. Normal joint
    // calibration can unlock them later during a supported manoeuvre.
    config.estimate_imu_extrinsics = false;
    config.estimate_extrinsic_rotation = rotation;
    config.estimate_extrinsic_translation = translation;
    config.estimate_time_offset = clock;
  }
}

void FitRotation(const std::vector<StereoFrame>& poses, const ImuData& imu,
                 const StereoConfig& config, Calibration& cal) {
  const auto integrate = *config.online_vislam == PreintegrationMethod::kTangent
                             ? TangentPreintegrate
                             : Preintegrate;
  // Disjoint two-frame spans. Skip both endpoints so the offset derivative
  // needs no samples after the most recently observed frame.
  const int spans = (poses.size() - 3) / 2;
  Eigen::MatrixXd j(3 * spans, 7);
  Eigen::VectorXd r(3 * spans);
  const int64_t nominal = cal.offset_ns;
  const Matrix3 initial = cal.body_from_camera.rotation;
  for (int step = 0; step < 5; ++step) {
    const Matrix3 bc = cal.body_from_camera.rotation;
    for (int i = 0; i < spans; ++i) {
      const auto& a = poses[1 + 2 * i];
      const auto& b = poses[3 + 2 * i];
      const auto delta = [&](int64_t offset) {
        return integrate(
            imu.Between(a.timestamp + offset, b.timestamp + offset),
            imu.noise(), cal.bias);
      };
      const Matrix3 visual = a.pose.rotation * b.pose.rotation.transpose();
      const auto d = delta(cal.offset_ns);
      const auto error = [&](const Matrix3& rot, const Preintegration& m) {
        return LogRotation(m.rotation.toRotationMatrix().transpose() * rot *
                           visual * rot.transpose());
      };
      const Vector3 e = error(bc, d);
      const double weight = std::sqrt(.003 / std::max(.003, e.norm()));
      r.segment<3>(3 * i) = weight * e;
      j.block<3, 3>(3 * i, 0) = -weight * d.bias_jacobian.topLeftCorner<3, 3>();
      for (int k = 0; k < 3; ++k)
        j.block<3, 1>(3 * i, 3 + k) =
            weight * (error(ExpRotation(Vector3::Unit(k) * 1e-6) * bc, d) - e) /
            1e-6;
      j.block<3, 1>(3 * i, 6).setZero();
      if (config.estimate_time_offset)
        j.block<3, 1>(3 * i, 6) = weight *
                                  (error(bc, delta(cal.offset_ns + 500000)) -
                                   error(bc, delta(cal.offset_ns - 500000))) /
                                  .001;
    }
    if (!step) {
      cal.rotation_observable =
          config.EstimateRotation() &&
          Observable(j.leftCols(3), j.middleCols(3, 3), .08);
      cal.offset_observable =
          config.estimate_time_offset &&
          Observable(j.leftCols(cal.rotation_observable ? 6 : 3),
                     j.rightCols(1), .4);
    }
    if (!cal.rotation_observable) j.middleCols(3, 3).setZero();
    if (!cal.offset_observable) j.col(6).setZero();
    Eigen::MatrixXd system = Eigen::MatrixXd::Zero(r.size() + 7, 7);
    Eigen::VectorXd rhs(r.size() + 7);
    system.topRows(r.size()) = j;
    rhs.head(r.size()) = -r;
    // 1 mrad visual rotation error, 0.1 rad/s bias, 0.01 rad mounting
    // and 3 ms delay priors relative to the supplied calibration.
    system.bottomRows(7).diagonal() << .01, .01, .01, .1, .1, .1,
        .001 / config.time_offset_prior_sigma;
    rhs.tail(7) << -.01 * cal.bias.head<3>(),
        -.1 * LogRotation(bc * initial.transpose()),
        (nominal - cal.offset_ns) * 1e-12 / config.time_offset_prior_sigma;
    const Eigen::VectorXd dx = system.colPivHouseholderQr().solve(rhs);
    cal.bias.head<3>() += dx.head<3>();
    if (cal.rotation_observable)
      cal.body_from_camera.rotation = ExpRotation(dx.segment<3>(3)) * bc;
    if (cal.offset_observable) cal.offset_ns += std::llround(dx[6] * 1e9);
    if (std::abs(cal.offset_ns - nominal) > 10000000 ||
        (cal.offset_observable &&
         !imu.CoversInterval(poses.front().timestamp + cal.offset_ns,
                             poses.back().timestamp + cal.offset_ns))) {
      cal.offset_ns = nominal;
      cal.offset_observable = false;
    }
    if (LogRotation(cal.body_from_camera.rotation * initial.transpose())
            .norm() > .03) {
      cal.body_from_camera.rotation = initial;
      cal.rotation_observable = false;
    }
  }
}

// Apply the same second difference to all columns and the measured
// displacement. This cancels initial velocity and earlier integration error.
bool DifferenceVelocities(Eigen::MatrixXd& a, Eigen::VectorXd& y, int n,
                          int radius) {
  const int stride = 3 * radius;
  for (int i = 0; i < n; i += 3) {
    const int j = i + stride, k = j + stride;
    const double left = a(j, 0) - a(i, 0);
    const double right = a(k, 0) - a(j, 0);
    if (!(left > 0 && right > 0)) return false;
    const double factor = 2 / (left + right);
    a.middleRows(i, 3) =
        (factor * ((a.middleRows(k, 3) - a.middleRows(j, 3)) / right -
                   (a.middleRows(j, 3) - a.middleRows(i, 3)) / left)).eval();
    y.segment<3>(i) =
        (factor * ((y.segment<3>(k) - y.segment<3>(j)) / right -
                   (y.segment<3>(j) - y.segment<3>(i)) / left)).eval();
  }
  return true;
}

// Profile out gravity, accel bias and, for displacement rows, initial velocity.
// This estimate contains neither the bias prior nor a gravity-norm constraint.
struct ScaleFit {
  double delta;
  double variance;
};

std::optional<ScaleFit> ProjectedScale(const Eigen::MatrixXd& a,
                                     const Eigen::VectorXd& y, int n,
                                     double min_rms, int radius,
                                     bool displacement = false) {
  // The projection is the Schur complement of the joint linear fit in
  // [velocity, gravity, accelerometer bias, relative metric scale]. A weak
  // scale direction must not be made observable by a bias regularizer.
  const int start = displacement ? 0 : 3;
  const auto nuisance = a.block(0, start, n, 9 - start);
  const auto column = a.col(12).head(n);
  const auto qr = nuisance.colPivHouseholderQr();
  const Eigen::VectorXd independent =
      column - nuisance * qr.solve(column);
  if (independent.squaredNorm() <= min_rms * min_rms * (n / 3.))
    return std::nullopt;
  const double delta = independent.dot(y.head(n)) / independent.squaredNorm();
  if (!std::isfinite(delta)) return std::nullopt;
  // Adjacent second differences overlap. Approximate one independent
  // sample per full two-span interval, not one per camera exposure.
  const Eigen::VectorXd rhs = y.head(n) - column * delta;
  const double residual = (rhs - nuisance * qr.solve(rhs)).squaredNorm();
  const double variance = residual * (2 * radius) /
      ((n - qr.rank() - 1) * independent.squaredNorm());
  if (!std::isfinite(variance)) return std::nullopt;
  return ScaleFit{delta, variance};
}

std::optional<Vector3> FitAcceleration(const std::vector<StereoFrame>& poses,
                                       const ImuData& imu,
                                       const StereoConfig& config,
                                       Calibration& cal, bool stereo = false,
                                       bool refinement = false,
                                       ScaleDiagnostics* diagnostics = nullptr,
                                       const Matrix3& gyro_response =
                                           Matrix3::Identity(),
                                       bool gyro_rotations = false) {
  const auto integrate = *config.online_vislam == PreintegrationMethod::kTangent
                             ? TangentPreintegrate
                             : Preintegrate;
  // Double-integrated specific force. Stack [v0, gravity, accel bias,
  // camera lever-arm correction] directly in the visual metric frame.
  const auto body = [&](const StereoFrame& f) {
    return Inverse(Compose(cal.body_from_camera, f.pose));
  };
  const auto first = body(poses.front());
  int n = 3 * (poses.size() - 1);
  Eigen::MatrixXd a = Eigen::MatrixXd::Zero(n + 7, 13);
  Eigen::VectorXd y = Eigen::VectorXd::Zero(n + 7);
  double time = 0;
  Vector3 dp = Vector3::Zero(), dv = Vector3::Zero();
  Matrix3 jp = Matrix3::Zero(), jv = Matrix3::Zero();
  Matrix3 attitude = first.rotation;
  bool small_turn = gyro_rotations;
  for (size_t i = 1; i < poses.size(); ++i) {
    auto prev = body(poses[i - 1]), next = body(poses[i]);
    const auto samples = imu.Between(poses[i - 1].timestamp + cal.offset_ns,
                                     poses[i].timestamp + cal.offset_ns);
    // Specific force rotates during the exposure interval. Keep its
    // integral and bias derivative on the same axes as the live window.
    const auto d = gyro_response.isIdentity(0.)
                       ? integrate(samples, imu.noise(), cal.bias)
                       : PreintegrateWithGyroResponse(
                             samples, imu.noise(), cal.bias,
                             *config.online_vislam, gyro_response);
    if (gyro_rotations) {
      // Keep the visual camera centres. Rotate the physical lever arm with
      // the same preintegrated attitudes used for the specific force.
      prev.rotation = attitude;
      attitude = attitude * d.rotation.toRotationMatrix();
      // The mean specific force is a useful vertical reference only
      // while orientation stays close to its initial value (20 degrees).
      if ((attitude - first.rotation).squaredNorm() > .24) small_turn = false;
      next.rotation = attitude;
      next.translation =
          poses[i].pose.Center() - attitude * cal.body_from_camera.translation;
    }
    dp += dv * d.dt + prev.rotation * d.position;
    dv += prev.rotation * d.velocity;
    jp += jv * d.dt + prev.rotation * d.bias_jacobian.bottomRightCorner<3, 3>();
    jv += prev.rotation * d.bias_jacobian.block<3, 3>(3, 3);
    time += d.dt;
    const int k = 3 * (i - 1);
    a.block<3, 3>(k, 0) = time * Matrix3::Identity();
    a.block<3, 3>(k, 3) = .5 * time * time * Matrix3::Identity();
    a.block<3, 3>(k, 6) = jp;
    a.block<3, 3>(k, 9) = next.rotation - first.rotation;
    // delta_s multiplies the camera centre displacement, never the
    // physical IMU-camera lever arm.
    a.block<3, 1>(k, 12) = poses.front().pose.Center() - poses[i].pose.Center();
    y.segment<3>(k) = next.translation - first.translation - dp;
  }
  std::optional<ScaleFit> fast_scale, displacement_scale;
  int scale_radius = 0;
  double acceleration_sigma = .005;
  std::optional<Eigen::Matrix<double, 3, 8>> holdout;
  if (refinement) {
    const int radius = std::min(20, n / 15);
    const int stride = 3 * radius;
    // Use the same training interval for both bandwidths. Reserve the last
    // two full velocity spans exclusively for testing the joint solution.
    if (config.monocular && n >= 6 * stride && radius >= 2) {
      const int rows = n - 2 * stride - 3;
      Eigen::MatrixXd fast = a.topRows(rows);
      Eigen::VectorXd rhs = y.head(rows);
      const int half = radius / 2;
      const int count = rows - 6 * half;
      if (!DifferenceVelocities(fast, rhs, count, half)) return std::nullopt;
      fast_scale = ProjectedScale(fast, rhs, count, .20, half);
      scale_radius = radius;
      // Work on the original integrated displacements as well as velocity
      // differences. Projecting away v0 prevents constant-speed motion from
      // masquerading as scale excitation. Never use the held-out interval.
      if (fast_scale)
        displacement_scale = ProjectedScale(a, y, rows, .05, radius, true);
    }
    n -= 2 * stride;
    if (!DifferenceVelocities(a, y, n, radius)) return std::nullopt;
    // Reserve the last pair of mean velocities, including both endpoints.
    // Discard overlapping training rows so no raw interval contributes to
    // both the fit and the innovation test. Short histories retain the RMS gate.
    if (n >= 4 * stride) {
      auto& check = holdout.emplace();
      check.leftCols<6>() = a.block(n - 3, 3, 3, 6);
      check.col(6) = a.block<3, 1>(n - 3, 12);
      check.col(7) = y.segment<3>(n - 3);
      n -= 2 * stride + 3;
    }
    a.conservativeResize(n + 7, Eigen::NoChange);
    y.conservativeResize(n + 7);
    a.bottomRows(7).setZero();
    y.tail(7).setZero();
    a.leftCols(3).setZero();
    // Differencing maps 5 mm position noise to acceleration noise. Use
    // the nominal span here, and the exact per-sample times in the rows.
    const double span = time * radius / (poses.size() - 1);
    acceleration_sigma = .005 * std::sqrt(6.) / (span * span);
  }
  // A weak axis must not disable the other two bias directions. Project
  // out velocity and gravity before inspecting the excitation spectrum.
  const auto nuisance = a.topLeftCorner(n, 6);
  const auto accel = a.block(0, 6, n, 3);
  const Eigen::MatrixXd projected =
      accel - nuisance * nuisance.colPivHouseholderQr().solve(accel);
  const auto svd = projected.jacobiSvd(Eigen::ComputeFullV);
  int rank = (svd.singularValues().array() > .035).count();
  if (refinement && svd.singularValues().minCoeff() < .15) return std::nullopt;
  Matrix3 active =
      svd.matrixV().leftCols(rank) * svd.matrixV().leftCols(rank).transpose();
  // During a quiet start a constant accelerometer bias is nearly collinear
  // with gravity. Its component along gravity can be separated using the
  // known gravity magnitude. Fit that component alone and keep the other
  // two frozen. Scale must still be observable without the bias prior.
  const bool vertical_only = small_turn && !rank && time > 0. &&
                             std::abs(dv.norm() / time - config.gravity_magnitude) < .4;
  if (vertical_only) {
    const Vector3 up = first.rotation.transpose() * dv.normalized();
    active = up * up.transpose();
    rank = 1;
  }
  cal.acceleration_observable = rank > 0;
  a.block(0, 6, n, 3) = (accel * active).eval();
  cal.translation_observable =
      !refinement && config.EstimateTranslation() &&
      Observable(a.topLeftCorner(n, 9), a.block(0, 9, n, 3), .15);
  if (!cal.translation_observable) a.middleCols(9, 3).setZero();
  const bool mono = !stereo && !refinement;
  // A short span retains translational excitation, a long span attenuates
  // position noise. These estimates share observations, so use agreement as
  // a gate, never as two independent measurements in the marginal prior.
  double scale_delta = 0.;
  if (fast_scale && displacement_scale && holdout) {
    const auto slow_scale = ProjectedScale(a, y, n, .10, scale_radius);
    if (slow_scale && std::abs(slow_scale->delta - fast_scale->delta) < .04 &&
        std::abs(slow_scale->delta - displacement_scale->delta) < .04 &&
        std::abs(fast_scale->delta - displacement_scale->delta) < .04) {
      scale_delta = displacement_scale->delta;
      if (std::abs(scale_delta) > .20) return std::nullopt;
      // Use the profiled variance to damp the update. The two correlated
      // acceleration fits validate it but contribute no extra information.
      constexpr double kScaleVariance = .05 * .05;
      scale_delta *= kScaleVariance /
          (kScaleVariance + displacement_scale->variance);
      if (std::abs(scale_delta) < .015) scale_delta = 0.;
      y.head(n) -= a.col(12).head(n) * scale_delta;
    }
  }
  cal.scale_observable =
      mono && Observable(a.topLeftCorner(n, 12), a.topRightCorner(n, 1), 1e-7);
  if (!cal.scale_observable) a.col(12).setZero();
  // Conservative 5 mm visual-position noise, 0.2 m/s² and 1 cm priors.
  a.bottomRows(7).rightCols(7).diagonal() << .025, .025, .025, .5, .5, .5,
      mono ? 0. : 1.;
  if (mono && config.mono_scale_window_s > 0.) {
    // In a long, near-planar start, horizontal tilt and acceleration bias
    // are weakly separated. Use 2 cm visual scatter and a 0.08 m/s² bias
    // prior. The observability test below still excludes every prior row.
    acceleration_sigma = .02;
    a.bottomRows(7).middleCols(6, 3).diagonal().setConstant(acceleration_sigma / .08);
  }
  if (refinement)
    a.bottomRows(7).middleCols(6, 3).diagonal().setConstant(acceleration_sigma /
                                                            .2);
  Eigen::VectorXd x = a.colPivHouseholderQr().solve(y);
  // Constrain gravity during the joint fit, before committing scale and
  // bias. Each iteration solves for absolute parameters in a tangent plane.
  if ((rank || mono) && std::abs(x.segment<3>(3).norm() - config.gravity_magnitude) < 1.5) {
    const Eigen::MatrixXd gravity_columns = a.middleCols(3, 3);
    for (int k = 0; k < 4; ++k) {
      Eigen::MatrixXd system = a;
      const Vector3 down = x.segment<3>(3).normalized();
      const Matrix3 horizontal = Matrix3::Identity() - down * down.transpose();
      system.middleCols(3, 3) = gravity_columns * horizontal;
      Eigen::VectorXd rhs = y - gravity_columns * (config.gravity_magnitude * down);
      if (refinement || mono) {
        // A bad map position contaminates several differenced accelerations.
        // Use a single Cauchy weight for all three axes of each observation,
        // without downweighting the bias prior or relaxing the raw RMS gate.
        const Eigen::VectorXd errors = a.topRows(n) * x - y.head(n);
        std::vector<double> norms;
        norms.reserve(n / 3);
        for (int i = 0; i < n; i += 3)
          norms.push_back(errors.segment<3>(i).norm());
        auto middle = norms.begin() + norms.size() / 2;
        std::nth_element(norms.begin(), middle, norms.end());
        // Adapt to nominal residuals without letting a few displaced
        // positions determine the scale. The raw acceptance gate stays fixed.
        const double scale = std::max(2 * acceleration_sigma, 2 * *middle);
        for (int i = 0; i < n; i += 3) {
          const double weight =
              scale / std::hypot(scale, errors.segment<3>(i).norm());
          system.middleRows(i, 3) *= weight;
          rhs.segment<3>(i) *= weight;
        }
      }
      x = system.colPivHouseholderQr().solve(rhs);
      x.segment<3>(3) = (config.gravity_magnitude * down + horizontal * x.segment<3>(3)).eval();
    }
  }
  if (refinement) {
    // Reject inconsistent histories before mutating calibration. The
    // unweighted acceleration model remains the validation metric (m/s²).
    const Eigen::VectorXd error = accel * x.segment<3>(6) - y.head(n);
    const auto residual =
        Eigen::Map<const Eigen::Matrix3Xd>(error.data(), 3, n / 3)
            .colwise() + x.segment<3>(3);
    if (!x.allFinite() || residual.squaredNorm() > n * .05 * .05 ||
        std::abs(x.segment<3>(3).norm() - config.gravity_magnitude) > .01 ||
        x.segment<3>(6).norm() > .5)
      return std::nullopt;
    if (holdout) {
      const auto& h = *holdout;
      const Vector3 innovation = h.leftCols<6>() * x.segment<6>(3) +
                                 h.col(6) * scale_delta - h.col(7);
      const Vector3 previous = h.leftCols<3>() * Vector3(0, 0, config.gravity_magnitude) - h.col(7);
      // Include model mismatch (0.03 m/s²) as well as differenced pixel noise.
      const double sigma = std::hypot(.03, acceleration_sigma);
      if (!innovation.allFinite() || innovation.norm() > 4 * sigma ||
          innovation.norm() > previous.norm() + sigma)
        return std::nullopt;
    }
    cal.scale *= 1. + scale_delta;
    cal.bias.tail<3>() += x.segment<3>(6);
    if (cal.bias.tail<3>().norm() > .8) return std::nullopt;
    return x.segment<3>(3);
  }
  if (cal.acceleration_observable && x.segment<3>(6).norm() < .8)
    cal.bias.tail<3>() = x.segment<3>(6);
  else
    cal.acceleration_observable = false;
  if (cal.translation_observable && x.segment<3>(9).norm() < .03)
    cal.body_from_camera.translation += x.segment<3>(9);
  else
    cal.translation_observable = false;
  if (mono) {
    // The camera displacement column is in arbitrary map units. Test the
    // excitation in metres after projecting out gravity, bias and velocity.
    const double scale = 1. + x[12];
    const double root_count = std::sqrt(n / 3.);
    const double rms = (a.topRows(n) * x - y.head(n)).norm() / root_count;
    // After removing initial velocity, displacement from acceleration
    // scales quadratically with duration. A quiet half-length fit may use
    // a quarter of the nominal floor if the residual is small enough.
    const double floor = config.mono_scale_window_s > 0. ? .12 : config.mono_scale_excitation_floor;
    const double short_floor = vertical_only ? .25 * floor : .5 * floor;
    const double required = std::max(
        config.mono_scale_residual_factor * rms,
        gyro_rotations ? std::clamp(2.85 * rms, short_floor, floor) : floor);
    const double sensitivity = cal.scale_observable && x.allFinite()
        ? Sensitivity(a.topLeftCorner(n, 12), scale * a.topRightCorner(n, 1))
        : 0.;
    if (diagnostics)
      *diagnostics = {scale, rms, sensitivity / root_count, required,
                      x.segment<3>(3).norm(), x.segment<3>(6).norm(), rank};
    cal.scale_observable = cal.scale_observable && x.allFinite() &&
        scale > 0 && std::abs(x.segment<3>(3).norm() - config.gravity_magnitude) < .1 &&
        x.segment<3>(6).norm() < .8 && rms < .04 &&
        sensitivity > required * root_count;
    if (cal.scale_observable) {
      cal.scale = scale;
      cal.gravity_local = x.segment<3>(3);
    }
  }
  return std::nullopt;
}
}  // namespace
std::optional<Vector3> RefineGravity(
    const std::vector<StereoFrame>& poses, const ImuData& imu,
    const StereoConfig& config, Calibration& calibration,
    const Matrix3& gyro_response) {
  if (poses.size() < 15 || !config.online_vislam) return std::nullopt;
  auto fit = calibration;
  // Integrate around the last accepted window bias. Fit only its increment.
  const auto g = FitAcceleration(poses, imu, config, fit, false, true,
                                 nullptr, gyro_response);
  if (!g || g->normalized().z() < std::cos(.05)) return std::nullopt;
  calibration.scale = fit.scale;
  calibration.bias.tail<3>() = fit.bias.tail<3>();
  calibration.acceleration_observable = true;
  return g;
}

std::optional<Calibration> Calibrate(const std::vector<StereoFrame>& poses,
                                     const ImuData& imu,
                                     const StereoConfig& config,
                                     const CameraPose& nominal,
                                     CalibrationMode mode,
                                     ScaleDiagnostics* diagnostics) {
  if (diagnostics) *diagnostics = {};
  if (poses.size() < 15 || !config.online_vislam) return std::nullopt;
  const bool stereo = mode == CalibrationMode::kStereo;
  Calibration cal;
  cal.body_from_camera = nominal;
  cal.offset_ns = std::llround(config.camera_imu_offset_s * 1e9);
  if (stereo) {
    FitStationary(poses, imu, cal.offset_ns, cal);
    if (cal.stationary) return cal;
  }
  // Stereo baseline fixes the metric scale. Start from a linear gyro bias
  // solve, then refine it together with mounting and clock only if observable.
  const bool short_window = mode == CalibrationMode::kMonocularShort;
  auto startup = config;
  FitGyroBias(poses, imu, startup, cal, short_window);
  if (!short_window) FitRotation(poses, imu, startup, cal);
  if (!cal.bias.allFinite() || cal.bias.head<3>().norm() > .3)
    return std::nullopt;
  FitAcceleration(poses, imu, startup, cal, stereo, false, diagnostics,
                  Matrix3::Identity(), short_window);
  return cal;
}
}  // namespace keyframe::inertial
