#include "tiger_vslam/vislam_calibration.h"

#include <Eigen/QR>
#include <Eigen/SVD>
#include <algorithm>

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
bool Observable(const Eigen::MatrixXd& nuisance, const Eigen::MatrixXd& target,
                double threshold) {
  const Eigen::MatrixXd projected =
      target - nuisance * nuisance.colPivHouseholderQr().solve(target);
  return projected.jacobiSvd().singularValues().minCoeff() > threshold;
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

void FitStereoGyroBias(const std::vector<StereoFrame>& poses,
                       const ImuData& imu, const StereoConfig& config,
                       Calibration& cal) {
  const auto integrate = *config.online_vislam == PreintegrationMethod::kTangent
                             ? TangentPreintegrate
                             : Preintegrate;
  const int pairs = static_cast<int>(poses.size()) - 1;
  Eigen::MatrixXd j(3 * pairs, 3);
  Eigen::VectorXd e(3 * pairs);
  for (int i = 1; i <= pairs; ++i) {
    const auto& previous = poses[i - 1];
    const auto& current = poses[i];
    const auto delta = integrate(
        imu.Between(previous.timestamp + cal.offset_ns,
                    current.timestamp + cal.offset_ns),
        imu.noise(), cal.bias);
    const Matrix3 visual =
        previous.pose.rotation * current.pose.rotation.transpose();
    const Matrix3 bc = cal.body_from_camera.rotation;
    j.block<3, 3>(3 * (i - 1), 0) =
        -delta.bias_jacobian.topLeftCorner<3, 3>();
    e.segment<3>(3 * (i - 1)) =
        LogRotation(delta.rotation.toRotationMatrix().transpose() * bc *
                    visual * bc.transpose());
  }
  const Matrix3 system = j.transpose() * j + .01 * Matrix3::Identity();
  const Vector3 bias = system.ldlt().solve(-j.transpose() * e);
  if (bias.allFinite() && bias.norm() < .3) cal.bias.head<3>() += bias;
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
    if (std::abs(cal.offset_ns - nominal) > 10000000) {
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

std::optional<Vector3> FitAcceleration(const std::vector<StereoFrame>& poses,
                                       const ImuData& imu,
                                       const StereoConfig& config,
                                       Calibration& cal, bool stereo = false,
                                       bool refinement = false) {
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
  for (size_t i = 1; i < poses.size(); ++i) {
    const auto prev = body(poses[i - 1]), next = body(poses[i]);
    const auto d = integrate(imu.Between(poses[i - 1].timestamp + cal.offset_ns,
                                         poses[i].timestamp + cal.offset_ns),
                             imu.noise(), cal.bias);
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
  double acceleration_sigma = .005;
  std::optional<Eigen::Matrix<double, 3, 7>> holdout;
  if (refinement) {
    // Difference adjacent mean velocities over ~1 s at 20 Hz. This cancels
    // v0 and earlier integration errors. Apply the SAME linear operator to
    // the IMU Jacobians, gravity and visual positions. Row i ends at pose i+1.
    const int radius = std::min(20, n / 15);
    const int stride = 3 * radius;
    n -= 2 * stride;
    for (int i = 0; i < n; i += 3) {
      const int j = i + stride, k = j + stride;
      const double left = a(j, 0) - a(i, 0);
      const double right = a(k, 0) - a(j, 0);
      if (!(left > 0 && right > 0)) return std::nullopt;
      const double factor = 2 / (left + right);
      a.middleRows(i, 3) =
          (factor * ((a.middleRows(k, 3) - a.middleRows(j, 3)) / right -
                     (a.middleRows(j, 3) - a.middleRows(i, 3)) / left)).eval();
      y.segment<3>(i) =
          (factor * ((y.segment<3>(k) - y.segment<3>(j)) / right -
                     (y.segment<3>(j) - y.segment<3>(i)) / left)).eval();
    }
    // Reserve the last pair of mean velocities, including both endpoints.
    // Discard overlapping training rows so no raw interval contributes to
    // both the fit and the innovation test. Short histories retain the RMS gate.
    if (n >= 4 * stride) {
      auto& check = holdout.emplace();
      check.leftCols<6>() = a.block(n - 3, 3, 3, 6);
      check.col(6) = y.segment<3>(n - 3);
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
  const int rank = (svd.singularValues().array() > .035).count();
  if (refinement && svd.singularValues().minCoeff() < .15) return std::nullopt;
  const Matrix3 active =
      svd.matrixV().leftCols(rank) * svd.matrixV().leftCols(rank).transpose();
  cal.acceleration_observable = rank > 0;
  a.block(0, 6, n, 3) = (accel * active).eval();
  cal.translation_observable =
      !refinement && config.EstimateTranslation() &&
      Observable(a.topLeftCorner(n, 9), a.block(0, 9, n, 3), .15);
  if (!cal.translation_observable) a.middleCols(9, 3).setZero();
  cal.scale_observable =
      !stereo && !refinement &&
      Observable(a.topLeftCorner(n, 12), a.topRightCorner(n, 1), .05);
  if (!cal.scale_observable) a.col(12).setZero();
  // Conservative 5 mm visual-position noise, 0.2 m/s² and 1 cm priors.
  a.bottomRows(7).rightCols(7).diagonal() << .025, .025, .025, .5, .5, .5,
      1.;  // sigma_s = 0.005
  if (refinement)
    a.bottomRows(7).middleCols(6, 3).diagonal().setConstant(acceleration_sigma /
                                                            .2);
  Eigen::VectorXd x = a.colPivHouseholderQr().solve(y);
  // Constrain gravity during the joint fit, before committing scale and
  // bias. Each iteration solves for absolute parameters in a tangent plane.
  if (rank && std::abs(x.segment<3>(3).norm() - 9.81) < 1.5) {
    const Eigen::MatrixXd gravity_columns = a.middleCols(3, 3);
    for (int k = 0; k < 4; ++k) {
      Eigen::MatrixXd system = a;
      const Vector3 down = x.segment<3>(3).normalized();
      const Matrix3 horizontal = Matrix3::Identity() - down * down.transpose();
      system.middleCols(3, 3) = gravity_columns * horizontal;
      Eigen::VectorXd rhs = y - gravity_columns * (9.81 * down);
      if (refinement) {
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
      x.segment<3>(3) = (9.81 * down + horizontal * x.segment<3>(3)).eval();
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
        std::abs(x.segment<3>(3).norm() - 9.81) > .01 ||
        x.segment<3>(6).norm() > .5)
      return std::nullopt;
    if (holdout) {
      const auto& h = *holdout;
      const Vector3 innovation = h.leftCols<6>() * x.segment<6>(3) - h.col(6);
      const Vector3 previous = h.leftCols<3>() * Vector3(0, 0, 9.81) - h.col(6);
      // Include model mismatch (0.03 m/s²) as well as differenced pixel noise.
      const double sigma = std::hypot(.03, acceleration_sigma);
      if (!innovation.allFinite() || innovation.norm() > 4 * sigma ||
          innovation.norm() > previous.norm() + sigma)
        return std::nullopt;
    }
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
  if (cal.scale_observable && std::abs(x[12]) < .02)
    cal.scale += x[12];
  else
    cal.scale_observable = false;
  return std::nullopt;
}
}  // namespace
std::optional<Vector3> RefineGravity(const std::vector<StereoFrame>& poses,
                                     const ImuData& imu,
                                     const StereoConfig& config,
                                     Calibration& calibration) {
  if (poses.size() < 15 || !config.online_vislam) return std::nullopt;
  auto fit = calibration;
  // Integrate around the last accepted window bias. Fit only its increment.
  const auto g = FitAcceleration(poses, imu, config, fit, false, true);
  if (!g || g->normalized().z() < std::cos(.05)) return std::nullopt;
  calibration.bias.tail<3>() = fit.bias.tail<3>();
  calibration.acceleration_observable = true;
  return g;
}

std::optional<Calibration> Calibrate(const std::vector<StereoFrame>& poses,
                                     const ImuData& imu,
                                     const StereoConfig& config,
                                     const CameraPose& nominal,
                                     CalibrationMode mode) {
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
  if (stereo) FitStereoGyroBias(poses, imu, config, cal);
  FitRotation(poses, imu, config, cal);
  if (!cal.bias.allFinite() || cal.bias.head<3>().norm() > .3)
    return std::nullopt;
  FitAcceleration(poses, imu, config, cal, stereo);
  return cal;
}
}  // namespace keyframe::inertial
