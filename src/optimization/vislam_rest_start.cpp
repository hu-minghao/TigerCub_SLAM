#include "vislam_rest_start.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace keyframe::inertial {

std::optional<MonoRestStart> StationaryPrefix(const ImuData& imu, int64_t first_ns,
                                             int64_t last_ns, int64_t offset_ns,
                                             double gravity_magnitude) {
  const auto& samples = imu.packets();
  const auto first = std::lower_bound(
      samples.begin(), samples.end(), first_ns + offset_ns,
      [](const ImuSample& p, int64_t stamp) { return p.timestamp < stamp; });
  if (first == samples.end()) return {};
  MonoRestStart rest;
  rest.begin_ns = first->timestamp;
  rest.offset_ns = offset_ns;
  size_t count = 0;
  double gyro_variance = 0., accel_variance = 0.;
  for (auto p = first; p != samples.end(); ++p) {
    if (p->timestamp > last_ns + offset_ns ||
        p->timestamp - rest.begin_ns > 15000000000LL ||
        (count && !p->Follows(rest.end_ns)) || p->gyro.norm() > .02 ||
        std::abs(p->acceleration.norm() - gravity_magnitude) > .3)
      break;
    const Vector3 dg = p->gyro - rest.gyro;
    const Vector3 da = p->acceleration - rest.acceleration;
    // An isolated vibration need not mark the start of travel. Reject a
    // strong shock or a sustained acceleration relative to the quiet mean.
    if (count >= 10) {
      Vector3 recent = Vector3::Zero();
      for (int j = 0; j < 5; ++j) recent += (p - j)->acceleration;
      if (dg.norm() > .012 || da.norm() > .35 ||
          (.2 * recent - rest.acceleration).norm() > .12)
        break;
    }
    ++count;
    rest.gyro += dg / count;
    rest.acceleration += da / count;
    gyro_variance += dg.dot(p->gyro - rest.gyro);
    accel_variance += da.dot(p->acceleration - rest.acceleration);
    rest.end_ns = p->timestamp;
  }
  if (count < 20 || rest.end_ns - rest.begin_ns < 300000000 ||
      gyro_variance > count * .005 * .005 || accel_variance > count * .08 * .08)
    return {};
  // The three-axis sum deliberately overestimates a per-axis mean
  // variance, allowing for correlation between adjacent packets.
  rest.gyro_mean_variance = gyro_variance / ((count - 1.) * count);
  return rest;
}

namespace {
// Mean gyro rate on the exact two exposure endpoints, including fractional
// samples. This is a timing score, not an extra factor in the VI solve.
Vector3 MeanRate(const ImuData& imu, const ImageRate& image, int64_t offset) {
  const auto p = imu.Between(image.begin_ns + offset, image.end_ns + offset);
  Vector3 sum = Vector3::Zero();
  for (size_t j = 1; j < p.size(); ++j)
    sum += .5 * (p[j].gyro + p[j - 1].gyro) * (p[j].timestamp - p[j - 1].timestamp);
  return sum / (image.end_ns - image.begin_ns);
}
}  // namespace

std::optional<int64_t> StartupClock(const ImuData& imu,
                                    const std::vector<ImageRate>& rates,
                                    int64_t nominal_ns) {
  constexpr int steps = 40;
  constexpr int64_t step_ns = 2000000;
  if (rates.size() < 18 ||
      !imu.CoversInterval(rates.front().begin_ns + nominal_ns - steps * step_ns,
                          rates.back().end_ns + nominal_ns + steps * step_ns))
    return {};
  double signal = 0;
  for (size_t i = 0; i < rates.size(); ++i) {
    if (rates[i].begin_ns >= rates[i].end_ns || !rates[i].angular_velocity.allFinite() ||
        (i && rates[i].begin_ns != rates[i - 1].end_ns))
      return {};
    if (i) signal += (rates[i].angular_velocity - rates[i - 1].angular_velocity).squaredNorm();
  }
  if (signal < .012 * .012 * (rates.size() - 1)) return {};
  // Differences remove a constant gyro bias and attenuate smooth translational
  // flow. Score interleaved transitions separately to reject a spurious peak.
  std::array<double, 2 * steps + 1> costs{}, even{}, odd{};
  for (int k = 0; k <= 2 * steps; ++k) {
    const auto offset = nominal_ns + (k - steps) * step_ns;
    Vector3 previous = Vector3::Zero();
    for (size_t i = 0; i < rates.size(); ++i) {
      const Vector3 residual = rates[i].angular_velocity - MeanRate(imu, rates[i], offset);
      if (i) {
        const double cost = std::log1p((residual - previous).squaredNorm() / (.015 * .015));
        (i % 2 ? odd : even)[k] += cost;
        costs[k] += cost;
      }
      previous = residual;
    }
  }
  const auto best = [](const auto& v) {
    return int(std::min_element(v.begin(), v.end()) - v.begin());
  };
  const int k = best(costs);
  if (!k || k == 2 * steps || std::abs(best(even) - best(odd)) > 6 ||
      costs[k] >= .8 * costs[steps] || std::abs(k - steps) < 3)
    return {};
  return nominal_ns + (k - steps) * step_ns;
}

std::optional<Vector3> StartupTilt(const ImuData& imu,
                                   const std::vector<ImageRate>& distant_rates,
                                   int64_t offset_ns, const Vector3& gyro_bias) {
  // For a small left perturbation d to R_bc, w_b - R_bc w_c is
  // d x (R_bc w_c). Fit only the horizontal components during yaw turns.
  struct Turn {
    double yaw;
    Eigen::Vector2d difference;
  };
  std::vector<Turn> turns;
  for (const auto& rate : distant_rates) {
    if (rate.begin_ns >= rate.end_ns || !rate.angular_velocity.allFinite() ||
        !imu.CoversInterval(rate.begin_ns + offset_ns, rate.end_ns + offset_ns))
      return {};
    const Vector3 w = MeanRate(imu, rate, offset_ns) - gyro_bias;
    if (std::abs(w.z()) < .06 || w.head<2>().norm() > .35 * std::abs(w.z()) ||
        std::abs(w.z() - rate.angular_velocity.z()) > .015)
      continue;
    const Vector3 diff = w - rate.angular_velocity;
    turns.push_back({rate.angular_velocity.z(), {-diff.y(), diff.x()}});
  }
  if (turns.size() < 12) return {};
  const auto solve = [&](size_t begin, size_t step) -> std::optional<Eigen::Vector2d> {
    Eigen::Vector2d delta = Eigen::Vector2d::Zero();
    constexpr double sigma = .003;
    for (int pass = 0; pass < 5; ++pass) {
      double energy = 0.;
      Eigen::Vector2d rhs = Eigen::Vector2d::Zero();
      for (size_t i = begin; i < turns.size(); i += step) {
        const auto& t = turns[i];
        const double err = (t.difference - delta * t.yaw).squaredNorm();
        const double weight = pass ? 1. / (1. + err / (sigma * sigma)) : 1.;
        energy += weight * t.yaw * t.yaw;
        rhs += weight * t.yaw * t.difference;
      }
      // An outlier in the first least-squares step can temporarily reduce
      // the weights of the true inliers. Test excitation after convergence.
      if (!(energy > 1.e-10) || (pass == 4 && energy < .05)) return {};
      delta = rhs / energy;
    }
    return delta;
  };
  const auto even = solve(0, 2), odd = solve(1, 2), tilt = solve(0, 1);
  if (!even || !odd || !tilt || (*even - *odd).norm() > .010 ||
      tilt->norm() < .006 || tilt->norm() > .085)
    return {};
  // Decline the update when a moving foreground or poor synchronization
  // explains most of the apparent visual-inertial disagreement.
  double before = 0., after = 0.;
  for (const auto& t : turns) {
    before += std::min(.01, t.difference.norm());
    after += std::min(.01, (t.difference - *tilt * t.yaw).norm());
  }
  if (after > .6 * before) return {};
  return Vector3(tilt->x(), tilt->y(), 0.);
}

std::optional<size_t> RecentRestStart(const std::vector<StereoFrame>& poses) {
  // Early translation from distant landmarks can be poorly conditioned
  // even when the recovered rotation is accurate. Once the ground scale
  // has independent support, retry with a more recent visual origin.
  if (poses.size() <= 16) return {};
  size_t first = poses.size() - 16;
  while (first && poses.back().timestamp - poses[first].timestamp < 1500000000)
    --first;
  if (!first) return {};
  int64_t motion_ns = 0;
  for (size_t i = first + 1; i < poses.size(); ++i) {
    const auto dt = poses[i].timestamp - poses[i - 1].timestamp;
    if (dt <= 0 || dt > 150000000) return {};
    const auto& v = poses[i].ground_velocity;
    if (v && v->sigma <= .12 && v->metres_per_second.norm() > .2)
      motion_ns += dt;
  }
  if (motion_ns < 250000000) return {};
  return first;
}

std::optional<Calibration> AlignFromRest(
    const std::vector<StereoFrame>& poses, const ImuData& imu,
    const StereoConfig& config, const CameraPose& bc,
    const MonoRestStart& rest, ScaleDiagnostics& fit) {
  fit = {};
  if (poses.size() < 15 || !config.online_vislam ||
      poses.front().timestamp + rest.offset_ns <= rest.end_ns ||
      poses.back().timestamp + rest.offset_ns - rest.end_ns > 12000000000LL ||
      !imu.CoversInterval(rest.end_ns, poses.back().timestamp + rest.offset_ns))
    return {};
  Calibration cal;
  cal.offset_ns = rest.offset_ns;
  cal.offset_observable = rest.clock_observed;
  cal.body_from_camera = bc;
  cal.bias.head<3>() = rest.gyro;
  const Vector3 gravity = -config.gravity_magnitude * rest.acceleration.normalized();
  // Only the component of accelerometer bias along the measured vertical
  // is observable here. Leave horizontal bias refinement to the VI window.
  cal.bias.tail<3>() = rest.acceleration + gravity;
  const auto integrate = *config.online_vislam == PreintegrationMethod::kTangent
                             ? TangentPreintegrate : Preintegrate;
  Vector3 p = Vector3::Zero(), v = Vector3::Zero(), origin;
  Matrix3 attitude = Matrix3::Identity(), map_from_rest;
  auto t = rest.end_ns;
  double xy = 0, xx = 0, yy = 0, early_xy = 0, early_xx = 0;
  double max_angle = 0;
  for (size_t i = 0; i < poses.size(); ++i) {
    const auto next = poses[i].timestamp + rest.offset_ns;
    if (next <= t) return {};
    const auto d = integrate(imu.Between(t, next), imu.noise(), cal.bias);
    p += v * d.dt + .5 * gravity * d.dt * d.dt + attitude * d.position;
    v += gravity * d.dt + attitude * d.velocity;
    attitude = attitude * d.rotation.toRotationMatrix();
    t = next;
    const Matrix3 visual = poses[i].pose.rotation.transpose() * bc.rotation.transpose();
    const Vector3 camera = p + attitude * bc.translation;
    if (!i) {
      origin = camera;
      map_from_rest = visual * attitude.transpose();
      cal.gravity_local = map_from_rest * gravity;
      cal.initial_velocity = map_from_rest * v;
      continue;
    }
    const Vector3 x = poses[i].pose.Center() - poses.front().pose.Center();
    const Vector3 y = map_from_rest * (camera - origin);
    xx += x.squaredNorm();
    xy += x.dot(y);
    yy += y.squaredNorm();
    if (i <= poses.size() / 2) {
      early_xx = xx;
      early_xy = xy;
    }
    max_angle = std::max(max_angle,
        Eigen::AngleAxisd(visual.transpose() * map_from_rest * attitude).angle());
  }
  if (!(xx > 1e-10 && early_xx > 1e-10)) return {};
  cal.scale = xy / xx;
  const double rms = std::sqrt(std::max(0., yy - xy * cal.scale) / (poses.size() - 1));
  const double baseline = std::sqrt(yy / (poses.size() - 1));
  const double required = std::max(.12, 6. * rms);
  fit = {cal.scale, rms, baseline, required, cal.gravity_local.norm(),
         cal.bias.tail<3>().norm(), 1};
  // Reject a visual collapse, a wrong translation sign and inconsistent
  // halves even when the IMU alone predicted a large displacement.
  cal.scale_observable = std::isfinite(cal.scale) && cal.scale > 0 &&
      baseline > required && max_angle < .10 &&
      std::abs(early_xy / early_xx / cal.scale - 1.) < .18;
  return cal;
}

}  // namespace keyframe::inertial
