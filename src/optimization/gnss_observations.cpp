#include "gnss_observations.h"

#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace keyframe {
namespace {
constexpr double a = 6378137.;
constexpr double f = 1. / 298.257223563;
constexpr double e2 = f * (2. - f);
double Radius(double lat) {
  return a / std::sqrt(1. - e2 * std::sin(lat) * std::sin(lat));
}
}  // namespace

Vector3 GnssEcef(const Vector3& lla) {
  if (!lla.allFinite() || std::abs(lla[0]) > 90. || std::abs(lla[1]) > 180.)
    throw std::invalid_argument("Invalid WGS84 coordinate");
  const double lat = gnss::deg * lla[0], lon = gnss::deg * lla[1],
               n = Radius(lat);
  const double r = (n + lla[2]) * std::cos(lat);
  return {r * std::cos(lon), r * std::sin(lon),
          (n * (1. - e2) + lla[2]) * std::sin(lat)};
}

Vector3 GnssGeodetic(const Vector3& p) {
  if (!p.allFinite() || p.norm() < 1.)
    throw std::invalid_argument("Invalid receiver ECEF coordinate");
  const double r = std::hypot(p.x(), p.y());
  if (r < 1.e-8)
    return {std::copysign(90., p.z()), 0., std::abs(p.z()) - a * (1. - f)};
  double lat = std::atan2(p.z(), r * (1. - e2));
  for (int i = 0; i < 7; ++i)
    lat = std::atan2(p.z() + e2 * Radius(lat) * std::sin(lat), r);
  const double h = r * std::cos(lat) + p.z() * std::sin(lat) -
                   a * std::sqrt(1. - e2 * std::sin(lat) * std::sin(lat));
  return {lat / gnss::deg, std::atan2(p.y(), p.x()) / gnss::deg, h};
}

Matrix3 GnssEnuFromEcef(const Vector3& lla) {
  const double lat = gnss::deg * lla[0], lon = gnss::deg * lla[1];
  const double x = std::cos(lon), y = std::sin(lon), z = std::sin(lat),
               r = std::cos(lat);
  Matrix3 m;
  m << -y, x, 0., -z * x, -z * y, r, r * x, r * y, z;
  return m;
}

namespace gnss {
int System(const GnssSignal& s) {
  if (s.satellite.size() < 2 || s.satellite.size() > 4 ||
      s.satellite.find_first_not_of("0123456789", 1) != std::string::npos)
    return -1;
  switch (s.satellite.front()) {
    case 'G':
      return 0;
    case 'R':
      return 1;
    case 'E':
      return 2;
    case 'C':
      return 3;
    default:
      return -1;
  }
}

bool Valid(const GnssSignal& s) {
  return System(s) >= 0 && s.position_m.norm() > 1.8e7 &&
         s.position_m.norm() < 5.e7 && s.velocity_mps.norm() < 7000. &&
         std::abs(s.clock_s) < .1 && std::abs(s.clock_drift) < .001 &&
         s.pseudorange_m > 1.e7 && s.pseudorange_m < 6.e7 &&
         std::abs(s.doppler_hz) < 1.e5 && s.carrier_hz > 1.e9 &&
         s.carrier_hz < 2.e9 && s.sigma_range_m > 0. &&
         s.sigma_range_m <= 30. && s.sigma_rate_mps > 0. &&
         s.sigma_rate_mps <= 5. && std::abs(s.code_delay_m) < 300. &&
         s.cn0_dbhz >= 20. && s.cn0_dbhz < 100.;
}

bool AboveMask(const GnssSignal& s, const Vector3& p, const Matrix3& enu) {
  return enu.row(2).dot((s.position_m - p).normalized()) > std::sin(10. * deg);
}

SignalModel Model(const GnssSignal& s, const Vector3& p, const Vector3& v) {
  const Vector3 d = s.position_m - p;
  const double r = d.norm();
  const Vector3 los = d / r, dv = s.velocity_mps - v;
  // Satellite ECEF coordinates refer to transmission. Rotate the range
  // to reception to first order, including its time derivative in Doppler.
  const Vector3 earth =
      (earth_rate / light) * Vector3(-s.position_m.y(), s.position_m.x(), 0.);
  const Vector3 derivative =
      (earth_rate / light) *
      Vector3(-s.velocity_mps.y(), s.velocity_mps.x(), 0.);
  const double range =
      r + earth.dot(p) - light * s.clock_s + s.code_delay_m - s.pseudorange_m;
  const double rate = los.dot(dv) + derivative.dot(p) + earth.dot(v) -
                      light * s.clock_drift +
                      light * s.doppler_hz / s.carrier_hz;
  return {range, rate, earth - los, derivative - (dv - los * los.dot(dv)) / r,
          earth - los};
}

std::optional<Solution> InitializeRaw(
    const std::vector<GnssSignal>& satellites) {
  std::vector<const GnssSignal*> used;
  for (const auto& s : satellites)
    if (Valid(s)) used.push_back(&s);
  // Recompute rank after every exclusion. Each observed constellation
  // needs its own clock bias. Velocity has a shared oscillator drift.
  for (int trial = 0; trial < 5; ++trial) {
    std::array<int, 4> col{-1, -1, -1, -1};
    int n = 3;
    for (const auto* s : used)
      if (col[System(*s)] < 0) col[System(*s)] = n++;
    const int rows = static_cast<int>(used.size());
    if (rows < std::max(n, 5)) return {};
    Eigen::MatrixXd h(rows, n);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n), y(rows);
    bool converged = false;
    for (int iter = 0; iter < 12; ++iter) {
      h.setZero();
      for (int i = 0; i < rows; ++i) {
        const auto& s = *used[i];
        const auto m = Model(s, x.head<3>(), Vector3::Zero());
        const int k = col[System(s)];
        const double w = 1. / std::max(.3, s.sigma_range_m);
        h.row(i).head<3>() = w * m.range_dp.transpose();
        h(i, k) = w;
        y[i] = -w * (m.range + x[k]);
      }
      const auto qr = h.colPivHouseholderQr();
      if (qr.rank() < n) return {};
      const Eigen::VectorXd step = qr.solve(y);
      x += step;
      if (step.norm() < 1.e-4) {
        converged = true;
        break;
      }
    }
    if (!converged || !x.allFinite() || x.head<3>().norm() < 6.e6) return {};
    const Vector3 lla = GnssGeodetic(x.head<3>());
    const Matrix3 enu = GnssEnuFromEcef(lla);
    auto tail = std::remove_if(
        used.begin(), used.end(),
        [&](const GnssSignal* s) { return !AboveMask(*s, x.head<3>(), enu); });
    if (tail != used.end()) {
      used.erase(tail, used.end());
      continue;
    }
    Eigen::Index worst;
    if (y.cwiseAbs().maxCoeff(&worst) > 5.) {
      used.erase(used.begin() + worst);
      continue;
    }
    if (std::abs(lla.z()) > 30000.) return {};
    Solution seed;
    seed.position = x.head<3>();
    for (int k = 0; k < 4; ++k) {
      if (col[k] < 0) continue;
      seed.clock[k] = x[col[k]];
      seed.clock_valid.set(k);
    }
    const Eigen::MatrixXd covariance = (h.transpose() * h).inverse();
    const Matrix3 local =
        enu * covariance.topLeftCorner<3, 3>() * enu.transpose();
    seed.accuracy = std::sqrt(local.diagonal().head<2>().maxCoeff());
    if (!std::isfinite(seed.accuracy) || seed.accuracy > 50.) return {};
    h.resize(rows, 4);
    for (int i = 0; i < rows; ++i) {
      const auto& s = *used[i];
      const double w = 1. / std::max(.03, s.sigma_rate_mps);
      const auto m = Model(s, seed.position, Vector3::Zero());
      h.row(i).head<3>() = w * m.rate_dv.transpose();
      h(i, 3) = w;
      y[i] = -w * m.rate;
    }
    const auto qr = h.colPivHouseholderQr();
    if (qr.rank() != 4) return {};
    const Eigen::Vector4d speed = qr.solve(y);
    if ((h * speed - y).cwiseAbs().maxCoeff(&worst) > 5.) {
      used.erase(used.begin() + worst);
      continue;
    }
    seed.velocity = speed.head<3>();
    seed.drift = speed[3];
    seed.has_velocity = speed.allFinite() && seed.velocity.norm() < 160.;
    if (seed.has_velocity) return seed;
    return {};
  }
  return {};
}
}  // namespace gnss
}  // namespace keyframe
