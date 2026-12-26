#include "vislam_gnss.h"

#include <ceres/ceres.h>
#include <ceres/normal_prior.h>
#include <ceres/rotation.h>

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bitset>
#include <cmath>

#include "gnss_observations.h"
#include "tiger_vslam/ceres_manifold_compat.h"

namespace keyframe::inertial {
namespace {
template <typename T>
using Vec = Eigen::Matrix<T, 3, 1>;

double Heading(const Matrix3& rotation) {
  return std::atan2(rotation(1, 0) - rotation(0, 1),
                    rotation(0, 0) + rotation(1, 1));
}
template <typename T>
Vec<T> Rotate(const T* yaw, const Matrix3& base, const Vec<T>& v) {
  using std::cos;
  using std::sin;
  const Vec<T> b = base.cast<T>() * v;
  const T c = cos(*yaw), s = sin(*yaw);
  return {c * b[0] - s * b[1], s * b[0] + c * b[1], b[2]};
}

// The translation parameter is the ENU image of a fixed local pivot close
// to the live poses. This avoids yaw derivatives proportional to trip length.
struct Antenna {
  Vector3 pivot, nominal;
  Matrix3 base, projector;
  double u, dt;

  template <typename T>
  Vec<T> Lever(const T* a, const T* b, const Vec<T>& arm,
               Vec<T>* omega_arm) const {
    // Short-arc SO(3) interpolation, also differentiable at zero turn.
    T qa[4], qb[4], q[4], axis[3];
    ceres::AngleAxisToQuaternion(a, qa);
    ceres::AngleAxisToQuaternion(b, qb);
    for (int j = 1; j < 4; ++j) qa[j] *= T(-1.);
    ceres::QuaternionProduct(qa, qb, q);
    ceres::QuaternionToAngleAxis(q, axis);
    const Vec<T> fraction = T(u) * Eigen::Map<const Vec<T>>(axis);
    Vec<T> rotated, lever;
    ceres::AngleAxisRotatePoint(fraction.data(), arm.data(), rotated.data());
    ceres::AngleAxisRotatePoint(a, rotated.data(), lever.data());
    if (omega_arm) {
      // R(u) = R_a Exp(u log(R_a^T R_b)). Use dR(u)/dt at exactly the
      // same receiver epoch for Doppler and the incoming velocity prior.
      const Vec<T> local =
          Eigen::Map<const Vec<T>>(axis).cross(rotated) / T(dt);
      ceres::AngleAxisRotatePoint(a, local.data(), omega_arm->data());
    }
    return lever;
  }

  template <typename T>
  Vec<T> Position(const T* a, const T* b, const T* translation, const T* yaw,
                  const T* delta, Vec<T>* omega_arm = nullptr) const {
    const Vec<T> arm = nominal.cast<T>() +
                       projector.cast<T>() * Eigen::Map<const Vec<T>>(delta);
    const Vec<T> lever = Lever(a, b, arm, omega_arm);
    const Vec<T> point = T(1. - u) * Eigen::Map<const Vec<T>>(a + 3) +
                         T(u) * Eigen::Map<const Vec<T>>(b + 3) + lever -
                         pivot.cast<T>();
    return Eigen::Map<const Vec<T>>(translation) + Rotate(yaw, base, point);
  }
};

struct FixCost {
  Antenna antenna;
  Vector3 fix, sigma;
  template <typename T>
  bool operator()(const T* a, const T* b, const T* t, const T* yaw,
                  const T* delta, T* out) const {
    const Vec<T> p = antenna.Position(a, b, t, yaw, delta);
    for (int j = 0; j < 3; ++j) out[j] = (p[j] - T(fix[j])) / T(sigma[j]);
    return true;
  }
};

double Value(double x) { return x; }
template <int N>
double Value(const ceres::Jet<double, N>& x) {
  return x.a;
}

struct SatelliteCost {
  Antenna antenna;
  const GnssSignal* satellite;
  Vector3 center;
  Matrix3 lift;
  double weight;
  template <typename T>
  bool operator()(const T* a, const T* va, const T* b, const T* vb, const T* t,
                  const T* yaw, const T* delta, const T* clock,
                  const T* velocity_delta, T* out) const {
    Vec<T> omega_arm;
    const Vec<T> enu = antenna.Position(a, b, t, yaw, delta, &omega_arm);
    const Vec<T> speed = T(1. - antenna.u) * Eigen::Map<const Vec<T>>(va) +
                         T(antenna.u) * Eigen::Map<const Vec<T>>(vb) +
                         omega_arm;
    const Vec<T> p = center.cast<T>() + lift.cast<T>() * enu;
    const Vec<T> v =
        lift.cast<T>() * (Rotate(yaw, antenna.base, speed) +
                          Eigen::Map<const Vec<T>>(velocity_delta));
    const Vector3 xyz(Value(p.x()), Value(p.y()), Value(p.z()));
    const Vector3 vel(Value(v.x()), Value(v.y()), Value(v.z()));
    // Evaluate the same Earth-rotation and satellite clock model as the
    // global graph. Lift its exact derivatives into the kinematic jets.
    const auto& s = *satellite;
    const auto m = gnss::Model(s, xyz, vel);
    T code = T(m.range) + clock[gnss::System(s)];
    T rate = T(m.rate) + clock[4];
    for (int j = 0; j < 3; ++j) {
      code += T(m.range_dp[j]) * (p[j] - T(xyz[j]));
      rate += T(m.rate_dp[j]) * (p[j] - T(xyz[j])) +
              T(m.rate_dv[j]) * (v[j] - T(vel[j]));
    }
    out[0] = T(weight / std::max(.3, s.sigma_range_m)) * code;
    out[1] = T(weight / std::max(.03, s.sigma_rate_mps)) * rate;
    return true;
  }
};

// The unknown at each epoch is the image of the same local pivot in ENU.
// Subtracting adjacent images cancels the VI increment exactly. Only its
// drift remains, so pixels and preintegrations are not counted a second time.
struct IncrementCost {
  double sigma, weight;
  template <typename T>
  bool operator()(const T* a, const T* b, T* out) const {
    for (int j = 0; j < 3; ++j) out[j] = (b[j] - a[j]) / T(sigma);
    return true;
  }
  template <typename T>
  bool operator()(const T* a, const T* b, const T* va, const T* vb,
                  T* out) const {
    for (int j = 0; j < 3; ++j)
      out[j] = (b[j] - a[j] - T(weight) * (va[j] + vb[j])) / T(sigma);
    return true;
  }
};

struct ClockCost {
  int system;
  double dt;
  template <typename T>
  bool operator()(const T* left, const T* right, T* out) const {
    *out = right[system] - left[system];
    if (system < 4) *out -= T(.5 * dt) * (left[4] + right[4]);
    *out /= T(.5 * std::sqrt(dt));
    return true;
  }
};

// Square-root prior at the first *body* endpoint of the live receiver
// interval. Its raw velocity belongs to the antenna. The earlier GNSS epochs
// and the live ones partition the receiver graph, even after VI keyframe cuts.
struct ReceiverPrior {
  Antenna antenna;
  double yaw_offset;
  bool raw, estimate_arm;
  Eigen::MatrixXd root;
  Eigen::VectorXd offset, anchor;

  template <typename T>
  bool operator()(T const* const* x, T* out) const {
    const T* a = x[0];
    const T* b = x[1];
    const T* t = x[2];
    const T* yaw = x[3];
    const T* delta = x[4];
    const Vec<T> p = T(1. - antenna.u) * Eigen::Map<const Vec<T>>(a + 3) +
                     T(antenna.u) * Eigen::Map<const Vec<T>>(b + 3) -
                     antenna.pivot.cast<T>();
    const Vec<T> body =
        Eigen::Map<const Vec<T>>(t) + Rotate(yaw, antenna.base, p);
    const Vec<T> arm =
        antenna.nominal.cast<T>() +
        antenna.projector.cast<T>() * Eigen::Map<const Vec<T>>(delta);
    T d[15];
    for (int j = 0; j < 3; ++j) d[j] = body[j];
    d[3] = *yaw + T(yaw_offset);
    if (raw) {
      Vec<T> omega_arm;
      antenna.Lever(a, b, arm, &omega_arm);
      const Vec<T> v = T(1. - antenna.u) * Eigen::Map<const Vec<T>>(x[5]) +
                       T(antenna.u) * Eigen::Map<const Vec<T>>(x[6]) +
                       omega_arm;
      const Vec<T> speed =
          Rotate(yaw, antenna.base, v) + Eigen::Map<const Vec<T>>(x[8]);
      for (int j = 0; j < 3; ++j) d[j + 4] = speed[j];
      for (int j = 0; j < 5; ++j) d[j + 7] = x[7][j];
    }
    if (estimate_arm)
      for (int j = 0; j < 3; ++j) d[(raw ? 12 : 4) + j] = arm[j];
    for (int j = 0; j < anchor.size(); ++j) d[j] -= T(anchor[j]);
    for (int i = 0; i < root.rows(); ++i) {
      out[i] = T(offset[i]);
      for (int j = 0; j < root.cols(); ++j) out[i] += T(root(i, j)) * d[j];
    }
    return true;
  }

  bool Factor(const GnssJointPrior& prior) {
    const int n = (raw ? 12 : 4) + (estimate_arm ? 3 : 0);
    if (prior.anchor.size() != n || prior.gradient.size() != n ||
        prior.information.rows() != n || prior.information.cols() != n)
      return false;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(
        prior.information);
    if (eigen.info() != Eigen::Success) return false;
    anchor = prior.anchor;
    root = eigen.eigenvectors().transpose();
    offset = root * prior.gradient;
    for (int i = 0; i < n; ++i) {
      const double lambda = eigen.eigenvalues()[i];
      if (lambda < 1.e-7) {
        // An absent constellation contributes no artificial clock precision.
        root.row(i).setZero();
        offset[i] = 0.;
      } else {
        root.row(i) *= std::sqrt(lambda);
        offset[i] /= std::sqrt(lambda);
      }
    }
    return anchor.allFinite() && root.allFinite() && offset.allFinite() &&
           root.leftCols(3).squaredNorm() > 1.e-8;
  }
};
}  // namespace

int GnssWindow::Attach(VislamWindow& window) const {
  const auto& seed = receiver_.seed;
  const auto& settings = receiver_.settings;
  if (times_.size() < 2 || times_.size() != window.frames.size() ||
      seed.timestamp_ns > times_.back() ||
      seed.last_gnss_ns > seed.timestamp_ns || receiver_.epochs.empty() ||
      settings.mode == GnssMode::kOff || !seed.origin_geodetic.allFinite() ||
      !seed.enu_from_body.rotation.allFinite() ||
      !seed.enu_from_body.translation.allFinite() ||
      !seed.calibration.body_to_antenna_m.allFinite() ||
      !receiver_.arm_projector.allFinite())
    return 0;
  const bool raw = settings.mode == GnssMode::kRaw;
  const size_t first = raw ? window.PoseOnlyCount() : 0;
  if (first + 1 >= times_.size()) return 0;
  int added = 0;
  for (const auto& epoch : receiver_.epochs) {
    const auto& m = epoch.measurement;
    const auto t = m.timestamp_ns;
    if (t < times_[first] || t > seed.last_gnss_ns ||
        (window.gnss && t <= window.gnss->through_ns))
      continue;
    const size_t right =
        std::lower_bound(times_.begin() + first + 1, times_.end(), t) -
        times_.begin();
    if (right >= times_.size()) continue;
    const size_t left = right - 1;
    const double dt = (times_[right] - times_[left]) * 1.e-9;
    if (!(dt > 0.) || dt > settings.max_bracket_s) continue;
    const double u = (t - times_[left]) * 1.e-9 / dt;
    std::bitset<4> seen;
    int64_t previous = -1;
    if (raw) {
      if (!epoch.clock_m.allFinite() || !std::isfinite(epoch.drift_mps))
        continue;
      for (const auto& sat : m.satellites) {
        if (!gnss::Valid(sat)) {
          seen.reset();
          break;
        }
        seen.set(gnss::System(sat));
      }
      if (seen.none()) continue;
      if (window.gnss && !window.gnss->clocks.empty() && !epoch.clock_reset) {
        const auto& last = *window.gnss->clocks.rbegin();
        if (t > last.first && t - last.first <= 5000000000LL &&
            (seen & last.second.systems).any())
          previous = last.first;
      }
      if (previous < 0 && m.satellites.size() < 3 + seen.count()) continue;
    } else if (!m.fix || m.fix->status < 0 || !m.fix->geodetic.allFinite() ||
               !m.fix->sigma_enu_m.allFinite() ||
               !(m.fix->sigma_enu_m.minCoeff() > 0.) ||
               m.fix->sigma_enu_m.head<2>().maxCoeff() >
                   settings.max_horizontal_sigma_m) {
      continue;
    }
    if (!window.gnss) {
      // Bootstrap the frame transform from the last accepted publication.
      // It is an initial guess only. Never copy a GNSS graph posterior
      // into the VI QR: the same epochs are still nonlinear below.
      const auto anchor =
          std::lower_bound(times_.begin(), times_.end(), seed.timestamp_ns);
      if (anchor == times_.end() || *anchor != seed.timestamp_ns) return 0;
      const auto& s = window.frames[anchor - times_.begin()].state;
      auto& g = window.gnss.emplace();
      g.pivot = s.Position();
      g.origin_ecef = GnssEcef(seed.origin_geodetic);
      g.enu_from_ecef = GnssEnuFromEcef(seed.origin_geodetic);
      g.base.setIdentity();
      if (settings.gravity_down) g.base.diagonal() << 1., -1., -1.;
      g.x.head<3>() = seed.enu_from_body.translation;
      g.x[3] = Heading(seed.enu_from_body.rotation * s.Rotation().transpose() *
                       g.base.transpose());
      g.estimate_arm = settings.estimate_lever_arm;
      g.surveyed_arm = settings.body_to_antenna_m;
      g.arm_sigma = settings.lever_arm_prior_sigma_m;
      g.x.tail<3>() =
          g.estimate_arm ? seed.calibration.body_to_antenna_m : g.surveyed_arm;
    }
    auto& g = *window.gnss;
    if (g.estimate_arm) g.arm_projector = receiver_.arm_projector;
    const auto& a = window.frames[left];
    const auto& b = window.frames[right];
    const Vector3 point =
        (1. - u) * a.state.Position() + u * b.state.Position();
    if ((point - g.pivot).head<2>().norm() >= settings.min_baseline_m)
      g.yaw_active = true;
    auto& obs = g.rows.emplace_back();
    obs.left = a.id;
    obs.right = b.id;
    obs.fraction = u;
    obs.dt = dt;
    obs.epoch = std::make_shared<const GnssEpoch>(m);
    if (raw) {
      obs.clock_ns = t;
      auto& clock = g.clocks[t];
      clock.x << epoch.clock_m, epoch.drift_mps;
      clock.systems = seen;
      clock.previous = previous;
    }
    g.through_ns = t;
    ++added;
  }
  return added;
}

bool GnssWindow::HeadingObservable(const VislamWindow& window) {
  if (!window.gnss || !window.gnss->yaw_active) return false;
  const auto& g = *window.gnss;
  if (g.rows.size() < 2 || (!g.retired && g.rows.size() < 3)) return false;
  const size_t first = window.PoseOnlyCount();
  if (first >= window.frames.size()) return false;
  double speed = 0.;
  for (size_t i = first; i < window.frames.size(); ++i)
    speed += window.frames[i].state.Velocity().head<2>().norm();
  if (speed < .3 * (window.frames.size() - first)) return false;
  // Weak epochs can update a range or an oscillator through the prior
  // without providing independent horizontal heading information.
  for (const auto& row : g.rows)
    if (row.clock_ns >= 0 && row.epoch->satellites.size() <
                                 3 + g.clocks.at(row.clock_ns).systems.count())
      return false;
  return true;
}

bool GnssWindow::AddLive(ceres::Problem& problem,
                         ceres::ParameterBlockOrdering& order,
                         VislamWindow& window, bool latest_only) {
  auto& g = *window.gnss;
  const int group = 2 + 2 * window.frames.size();
  const auto add = [&](double* x, int size, bool active) {
    problem.AddParameterBlock(x, size);
    order.AddElementToGroup(x, group);
    if (!active || latest_only) problem.SetParameterBlockConstant(x);
  };
  double* t = g.x.data();
  double* yaw = t + 3;
  double* arm = t + 4;
  add(t, 3, true);
  add(yaw, 1, HeadingObservable(window));
  // Past turns can make an arm observable in the receiver graph while
  // this window is travelling straight. Do not let longitudinal scale
  // error masquerade as a change in the physical antenna mount.
  const Matrix3 first = window.frames.front().state.Rotation();
  const bool turning = std::any_of(
      window.frames.begin(), window.frames.end(), [&](const WindowFrame& f) {
        return Eigen::AngleAxisd(first.transpose() * f.state.Rotation())
                   .angle() > .08;
      });
  add(arm, 3,
      g.estimate_arm && !g.arm_projector.isZero() && turning &&
          g.rows.size() >= 2);
  if (g.estimate_arm) {
    const double limit = std::sqrt(3.) * g.arm_sigma;
    for (int j = 0; j < 3; ++j) {
      problem.SetParameterLowerBound(
          arm, j, std::max(arm[j] - .01, g.surveyed_arm[j] - limit));
      problem.SetParameterUpperBound(
          arm, j, std::min(arm[j] + .01, g.surveyed_arm[j] + limit));
    }
    // The permanent survey row is never selected for marginalization.
    problem.AddResidualBlock(
        new ceres::NormalPrior(Matrix3::Identity() / g.arm_sigma,
                               g.surveyed_arm),
        nullptr, arm);
  }
  const Vector3 fixed = (Matrix3::Identity() - g.arm_projector) * g.x.tail<3>();
  if (!g.clocks.empty()) add(g.zero_velocity.data(), 3, false);
  for (auto& [stamp, clock] : g.clocks) {
    add(clock.x.data(), 5, true);
    auto previous = g.clocks.find(clock.previous);
    // When either endpoint retires the link enters QR. An interior
    // removal must not synthesize another link across that cut.
    if (previous == g.clocks.end()) continue;
    const double dt = (stamp - clock.previous) * 1.e-9;
    const auto common = clock.systems & previous->second.systems;
    for (int k = 0; k < 5; ++k) {
      if (k < 4 && !common[k]) continue;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<ClockCost, 1, 5, 5>(
              new ClockCost{k, dt}),
          new ceres::HuberLoss(3.), previous->second.x.data(), clock.x.data());
    }
  }
  for (auto& row : g.rows) {
    const auto pose = [&](int id) -> double* {
      for (auto& frame : window.frames)
        if (frame.id == id) return frame.state.pose.data();
      return nullptr;
    };
    auto* a = pose(row.left);
    auto* b = pose(row.right);
    if (!a || !b || a == b) return false;
    const Antenna antenna{g.pivot,         fixed,        g.base,
                          g.arm_projector, row.fraction, row.dt};
    if (row.clock_ns < 0) {
      const auto& fix = *row.epoch->fix;
      const Vector3 point =
          g.enu_from_ecef * (GnssEcef(fix.geodetic) - g.origin_ecef);
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<FixCost, 3, 6, 6, 3, 1, 3>(
              new FixCost{antenna, point, fix.sigma_enu_m.cwiseMax(.05)}),
          new ceres::HuberLoss(2.5), a, b, t, yaw, arm);
      continue;
    }
    if (!problem.HasParameterBlock(a + 6) || !problem.HasParameterBlock(b + 6))
      return false;
    // Project Doppler directly onto the two live velocities.
    auto& clock = g.clocks.at(row.clock_ns);
    const Vector3 p =
        g.origin_ecef + g.enu_from_ecef.transpose() * g.x.head<3>();
    for (const auto& sat : row.epoch->satellites) {
      const double elevation =
          g.enu_from_ecef.row(2).dot((sat.position_m - p).normalized());
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<SatelliteCost, 2, 6, 9, 6, 9, 3, 1, 3,
                                          5, 3>(new SatelliteCost{
              antenna, &sat, g.origin_ecef, g.enu_from_ecef.transpose(),
              std::clamp(elevation, .25, 1.)}),
          new ceres::HuberLoss(2.5), a, a + 6, b, b + 6, t, yaw, arm,
          clock.x.data(), g.zero_velocity.data());
    }
  }
  return true;
}

bool GnssWindow::AddFactors(ceres::Problem& problem,
                            ceres::ParameterBlockOrdering& order,
                            VislamWindow& window) {
  const auto& seed = receiver_.seed;
  const auto& settings = receiver_.settings;
  const auto& arm = seed.calibration.body_to_antenna_m;
  const bool raw = settings.mode == GnssMode::kRaw;
  const Vector3 center = GnssEcef(seed.origin_geodetic);
  const Matrix3 enu = GnssEnuFromEcef(seed.origin_geodetic);
  const auto& prior = observations_.front().epoch->incoming;
  const int group = 2 + 2 * window.frames.size();
  const auto add = [&](double* x, int size) {
    problem.AddParameterBlock(x, size);
    order.AddElementToGroup(x, group);
  };
  add(&yaw_, 1);
  add(arm_delta_.data(), 3);
  if (!yaw_active_) problem.SetParameterBlockConstant(&yaw_);
  if (!settings.estimate_lever_arm ||
      !seed.calibration.lever_arm_observable_rank) {
    problem.SetParameterBlockConstant(arm_delta_.data());
  } else {
    // The incoming cut excludes the permanent survey prior.
    problem.AddResidualBlock(
        new ceres::NormalPrior(
            Matrix3::Identity() / settings.lever_arm_prior_sigma_m,
            receiver_.arm_projector * (settings.body_to_antenna_m - arm)),
        nullptr, arm_delta_.data());
  }
  Observation* previous = nullptr;
  Vector3 last_local = Vector3::Zero();
  std::bitset<4> previous_visible;
  for (auto& obs : observations_) {
    const auto& epoch = obs.epoch->measurement;
    const size_t i = obs.right;
    const double dt = (times_[i] - times_[i - 1]) * 1.e-9;
    const double u = (epoch.timestamp_ns - times_[i - 1]) * 1.e-9 / dt;
    const Antenna antenna{pivot_, arm, base_, receiver_.arm_projector, u, dt};
    auto* a = window.frames[i - 1].state.pose.data();
    auto* b = window.frames[i].state.pose.data();
    const Vector3 local = (1. - u) * window.frames[i - 1].state.Position() +
                          u * window.frames[i].state.Position();
    auto* t = obs.translation.data();
    add(t, 3);
    if (raw) {
      add(obs.clock.data(), 5);
      add(obs.velocity_delta.data(), 3);
      const Vector3 speed = (1. - u) * window.frames[i - 1].state.Velocity() +
                            u * window.frames[i].state.Velocity();
      problem.AddResidualBlock(
          new ceres::NormalPrior(
              Matrix3::Identity() / gnss::VelocitySigma(speed.norm()),
              Vector3::Zero()),
          new ceres::HuberLoss(3.), obs.velocity_delta.data());
    }
    const double span =
        previous
            ? (epoch.timestamp_ns - previous->epoch->measurement.timestamp_ns) *
                  1.e-9
            : 0.;
    if (previous) {
      if (span <= 0.) return false;
      const double sigma =
          gnss::IncrementSigma(span, (local - last_local).norm());
      if (raw) {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<IncrementCost, 3, 3, 3, 3, 3>(
                new IncrementCost{sigma, gnss::VelocityWeight(span)}),
            new ceres::HuberLoss(3.), previous->translation.data(), t,
            previous->velocity_delta.data(), obs.velocity_delta.data());
      } else {
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<IncrementCost, 3, 3, 3>(
                new IncrementCost{sigma, 0.}),
            new ceres::HuberLoss(3.), previous->translation.data(), t);
      }
    }
    last_local = local;
    if (&obs == &observations_.front() && prior) {
      auto row = std::make_unique<ReceiverPrior>();
      row->antenna = antenna;
      row->yaw_offset = seed.calibration.yaw_enu_local_rad - yaw_;
      row->raw = raw;
      row->estimate_arm = settings.estimate_lever_arm;
      if (!row->Factor(*prior)) return false;
      auto* cost =
          new ceres::DynamicAutoDiffCostFunction<ReceiverPrior>(row.release());
      std::vector<double*> params{a, b, t, &yaw_, arm_delta_.data()};
      for (int size : {6, 6, 3, 1, 3}) cost->AddParameterBlock(size);
      if (raw) {
        for (int size : {9, 9, 5, 3}) cost->AddParameterBlock(size);
        params.insert(params.end(), {a + 6, b + 6, obs.clock.data(),
                                     obs.velocity_delta.data()});
      }
      cost->SetNumResiduals(static_cast<int>(prior->anchor.size()));
      problem.AddResidualBlock(cost, nullptr, params);
    }
    if (!raw) {
      if (!epoch.fix) return false;
      const auto& fix = *epoch.fix;
      const Vector3 point = enu * (GnssEcef(fix.geodetic) - center);
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<FixCost, 3, 6, 6, 3, 1, 3>(
              new FixCost{antenna, point, fix.sigma_enu_m.cwiseMax(.05)}),
          new ceres::HuberLoss(2.5), a, b, t, &yaw_, arm_delta_.data());
      previous = &obs;
      continue;
    }
    std::bitset<4> visible;
    const Vector3 receiver = center + enu.transpose() * obs.translation;
    for (const auto& s : epoch.satellites) {
      const int system = gnss::System(s);
      if (system < 0) return false;
      visible.set(system);
      const double elevation =
          enu.row(2).dot((s.position_m - receiver).normalized());
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<SatelliteCost, 2, 6, 9, 6, 9, 3, 1, 3,
                                          5, 3>(
              new SatelliteCost{antenna, &s, center, enu.transpose(),
                                std::clamp(elevation, .25, 1.)}),
          new ceres::HuberLoss(2.5), a, a + 6, b, b + 6, t, &yaw_,
          arm_delta_.data(), obs.clock.data(), obs.velocity_delta.data());
      ++satellites_;
    }
    if (visible.none()) return false;
    std::vector<int> absent;
    for (int j = 0; j < 4; ++j)
      if (!visible[j]) absent.push_back(j);
    if (!absent.empty())
      ceres_compat::SetManifold(problem, obs.clock.data(), ceres_compat::Subset(5, absent));
    if (previous && !obs.epoch->clock_reset && span <= 5.) {
      for (int k = 0; k < 5; ++k) {
        if (k < 4 && (!visible[k] || !previous_visible[k])) continue;
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<ClockCost, 1, 5, 5>(
                new ClockCost{k, span}),
            new ceres::HuberLoss(3.), previous->clock.data(), obs.clock.data());
      }
    }
    previous = &obs;
    previous_visible = visible;
  }
  return true;
}

bool GnssWindow::Optimize(VislamWindow& window, WindowGeometry& geometry,
                          const ImuNoise& noise, PreintegrationMethod method,
                          const Matrix3& gyro_response, GnssJointFit& result) {
  const auto& seed = receiver_.seed;
  const auto& settings = receiver_.settings;
  const size_t n = times_.size();
  result.status = "window_time";
  if (n < 3 || n != window.frames.size() ||
      times_.back() != seed.timestamp_ns ||
      seed.last_gnss_ns > seed.timestamp_ns || receiver_.epochs.empty() ||
      receiver_.epochs.back().measurement.timestamp_ns != seed.last_gnss_ns ||
      settings.mode == GnssMode::kOff || !observations_.empty())
    return false;
  for (size_t j = 1; j < n; ++j)
    if (times_[j] <= times_[j - 1]) return false;
  const bool raw = settings.mode == GnssMode::kRaw;
  const size_t first = raw ? window.PoseOnlyCount() : 0;
  if (first + 1 >= n) return false;
  for (const auto& epoch : receiver_.epochs) {
    const auto t = epoch.measurement.timestamp_ns;
    if (t < times_[first] || t > times_.back()) continue;
    const auto hi =
        std::lower_bound(times_.begin() + first + 1, times_.end(), t);
    const size_t i = hi - times_.begin();
    if ((times_[i] - times_[i - 1]) * 1.e-9 > settings.max_bracket_s) {
      // Keep a contiguous suffix. The incoming prior on the next bracket
      // summarizes all older receiver epochs, including this gap.
      observations_.clear();
      continue;
    }
    auto& obs = observations_.emplace_back();
    obs.epoch = &epoch;
    obs.right = i;
    obs.clock << epoch.clock_m, epoch.drift_mps;
    obs.translation = seed.enu_from_body.translation;
  }
  result.status = "insufficient_brackets";
  if (observations_.empty() ||
      observations_.back().epoch->measurement.timestamp_ns != seed.last_gnss_ns)
    return false;
  result.incoming_prior = observations_.front().epoch->incoming.has_value();
  // A slow receiver may only contribute one new epoch between VI cuts.
  // Alignment still requires the navigator's independent baseline test.
  if (!result.incoming_prior && observations_.size() < 3) return false;
  const State initial = window.frames.back().state;
  pivot_ = initial.Position();
  if (settings.gravity_down) base_.diagonal() << 1., -1., -1.;
  yaw_ = Heading(seed.enu_from_body.rotation * initial.Rotation().transpose() *
                 base_.transpose());
  const double initial_yaw = yaw_;
  const auto position_at = [&](const Observation& obs) -> Vector3 {
    const auto i = obs.right;
    const double u =
        double(obs.epoch->measurement.timestamp_ns - times_[i - 1]) /
        double(times_[i] - times_[i - 1]);
    return (1. - u) * window.frames[i - 1].state.Position() +
           u * window.frames[i].state.Position();
  };
  const Vector3 displacement =
      position_at(observations_.back()) - position_at(observations_.front());
  yaw_active_ = displacement.head<2>().norm() >= settings.min_baseline_m;
  if (raw) {
    result.status = "insufficient_satellites";
    size_t complete = 0;
    for (const auto& obs : observations_) {
      const auto& satellites = obs.epoch->measurement.satellites;
      std::bitset<4> systems;
      for (const auto& s : satellites) {
        const int system = gnss::System(s);
        if (system < 0) return false;
        systems.set(system);
      }
      // Count a code solution only if the observations cover position
      // and a separate nuisance clock for each visible constellation.
      complete += satellites.size() >= 3 + systems.count();
    }
    if (complete < (result.incoming_prior ? 1u : 2u)) return false;
  }
  geometry.relative = nullptr;
  geometry.gnss = this;
  result.status = "vi_solver";
  // Live VI geometry has already converged in the same exposure. Two steps
  // suffice for its conditional update, without a second pixel polish.
  const int iterations = geometry.tracks.empty() ? 4 : 2;
  const bool solved = window.Solve(noise, method, &geometry, iterations, 0., {},
                                   WindowUpdate::kJoint, 1, gyro_response);
  geometry.gnss = nullptr;
  if (!solved) return false;
  const auto& latest = window.frames.back().state;
  const Matrix3 r =
      Eigen::AngleAxisd(yaw_, Vector3::UnitZ()).toRotationMatrix() * base_;
  const Vector3 offset = latest.Position() - pivot_;
  const auto& last = observations_.back();
  const double latency = (seed.timestamp_ns - seed.last_gnss_ns) * 1.e-9;
  const Vector3 position =
      last.translation + r * offset + latency * last.velocity_delta;
  const Vector3 arm =
      seed.calibration.body_to_antenna_m + receiver_.arm_projector * arm_delta_;
  result.status = "innovation";
  // A bad receiver epoch or weak global geometry must not corrupt the
  // independently accepted VI result. The normal global graph is available.
  if (!position.allFinite() || !r.allFinite() || !arm.allFinite() ||
      !last.velocity_delta.allFinite() || !last.clock.allFinite() ||
      (position - seed.enu_from_body.translation).norm() > 3. ||
      std::abs(yaw_ - initial_yaw) > .12 || offset.norm() > 1. ||
      (arm - settings.body_to_antenna_m).norm() >
          3. * settings.lever_arm_prior_sigma_m ||
      (latest.Velocity() - initial.Velocity()).norm() > 2. ||
      Eigen::AngleAxisd(latest.Rotation() * initial.Rotation().transpose())
              .angle() > .08)
    return false;
  result.enu_from_body = {r * latest.Rotation(), position};
  result.status = "accepted";
  result.body_to_antenna_m = arm;
  result.velocity = r * latest.Velocity() + last.velocity_delta;
  result.gyro_bias = latest.BiasValues().head<3>();
  result.accel_bias = latest.BiasValues().tail<3>();
  result.body_from_camera = geometry.body_from_camera;
  if (window.rig) result.camera_imu_offset_ns = window.rig->OffsetNs();
  result.epochs = static_cast<int>(observations_.size());
  result.satellites = satellites_;
  result.yaw_active = yaw_active_;
  result.clock_m = observations_.back().clock.head<4>();
  result.drift_mps = observations_.back().clock[4];
  result.points = result.pixels = 0;
  for (const auto& track : geometry.tracks) {
    if (track.observations.empty()) continue;
    result.pixels += static_cast<int>(track.observations.size());
    if (!track.fixed) ++result.points;
  }
  return true;
}
}  // namespace keyframe::inertial
