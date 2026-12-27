#include "vislam_motion_scale.h"

#include <Eigen/QR>
#include <algorithm>
#include <cmath>

#include "tiger_vslam/gnss.h"

namespace keyframe::inertial {
void GnssScaleGate::Pose(int64_t time, CameraPose body) {
  if (!poses_.empty() && time <= poses_.back().first) return;
  while (!poses_.empty() &&
         (time - poses_.front().first > 6000000000LL || poses_.size() >= 256))
    poses_.pop_front();
  poses_.emplace_back(time, std::move(body));
}

std::optional<double> GnssScaleGate::Observe(const GnssJointInput& input,
                                             const Vector3& camera) {
  // Raw receivers constrain velocity directly with Doppler. A position
  // receiver only resolves scale after travelling a meaningful baseline.
  const auto& seed = input.seed;
  const auto& settings = input.settings;
  if (poses_.size() < 2 || settings.mode != GnssMode::kFix || seed.coasting ||
      seed.last_gnss_ns > seed.timestamp_ns ||
      seed.timestamp_ns > poses_.back().first)
    return {};
  const Vector3 origin = GnssEcef(seed.origin_geodetic);
  const Matrix3 enu = GnssEnuFromEcef(seed.origin_geodetic);
  for (const auto& epoch : input.epochs) {
    const auto& m = epoch.measurement;
    const auto time = m.timestamp_ns;
    if (!m.fix || m.fix->status < 0 || time > seed.last_gnss_ns ||
        (!pairs_.empty() && time <= pairs_.back().time) ||
        time < poses_.front().first)
      continue;
    const auto right =
        std::lower_bound(poses_.begin() + 1, poses_.end(), time,
                         [](const auto& f, int64_t t) { return f.first < t; });
    if (right == poses_.end()) continue;
    const auto& left = *(right - 1);
    const double dt = (right->first - left.first) * 1.e-9;
    const double sigma = m.fix->sigma_enu_m.head<2>().maxCoeff();
    if (dt > settings.max_bracket_s ||
        !(sigma > 0. && sigma <= settings.max_horizontal_sigma_m))
      continue;
    const double u = (time - left.first) * 1.e-9 / dt;
    const auto& a = left.second;
    const auto& b = right->second;
    const Matrix3 rotation = Eigen::Quaterniond(a.rotation)
                                 .slerp(u, Eigen::Quaterniond(b.rotation))
                                 .toRotationMatrix();
    const Vector3 position = (1. - u) * a.translation + u * b.translation;
    const Vector3 fix = enu * (GnssEcef(m.fix->geodetic) - origin);
    if (!fix.allFinite()) continue;
    if (!pairs_.empty() && time - pairs_.back().time > 1500000000LL) {
      pairs_.clear();
      candidate_.reset();
    }
    pairs_.push_back({time, {rotation, position}, fix, std::max(.05, sigma)});
  }
  const auto time = seed.last_gnss_ns;
  while (!pairs_.empty() &&
         (pairs_.size() > 48 || time - pairs_.front().time > 6000000000LL))
    pairs_.pop_front();
  if (pairs_.size() < 7 || pairs_.back().time != time ||
      time - pairs_.front().time < 1200000000LL)
    return {};

  // 2-D weighted similarity, with translation and heading as nuisance
  // parameters. Only the optical centre follows the visual scale. Both
  // physical lever arms remain metric, including during turns.
  const Matrix3& r = seed.enu_from_odom.rotation;
  const Vector3 arm = seed.calibration.body_to_antenna_m;
  using XY = Eigen::Vector2d;
  const auto local = [&](const Pair& p) -> XY {
    return (r * p.body.Transform(camera)).head<2>();
  };
  const auto observed = [&](const Pair& p) -> XY {
    return (p.antenna + r * p.body.rotation * (camera - arm)).head<2>();
  };
  XY x = XY::Zero(), y = XY::Zero();
  double weight = 0.;
  for (const auto& p : pairs_) {
    const double w = 1. / (p.sigma * p.sigma);
    weight += w;
    x += w * local(p);
    y += w * observed(p);
  }
  x /= weight;
  y /= weight;
  double xx = 0., dot = 0., cross = 0.;
  for (const auto& p : pairs_) {
    const XY a = (local(p) - x) / p.sigma, b = (observed(p) - y) / p.sigma;
    xx += a.squaredNorm();
    dot += a.dot(b);
    cross += a.x() * b.y() - a.y() * b.x();
  }
  if (xx < 1. || (observed(pairs_.back()) - observed(pairs_.front())).norm() <
                     settings.min_baseline_m)
    return {};
  Eigen::Matrix2d fit;
  fit << dot, -cross, cross, dot;
  fit /= xx;
  ratio_ = std::hypot(dot, cross) / xx;
  sigma_ = 1. / std::sqrt(xx);
  const double heading = std::abs(std::atan2(cross, dot));
  if (!(ratio_ > 0.) || !std::isfinite(ratio_) || heading > M_PI / 3. ||
      std::abs(ratio_ - 1.) <= std::max(.02, 2.5 * sigma_)) {
    candidate_.reset();
    return {};
  }
  for (const auto& p : pairs_) {
    if ((observed(p) - y - fit * (local(p) - x)).norm() > .1 + 3. * p.sigma) {
      candidate_.reset();
      return {};
    }
  }
  const bool recovery = ratio_ <= .55 || ratio_ >= 1.7 || heading > .2;
  if (recovery) {
    // A reset can leave a consistent but badly scaled map. A hard cutoff
    // would keep rejecting every subsequent good fix. Require two disjoint
    // high-SNR baselines, each agreeing with the same scale and heading.
    const auto supports = [&](const Pair& a, const Pair& b) {
      const XY dx = local(b) - local(a);
      const XY dy = observed(b) - observed(a);
      const double noise = std::hypot(a.sigma, b.sigma);
      return dy.norm() >= std::max(settings.min_baseline_m, 6. * noise) &&
             dx.norm() >= 1. && (dy - fit * dx).norm() < .1 + 2.5 * noise;
    };
    const size_t mid = pairs_.size() / 2;
    if (mid < 4 || sigma_ > .03 * ratio_ ||
        !supports(pairs_.front(), pairs_[mid - 1]) ||
        !supports(pairs_[mid], pairs_.back())) {
      candidate_.reset();
      return {};
    }
  }
  const double tolerance = recovery ? .025 * ratio_ : .025;
  if (!candidate_ || (candidate_->second - 1.) * (ratio_ - 1.) <= 0. ||
      std::abs(candidate_->second - ratio_) > std::max(tolerance, 2. * sigma_)) {
    candidate_.emplace(time, ratio_);
    return {};
  }
  if (time - candidate_->first < 400000000LL) return {};
  return std::clamp(ratio_, .88, 1.12);
}

std::optional<double> FitMotionScale(
    const std::vector<MotionScaleSample>& samples, double window_s) {
  if (samples.size() < 15 || !(window_s > 0.)) return {};
  const auto& end = samples.back();
  std::vector<double> ratios;
  // These fits share measurements. Use agreement as a gate, never sum
  // information or add another IMU factor to the joint window.
  for (double fraction : {.67, .83, 1., 1.17, 1.33, 1.5}) {
    const double horizon = fraction * window_s;
    if (end.t - samples.front().t < horizon) continue;
    const auto first = std::lower_bound(
        samples.begin(), samples.end(), end.t - horizon,
        [](const MotionScaleSample& a, double t) { return a.t < t; });
    const auto n = samples.end() - first - 1;
    if (n < 14) continue;
    Eigen::MatrixXd a(n, 2), x(n, 3), y(n, 3);
    for (int i = 0; i < n; ++i) {
      const auto& s = first[i + 1];
      const double t = (s.t - first->t) / horizon;
      a.row(i) << t, t * t;
      x.row(i) = s.camera - first->camera;
      y.row(i) = s.inertial - first->inertial;
    }
    // Remove the entire unknown initial velocity and gravity subspace.
    // A constant-speed or constant-acceleration traversal then has zero
    // signal even when it travels a long distance.
    const auto qr = a.colPivHouseholderQr();
    if (qr.rank() != 2) continue;
    x -= (a * qr.solve(x)).eval();
    y -= (a * qr.solve(y)).eval();
    const double signal = y.norm() / std::sqrt(double(n));
    if (!(signal > .12 && x.norm() > 1.e-8)) continue;
    const double ratio = y.norm() / x.norm();
    const double residual = (ratio * x - y).norm() / std::sqrt(double(n));
    if (ratio > .125 && ratio < 8. && residual < .13 * signal)
      ratios.push_back(ratio);
  }
  if (ratios.size() < 2) return {};
  std::sort(ratios.begin(), ratios.end());
  const size_t n = ratios.size();
  const double median = .5 * (ratios[n / 2] + ratios[(n - 1) / 2]);
  const auto votes = std::count_if(ratios.begin(), ratios.end(), [&](double r) {
    return std::abs(r / median - 1.) <= .045;
  });
  if (2 * votes <= static_cast<int>(n)) return {};
  // A hard ratio cutoff can lock an otherwise healthy map in the wrong
  // units indefinitely after a visual reset. Require four agreeing fits
  // to recover. The usual two confirmations and 10% step limit still apply.
  if (median <= .5 || median >= 2.) {
    if (votes < 4) return {};
    return std::clamp(median, .6, 1.6);
  }
  return median;
}

void MotionScaleGate::Rebase(int anchor, double ratio) {
  if (!(ratio > 0.) || !std::isfinite(ratio))
    throw std::invalid_argument("Invalid active map scale");
  pending_.reset();
  // Preserve the log-scale rate. Ratios of historical fits now refer to
  // the revised active gauge, including when a turn spans two revisions.
  for (auto& fit : fits_) fit.second -= std::log(ratio);
  refits_.emplace_back(anchor, ratio);
  // The scale check uses at most 240 consecutive camera intervals.
  while (refits_.size() > 240) refits_.pop_front();
}

double MotionScaleGate::BaselineScale(int end) const {
  double result = 1.;
  for (const auto& [anchor, ratio] : refits_)
    if (end <= anchor) result *= ratio;
  return result;
}

std::optional<double> MotionScaleGate::RoadFallback(std::optional<double> motion,
                                                     std::optional<double> road) {
  // A conflicting vote or a motion fit awaiting confirmation must not
  // release the same step through the height-only path.
  if (motion || !road || !(*road > .7 && *road < 1.3) || std::abs(std::log(*road)) <= .045)
    return std::nullopt;
  return std::clamp(std::pow(*road, .65), .92, 1.08);
}

std::optional<double> MotionScaleGate::Confirm(int64_t timestamp,
                                               std::optional<double> ratio,
                                               double current_scale,
                                               double window_s,
                                               std::optional<double> road) {
  const auto previous = pending_;
  pending_.reset();
  if (!ratio || !std::isfinite(*ratio) || *ratio <= .5 || *ratio >= 2. ||
      !(current_scale > 0.) || !(window_s > 0.))
    return {};
  // A recent height consensus can veto a spurious inertial step. Do
  // this before updating the drift rate, never average conflicting votes.
  if (road && std::abs(std::log(*ratio / *road)) > .075) return {};
  // Each baseline averages recent motion. Estimate a log-scale rate
  // from well-separated pairs (Theil-Sen) to compensate its half-window
  // delay. Retain absolute fits so previous updates never feed themselves
  // back into the rate. No propagation without a fresh, observable fit.
  while (!fits_.empty() && (timestamp - fits_.front().first > 5.e9 * window_s ||
                            fits_.size() >= 128))
    fits_.pop_front();
  fits_.emplace_back(timestamp, std::log(current_scale * *ratio));
  std::vector<double> rates;
  for (const auto& a : fits_)
    for (const auto& b : fits_) {
      const double dt = (b.first - a.first) * 1.e-9;
      if (dt >= window_s) rates.push_back((b.second - a.second) / dt);
    }
  if (rates.size() >= 16) {
    const auto mid = rates.begin() + rates.size() / 2;
    std::nth_element(rates.begin(), mid, rates.end());
    *ratio *= std::exp(std::clamp(.5 * window_s * *mid, -.05, .05));
  }
  if (std::abs(std::log(*ratio)) < .025 ||
      (applied_ && timestamp - *applied_ < 1000000000LL))
    return {};
  pending_.emplace(timestamp, *ratio);
  if (!previous || timestamp <= previous->first ||
      timestamp - previous->first > 1100000000LL ||
      (previous->second - 1.) * (*ratio - 1.) <= 0. ||
      std::abs(previous->second / *ratio - 1.) > .055)
    return {};
  applied_ = timestamp;
  pending_.reset();
  return std::clamp(std::sqrt(previous->second * *ratio), .9, 1.1);
}

namespace {
constexpr int64_t kMaxCameraStepNs = 250000000;

// Estimate scale only when the two camera displacements agree in direction.
// In particular, a turn or a projection error cannot be repaired by a scalar.
void AddBaseline(std::vector<double>& ratios, const Matrix3& rotation,
                 const Vector3& local, const Vector3& metric, double minimum) {
  const double a = local.norm(), b = metric.norm();
  if (!(a >= minimum && b >= minimum)) return;
  const Vector3 aligned = rotation * local;
  if ((aligned.normalized() - metric.normalized()).norm() > .045) return;
  const double ratio = b / a;
  if (ratio > .7 && ratio < 1.3) ratios.push_back(ratio);
}

std::optional<double> BaselineConsensus(std::vector<double>& ratios) {
  const size_t n = ratios.size();
  if (n < 4) return {};
  std::sort(ratios.begin(), ratios.end());
  if (ratios[3 * n / 4] - ratios[n / 4] >= .035) return {};
  return ratios[n / 2];
}
}  // namespace

void VehicleGapScale::Observe(int64_t time, const CameraPose& visual,
                              const CameraPose& metric, std::optional<double> depth_scale) {
  // Never compare displacements across two inertial segments.
  if (!pairs_.empty() && (pairs_.back().time != last_time_ || time <= last_time_ ||
                         time - last_time_ > kMaxCameraStepNs))
    pairs_.clear();
  while (!pairs_.empty() && (time - pairs_.front().time > kLookbackNs || pairs_.size() >= 64))
    pairs_.pop_front();
  pairs_.push_back({time, visual.Center(), metric.Center()});
  metric_from_visual_ = metric.rotation.transpose() * visual.rotation;
  depth_scale_ = depth_scale;
  last_time_ = time;
  scale_ = 1.;
}

double VehicleGapScale::Continue(int64_t time) {
  if (pairs_.empty() || time <= last_time_ || time - last_time_ > kMaxCameraStepNs ||
      time - pairs_.back().time > 2000000000LL) {
    pairs_.clear();
    return 1.;
  }
  const auto& last = pairs_.back();
  // Freeze the estimate at the last exposure with both solutions. A visual
  // fallback must never provide evidence for its own scale.
  if (last.time == last_time_ && depth_scale_ && *depth_scale_ > .7 && *depth_scale_ < 1.3) {
    std::vector<double> ratios;
    for (const auto& p : pairs_)
      AddBaseline(ratios, metric_from_visual_, last.visual - p.visual,
                  last.metric - p.metric, .3);
    const auto ratio = BaselineConsensus(ratios);
    if (ratio && (*ratio - 1.) * (*depth_scale_ - 1.) > 0. &&
        std::abs(std::log(*ratio / *depth_scale_)) <= .045 &&
        std::abs(std::log(*ratio)) >= .035)
      scale_ = *ratio;
  }
  last_time_ = time;
  return scale_;
}

void MotionScaleCheck::Refit(int64_t timestamp) {
  // A scale change is pivoted on this exposure. No earlier displacement
  // can be compared across that change of local coordinates.
  refitted_ = timestamp;
  previous_.reset();
}

std::optional<double> MotionScaleCheck::Observe(
    const std::vector<ScaleView>& views, const Vector3& body_from_camera,
    size_t supported, double shift, double turn,
    std::optional<DepthEstimate> depth) {
  constexpr int64_t kConfirmationNs = 1800000000LL;
  if (views.size() < 24 || supported < 18 || !(shift < .32 && turn < .04))
    return {};
  const auto& last = views.back();
  const auto center = [&](const State& s) -> Vector3 {
    return s.Position() + s.Rotation() * body_from_camera;
  };
  const Vector3 a = center(last.local), b = center(last.metric);
  const Matrix3 rotation =
      last.metric.Rotation() * last.local.Rotation().transpose();
  std::vector<double> ratios;
  for (const auto& view : views) {
    const auto age = last.timestamp - view.timestamp;
    if (age < 450000000 || age > 2250000000LL ||
        (refitted_ && view.timestamp < *refitted_))
      continue;
    AddBaseline(ratios, rotation, a - center(view.local), b - center(view.metric), .4);
  }
  const auto consensus = BaselineConsensus(ratios);
  if (!consensus) return {};
  const double scale = *consensus;
  const double error = std::abs(scale - 1.);
  if (error < .03) {
    previous_.reset();
    return {};
  }
  const auto previous = previous_;
  previous_.emplace(last.timestamp, scale);
  // Require persistent drift across different successful joint solves.
  // Keep the normal depth test in control on well-supported exposures.
  if (!previous || last.timestamp <= previous->first ||
      last.timestamp - previous->first > kConfirmationNs ||
      (scale - 1.) * (previous->second - 1.) <= 0. ||
      std::abs(previous->second - scale) >= .05 || error <= .055 ||
      (supported >= 100 && shift < .06 && error < .12) ||
      (refitted_ && last.timestamp - *refitted_ < 2000000000LL))
    return {};
  // The scale used to transfer local poses may survive a long interval
  // without mature points. Only a depth fit from this same confirmation
  // interval can veto a new displacement estimate.
  if (depth && depth->timestamp <= last.timestamp &&
      last.timestamp - depth->timestamp <= kConfirmationNs &&
      (!refitted_ || depth->timestamp >= *refitted_) &&
      std::abs(depth->ratio - 1.) >= .025 &&
      (depth->ratio - 1.) * (scale - 1.) < 0. &&
      std::abs(depth->ratio - scale) >= .075)
    return {};
  return scale;
}
}  // namespace keyframe::inertial
