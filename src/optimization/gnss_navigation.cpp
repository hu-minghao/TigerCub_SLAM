#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

#include "gnss_graph.h"

namespace keyframe {
namespace {
using gnss::Node;
using gnss::Solution;

struct Sample {
  int64_t t;
  CameraPose pose;
};

// Validate the receiver's *relative* motion independently of the current
// world translation. Never let a single, even very accurate, position reset
// the map. The samples below are used for screening, not as extra factors.
class ReceiverMotion {
 public:
  bool Check(int64_t time, const Vector3& enu, const Vector3& local,
             double sigma, const Matrix3& alignment, double innovation,
             int64_t after) {
    // A large offset on reacquisition requires a new track entirely
    // after the last accepted epoch. Earlier fixes cannot certify it.
    while (!history_.empty() &&
           (time - history_.front().time > 5000000000LL ||
            history_.front().time <= after || history_.size() >= 32))
      history_.pop_front();
    if (!history_.empty()) {
      const auto& last = history_.back();
      const double distance = (local - last.local).norm();
      const double noise = std::hypot(sigma, last.sigma);
      // Do not start a candidate track at an implausible position step.
      if ((enu - last.enu).norm() > 3. * distance + 4. * noise + .5) {
        if (after < 0) return false;
        // The first sample after an outage may itself be the outlier.
        history_.clear();
      }
    }
    history_.push_back({time, enu, local, sigma});
    if (history_.size() < 4 ||
        (after < 0 && innovation < std::max(.6, 2.5 * sigma)))
      return false;
    // A common scale and yaw must explain *all* intermediate positions.
    // Try the shortest informative baseline first so the test can react to
    // a recent IMU gap without fitting the motion before it.
    for (size_t i = history_.size() - 3; i-- > 0;) {
      const auto& first = history_[i];
      const Vector3 v = alignment * (local - first.local);
      const Vector3 d = enu - first.enu;
      const double noise = std::hypot(sigma, first.sigma);
      const double n = v.head<2>().norm();
      const double m = d.head<2>().norm();
      if (time - first.time < 400000000 || m < std::max(1.5, 4. * noise) ||
          n < .28 * m || n > 3. * m ||
          v.head<2>().dot(d.head<2>()) < .5 * n * m ||
          (after < 0 && (d - v).norm() < 2. * noise))
        continue;
      const double yaw = std::atan2(d.y(), d.x()) - std::atan2(v.y(), v.x());
      const Matrix3 fit =
          (m / n) *
          Eigen::AngleAxisd(yaw, Vector3::UnitZ()).toRotationMatrix() *
          alignment;
      bool consistent = true;
      for (size_t k = i + 1; k + 1 < history_.size(); ++k) {
        const auto& a = history_[k];
        const Vector3 residual =
            (a.enu - first.enu) - fit * (a.local - first.local);
        if (residual.head<2>().norm() > 2.5 * std::hypot(noise, a.sigma) + .1 ||
            std::abs(residual.z()) > 5. * noise + .3) {
          consistent = false;
          break;
        }
      }
      if (consistent) return true;
    }
    return false;
  }

 private:
  struct Observation {
    int64_t time;
    Vector3 enu, local;
    double sigma;
  };
  std::deque<Observation> history_;
};

std::optional<Solution> Seed(const GnssEpoch& epoch,
                             const GnssSettings& settings) {
  if (!epoch.fix) return gnss::InitializeRaw(epoch.satellites);
  const auto& fix = *epoch.fix;
  const auto& sigma = fix.sigma_enu_m;
  if (fix.status < 0 || !fix.geodetic.allFinite() || !sigma.allFinite() ||
      sigma.minCoeff() <= 0. ||
      sigma.head<2>().maxCoeff() > settings.max_horizontal_sigma_m ||
      sigma.z() > 100. || std::abs(fix.geodetic.x()) > 90. ||
      std::abs(fix.geodetic.y()) > 180. || std::abs(fix.geodetic.z()) > 30000.)
    return {};
  Solution solution;
  solution.position = GnssEcef(fix.geodetic);
  solution.accuracy = sigma.head<2>().maxCoeff();
  return solution;
}

// Screen individual satellites at the current linearization. A bad code
// observation must not displace the entire graph. Receiver clock corrections
// have already been initialized independently for each constellation.
bool Screen(Node& node, const Vector3& position, const Vector3& velocity,
            const Matrix3& enu, double extra) {
  auto& observations = node.measurement.satellites;
  std::bitset<4> visible, accepted;
  observations.erase(
      std::remove_if(observations.begin(), observations.end(),
                     [&](const GnssSignal& s) {
                       if (!gnss::AboveMask(s, position, enu)) return true;
                       const int constellation = gnss::System(s);
                       visible.set(constellation);
                       if (!node.clock_valid[constellation]) return true;
                       const auto m = gnss::Model(s, position, velocity);
                       if (std::abs(m.range + node.x[7 + constellation]) >
                               extra + 6. * std::max(.5, s.sigma_range_m) ||
                           std::abs(m.rate + node.x[11]) >
                               3. + 6. * s.sigma_rate_mps)
                         return true;
                       accepted.set(constellation);
                       return false;
                     }),
      observations.end());
  return visible != accepted;
}

void SetClocks(Node& node, const Solution& seed, const Node* previous) {
  node.clock_valid = seed.clock_valid;
  node.x.segment<4>(7) = seed.clock;
  node.x[11] = seed.drift;
  if (!previous) return;
  const double dt = (node.Time() - previous->Time()) * 1.e-9;
  node.clock_reset = dt > 5. || std::abs(seed.drift - previous->x[11]) > 3.;
  for (int k = 0; k < 4; ++k) {
    if (!node.clock_valid[k] || !previous->clock_valid[k]) continue;
    const double predicted = previous->x[7 + k] + dt * previous->x[11];
    if (std::abs(seed.clock[k] - predicted) > 12. + 3. * seed.accuracy)
      node.clock_reset = true;
  }
}
}  // namespace

struct GnssNavigator::Impl {
  GnssSettings settings;
  std::function<void(const GnssEvent&)> event;
  std::deque<Sample> poses;
  std::deque<GnssEpoch> pending;
  std::optional<int64_t> consumed;
  std::unique_ptr<gnss::Graph> graph;
  struct Start {
    Node node;
    Solution seed;
  };
  std::deque<Start> start;
  ReceiverMotion motion;
  CameraPose alignment;
  CameraPose published;
  bool correcting = false;
  Vector3 origin = Vector3::Zero();

  // After a long outage, the valid global correction can be many metres.
  // Move the live ENU transform about the current IMU, not the distant
  // odometry origin. Neither the estimator nor previous publications are
  // filtered. Expose the full remaining correction to downstream users.
  void PublishAlignment(const CameraPose& pose, bool resumed, GlobalPose& out) {
    out.enu_from_odom = alignment;
    if (resumed || correcting) {
      const double dt =
          std::min(.25, (poses.back().t - poses[poses.size() - 2].t) * 1.e-9);
      const Vector3 target = alignment.Transform(pose.translation);
      const Vector3 from = published.Transform(pose.translation);
      const Vector3 delta = target - from;
      const Matrix3 rotation =
          alignment.rotation * published.rotation.transpose();
      const double yaw = std::atan2(rotation(1, 0), rotation(0, 0));
      if (correcting || delta.norm() > 1. || std::abs(yaw) > .05) {
        const double step = std::clamp(yaw, -.12 * dt, .12 * dt);
        if (delta.norm() > 4. * dt)
          out.pending_enu_m = delta - 4. * dt * delta.normalized();
        out.pending_yaw_rad = yaw - step;
        if (out.Correcting()) {
          auto& tf = out.enu_from_odom;
          tf.rotation =
              Eigen::AngleAxisd(step, Vector3::UnitZ()) * published.rotation;
          tf.translation =
              target - out.pending_enu_m - tf.rotation * pose.translation;
        }
      }
    }
    published = out.enu_from_odom;
    correcting = out.Correcting();
    out.enu_from_body = Compose(published, pose);
    out.body_geodetic =
        GnssGeodetic(graph->ref.Ecef(out.enu_from_body.translation));
  }

  bool Interpolate(Node& node) const {
    if (poses.size() < 2 || node.Time() < poses.front().t) return false;
    auto hi =
        std::lower_bound(poses.begin() + 1, poses.end(), node.Time(),
                         [](const Sample& a, int64_t t) { return a.t < t; });
    if (hi == poses.end()) return false;
    const auto& lo = *(hi - 1);
    const double dt = (hi->t - lo.t) * 1.e-9;
    if (dt > settings.max_bracket_s) return false;
    const double u = (node.Time() - lo.t) * 1.e-9 / dt;
    node.local.translation =
        lo.pose.translation + u * (hi->pose.translation - lo.pose.translation);
    const Eigen::Quaterniond q0(lo.pose.rotation), q1(hi->pose.rotation);
    node.local.rotation = q0.slerp(u, q1).normalized().toRotationMatrix();
    node.body_velocity = (hi->pose.translation - lo.pose.translation) / dt;
    if (settings.mode == GnssMode::kRaw) {
      // Instantaneous derivative of the interpolated rotation. Differencing
      // endpoint rotations evaluates the antenna motion near mid-exposure,
      // which biases the estimated arm during rapid turns.
      const Eigen::AngleAxisd turn(q1 * q0.conjugate());
      const Vector3 omega = (turn.angle() / dt) * turn.axis();
      for (int j = 0; j < 3; ++j)
        node.rotation_rate.col(j) = omega.cross(node.local.rotation.col(j));
    }
    return true;
  }

  bool Initialize(Node node, const Solution& seed) {
    const Vector3& arm = settings.body_to_antenna_m;
    if (!start.empty() && node.Time() - start.back().node.Time() > 5000000000LL)
      start.clear();
    start.push_back({std::move(node), seed});
    // A 10 Hz receiver fills 32 slots long before a pedestrian walks 5 m.
    // Preserve both ends of the baseline and thin the densest interval.
    // Expire old starts so a stale fix cannot determine today's heading.
    while (start.back().node.Time() - start.front().node.Time() >
           120000000000LL)
      start.pop_front();
    if (start.size() > 32) {
      auto gap = [&](size_t i) {
        return start[i + 1].node.Time() - start[i - 1].node.Time();
      };
      size_t drop = 1;
      for (size_t i = 2; i + 1 < start.size(); ++i)
        if (gap(i) < gap(drop)) drop = i;
      start.erase(start.begin() + drop);
    }
    if (start.size() < 3) return false;
    // The navigation frame is right-handed. Reversing Z alone would
    // reflect every trajectory. Flip Y and Z together, then solve yaw.
    Matrix3 base = Matrix3::Identity();
    if (settings.gravity_down) base.diagonal() << 1., -1., -1.;
    const auto center = start.front().seed.position;
    gnss::Reference ref{center, GnssEnuFromEcef(GnssGeodetic(center)), base};
    const auto& last = start.back();
    double best_score = -1., best_yaw = 0.;
    std::vector<size_t> consensus;
    // Test all baselines to the latest epoch. A lone first-fix jump or
    // an in-place rotation must not be able to establish a global heading.
    for (size_t baseline = 0; baseline + 1 < start.size(); ++baseline) {
      const auto& first = start[baseline];
      const Vector3 a =
          base * (last.node.Antenna(arm) - first.node.Antenna(arm));
      const Vector3 b =
          ref.enu_from_ecef * (last.seed.position - first.seed.position);
      const double d = a.head<2>().norm(), g = b.head<2>().norm();
      if (d < settings.min_baseline_m ||
          (last.node.local.translation - first.node.local.translation)
                  .head<2>()
                  .norm() < settings.min_baseline_m ||
          g < std::max(
                  settings.min_baseline_m * .5,
                  3. * std::hypot(first.seed.accuracy, last.seed.accuracy)) ||
          g < .4 * d || g > 2.5 * d)
        continue;
      double yaw = std::atan2(b.y(), b.x()) - std::atan2(a.y(), a.x());
      if (seed.has_velocity) {
        // Align horizontal Doppler velocities. Code positions supply
        // the independent baseline test and ECEF origin.
        double dot = 0., cross = 0.;
        for (const auto& s : start) {
          const Vector3 u = base * s.node.Velocity(arm);
          const Vector3 v = ref.enu_from_ecef * s.seed.velocity;
          if (u.head<2>().norm() < .5 || v.head<2>().norm() < .5) continue;
          dot += u.head<2>().dot(v.head<2>());
          cross += u.x() * v.y() - u.y() * v.x();
        }
        if (std::hypot(dot, cross) > 1.) yaw = std::atan2(cross, dot);
      }
      const Matrix3 rotation = ref.Rotation(yaw);
      double score = 0.;
      std::vector<size_t> kept;
      for (size_t i = 0; i < start.size(); ++i) {
        const auto& s = start[i];
        const Vector3 expected =
            rotation * (s.node.Antenna(arm) - last.node.Antenna(arm));
        const Vector3 diff =
            ref.enu_from_ecef * (s.seed.position - last.seed.position) -
            expected;
        const double gate = 1. +
                            3. * std::hypot(seed.accuracy, s.seed.accuracy) +
                            .2 * expected.norm();
        if (diff.head<2>().norm() > gate || std::abs(diff.z()) > 3. * gate)
          continue;
        kept.push_back(i);
        score += 1. - .5 * diff.head<2>().squaredNorm() / (gate * gate);
      }
      if (kept.size() >= 3 && score > best_score &&
          std::binary_search(kept.begin(), kept.end(), baseline)) {
        best_score = score;
        consensus = std::move(kept);
        best_yaw = yaw;
      }
    }
    if (consensus.empty()) return false;
    ref.center = start[consensus.front()].seed.position;
    ref.enu_from_ecef = GnssEnuFromEcef(GnssGeodetic(ref.center));
    std::deque<Node> initial;
    for (size_t index : consensus) {
      const auto& s = start[index];
      Node n = s.node;
      n.position = ref.Local(s.seed.position);
      n.x.head<3>() =
          n.position - ref.Rotation(best_yaw) * (n.local.rotation * arm);
      n.x[3] = best_yaw;
      if (s.seed.has_velocity) {
        n.x.segment<3>(4) = ref.enu_from_ecef * s.seed.velocity;
        SetClocks(n, s.seed, initial.empty() ? nullptr : &initial.back());
        Screen(n, s.seed.position, s.seed.velocity, ref.enu_from_ecef, 1.);
        if (n.measurement.satellites.size() < 4) return false;
      }
      initial.push_back(std::move(n));
    }
    auto trial = std::make_unique<gnss::Graph>(ref, settings);
    if (!trial->Initialize(std::move(initial))) return false;
    graph = std::move(trial);
    origin = GnssGeodetic(ref.center);
    start.clear();
    return true;
  }

  std::string Process(Node node, GnssEvent& result) {
    if (!Interpolate(node)) return "unbracketed";
    if (!graph || node.measurement.fix) {
      const auto seed = Seed(node.measurement, settings);
      if (!seed || seed->accuracy > settings.max_horizontal_sigma_m)
        return "quality";
      if (!graph)
        return Initialize(std::move(node), *seed) ? "aligned" : "initializing";
      node.position = graph->ref.Local(seed->position);
    }
    const auto& last = graph->Last();
    const double dt = (node.Time() - last.Time()) * 1.e-9;
    node.x = last.x;
    node.x.head<3>() = alignment.Transform(node.local.translation);
    const Vector3 antenna = alignment.Transform(node.Antenna(graph->Arm()));
    const double distance =
        (node.local.translation - last.local.translation).norm();
    const double gate = 2. + .25 * distance + .5 * dt;
    const auto reacquiring = [&](const Vector3& error, double horizontal,
                                 double vertical) {
      // The ordinary increment gate grows with distance and time.
      // A long outage must not authorize an arbitrarily large first fix.
      return dt > settings.coast_after_s &&
             (error.head<2>().norm() > std::max(3., 5. * horizontal) ||
              std::abs(error.z()) > std::max(3., 5. * vertical));
    };
    if (node.measurement.fix) {
      const Vector3 error = node.position - antenna;
      result.innovation_m = error.norm();
      const auto& sigma = node.measurement.fix->sigma_enu_m;
      const bool reentry =
          reacquiring(error, sigma.head<2>().maxCoeff(), sigma.z());
      const bool drifting =
          motion.Check(node.Time(), node.position, node.Antenna(graph->Arm()),
                       sigma.head<2>().maxCoeff(), alignment.rotation,
                       error.head<2>().norm(), reentry ? last.Time() : -1);
      if (reentry && !drifting) return "reacquiring";
      if (std::abs(error.z()) > 2. * gate + 5. * sigma.z()) return "innovation";
      if (drifting) {
        node.odom_sigma_m = result.innovation_m;
      } else if (error.head<2>().norm() >
                 gate + 5. * sigma.head<2>().maxCoeff())
        return "innovation";
    } else {
      const auto& ref = graph->ref;
      const Vector3 p = ref.Ecef(antenna);
      node.x.segment<3>(4) = alignment.rotation * node.Velocity(graph->Arm());
      const Vector3 v = ref.enu_from_ecef.transpose() * node.x.segment<3>(4);
      node.x.segment<4>(7).array() += dt * last.x[11];
      node.clock_valid = last.clock_valid;
      // Check the full rank code/Doppler solution before screening against
      // VIO. A large velocity error can otherwise remove every rate row.
      // Never add this standalone solution as a second observation.
      const auto measurements = node.measurement;
      const auto seed = Seed(measurements, settings);
      const bool valid =
          seed && seed->accuracy <= settings.max_horizontal_sigma_m;
      bool drifting = false;
      if (valid) {
        const Vector3 error = ref.Local(seed->position) - antenna;
        result.innovation_m = error.norm();
        const bool reentry =
            reacquiring(error, seed->accuracy, 2. * seed->accuracy);
        drifting = motion.Check(node.Time(), ref.Local(seed->position),
                                node.Antenna(graph->Arm()), seed->accuracy,
                                alignment.rotation, error.head<2>().norm(),
                                reentry ? last.Time() : -1) &&
                   std::abs(error.z()) < 2. * gate + 10. * seed->accuracy;
        if (reentry && !drifting) return "reacquiring";
      }
      if (drifting) {
        SetClocks(node, *seed, &last);
        node.odom_sigma_m = result.innovation_m;
        node.velocity_sigma_mps = (seed->velocity - v).norm();
        node.x.head<3>() = ref.Local(seed->position) - alignment.rotation *
                                                           node.local.rotation *
                                                           graph->Arm();
        node.x.segment<3>(4) = ref.enu_from_ecef * seed->velocity;
        Screen(node, seed->position, seed->velocity, ref.enu_from_ecef, 1.);
      } else if (dt > 5. || Screen(node, p, v, ref.enu_from_ecef, gate)) {
        if (valid &&
            (seed->position - p).norm() <= gate + 5. * seed->accuracy) {
          SetClocks(node, *seed, &last);
          node.measurement = measurements;
          Screen(node, p, v, ref.enu_from_ecef, gate);
        } else if (dt > 5.) {
          return "clock_unavailable";
        }
      }
      result.satellite_count =
          static_cast<int>(node.measurement.satellites.size());
      if (!result.satellite_count) return "quality";
    }
    const double recovery = node.odom_sigma_m;
    if (!graph->Append(std::move(node))) return "solver_rejected";
    result.recovery_sigma_m = recovery;
    return "fused";
  }

  GnssCalibration Calibration() const {
    GnssCalibration result;
    result.estimate_lever_arm = settings.estimate_lever_arm;
    result.body_to_antenna_m =
        graph ? graph->Arm() : settings.body_to_antenna_m;
    if (graph) {
      result.lever_arm_observable_rank = graph->ArmRank();
      // p_enu_body and yaw are the nonsingular local parameterization of
      // the ECEF anchor and heading. Keep the plotting origin immutable.
      result.anchor_ecef_m = graph->ref.Ecef(alignment.translation);
      result.yaw_enu_local_rad = graph->Last().x[3];
    }
    return result;
  }

  void Consume(GnssEpoch epoch) {
    GnssEvent log;
    log.timestamp_ns = epoch.timestamp_ns;
    consumed = epoch.timestamp_ns;
    auto& satellites = epoch.satellites;
    satellites.erase(
        std::remove_if(satellites.begin(), satellites.end(),
                       [](const auto& s) { return !gnss::Valid(s); }),
        satellites.end());
    log.satellite_count = static_cast<int>(satellites.size());
    Node node;
    node.measurement = std::move(epoch);
    log.status = Process(std::move(node), log);
    if (graph) {
      const auto& n = graph->Last();
      alignment.rotation = graph->ref.Rotation(n.x[3]);
      alignment.translation =
          n.x.head<3>() - alignment.rotation * n.local.translation;
      log.clock_m = n.x.segment<4>(7);
      log.drift_mps = n.x[11];
    }
    if (event) {
      log.calibration = Calibration();
      event(log);
    }
  }
};

GnssNavigator::GnssNavigator(GnssSettings s,
                             std::function<void(const GnssEvent&)> event)
    : impl_(std::make_unique<Impl>()) {
  if ((s.mode != GnssMode::kFix && s.mode != GnssMode::kRaw) ||
      !s.body_to_antenna_m.allFinite() || s.body_to_antenna_m.norm() > 100. ||
      !(s.lever_arm_prior_sigma_m >= .001 &&
        s.lever_arm_prior_sigma_m <= 100.) ||
      s.window_size < 3 || s.window_size > 40 || !(s.min_baseline_m > 0.) ||
      !(s.max_horizontal_sigma_m > 0.) ||
      !(s.max_bracket_s > 0. && s.max_bracket_s <= 2.) ||
      !(s.coast_after_s > 0.) || !std::isfinite(s.coast_after_s) ||
      !std::isfinite(s.min_baseline_m) ||
      !std::isfinite(s.max_horizontal_sigma_m))
    throw std::invalid_argument("Invalid GNSS settings");
  impl_->settings = s;
  impl_->event = std::move(event);
}
GnssNavigator::~GnssNavigator() = default;

bool GnssNavigator::Push(GnssEpoch e) {
  auto& v = *impl_;
  const auto offset = v.settings.time_offset_ns;
  if (e.timestamp_ns < 0 ||
      (offset > 0 && e.timestamp_ns > INT64_MAX - offset) ||
      e.timestamp_ns + offset < 0)
    return false;
  e.timestamp_ns += offset;
  if ((v.consumed && e.timestamp_ns <= *v.consumed) ||
      v.pending.size() >= 4096 || e.satellites.size() > 160)
    return false;
  if (v.settings.mode == GnssMode::kFix) {
    if (!e.fix || !e.satellites.empty()) return false;
  } else if (e.fix || e.satellites.empty()) {
    return false;
  }
  std::set<std::string> ids;
  for (const auto& s : e.satellites)
    if (!ids.insert(s.satellite).second) return false;
  auto it = std::lower_bound(
      v.pending.begin(), v.pending.end(), e.timestamp_ns,
      [](const auto& a, int64_t t) { return a.timestamp_ns < t; });
  if (it != v.pending.end() && it->timestamp_ns == e.timestamp_ns) return false;
  v.pending.insert(it, std::move(e));
  return true;
}

std::optional<GlobalPose> GnssNavigator::Advance(int64_t t,
                                                 const CameraPose& pose) {
  auto& v = *impl_;
  if (t < 0 || (!v.poses.empty() && t <= v.poses.back().t) ||
      !pose.translation.allFinite() || !pose.rotation.allFinite() ||
      !pose.rotation.isUnitary(1.e-5) || pose.rotation.determinant() < 0.)
    throw std::invalid_argument("Invalid or unordered GNSS odometry anchor");
  v.poses.push_back({t, pose});
  while (v.poses.size() > 2 &&
         (t - v.poses[1].t > 5000000000LL || v.poses.size() > 2048))
    v.poses.pop_front();
  const bool was_coasting = v.graph && (t - v.graph->Last().Time()) * 1.e-9 >
                                           v.settings.coast_after_s;
  while (!v.pending.empty() && v.pending.front().timestamp_ns <= t &&
         v.poses.size() > 1) {
    v.Consume(std::move(v.pending.front()));
    v.pending.pop_front();
  }
  if (!v.graph) return {};
  GlobalPose out;
  out.timestamp_ns = t;
  out.last_gnss_ns = v.graph->Last().Time();
  out.coasting = (t - out.last_gnss_ns) * 1.e-9 > v.settings.coast_after_s;
  out.origin_geodetic = v.origin;
  out.calibration = v.Calibration();
  v.PublishAlignment(pose, was_coasting && !out.coasting, out);
  return out;
}
bool GnssNavigator::Aligned() const { return bool(impl_->graph); }
GnssCalibration GnssNavigator::Calibration() const {
  return impl_->Calibration();
}
GnssJointInput GnssNavigator::JointInput(const GlobalPose& seed,
                                         bool include_priors) const {
  const auto& v = *impl_;
  if (!v.graph || v.graph->Last().Time() != seed.last_gnss_ns)
    throw std::logic_error("GNSS joint seed does not match the active graph");
  GnssJointInput input;
  input.seed = seed;
  if (seed.Correcting()) {
    // Only published poses are rate-limited. The live VI window always
    // starts from the actual receiver solution at this exposure.
    auto& initial = input.seed;
    const Matrix3 turn =
        Eigen::AngleAxisd(seed.pending_yaw_rad, Vector3::UnitZ())
            .toRotationMatrix();
    initial.enu_from_body.rotation = turn * seed.enu_from_body.rotation;
    initial.enu_from_body.translation += seed.pending_enu_m;
    initial.enu_from_odom = v.alignment;
    initial.body_geodetic =
        GnssGeodetic(v.graph->ref.Ecef(initial.enu_from_body.translation));
    initial.pending_enu_m.setZero();
    initial.pending_yaw_rad = 0.;
  }
  input.settings = v.settings;
  input.arm_projector = v.graph->ArmProjector();
  input.epochs = v.graph->JointEpochs(include_priors);
  return input;
}
}  // namespace keyframe
