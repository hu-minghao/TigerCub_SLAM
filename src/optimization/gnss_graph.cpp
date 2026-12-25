#include "gnss_graph.h"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>

namespace keyframe::gnss {
namespace {
Vector3 Turn(const Vector3& v) { return {-v.y(), v.x(), 0.}; }
double Square(double v) { return v * v; }
}  // namespace

// Factors touch one or two epochs and, optionally, the same static arm.
// The final three columns never belong to the epoch that gets retired.
struct Graph::Equations {
  Equations(int count, int dim, bool estimate_arm)
      : n(dim),
        m(count * dim),
        shared(estimate_arm ? 3 : 0),
        h(Eigen::MatrixXd::Zero(m + shared, m + shared)),
        g(Eigen::VectorXd::Zero(m + shared)) {}
  int n, m, shared;
  Eigen::MatrixXd h;
  Eigen::VectorXd g;
  void Row(int i, double residual, double sigma, const State& a,
           const State* next = nullptr, double huber = 0.,
           const Vector3& arm = Vector3::Zero()) {
    double w = 1. / Square(sigma);
    if (huber > 0. && std::abs(residual) > huber * sigma)
      w *= huber * sigma / std::abs(residual);
    const int k = i * n;
    h.block(k, k, n, n).noalias() += w * a.head(n) * a.head(n).transpose();
    g.segment(k, n) += (w * residual) * a.head(n);
    if (shared) {
      h.bottomRightCorner<3, 3>().noalias() += w * arm * arm.transpose();
      g.tail<3>() += (w * residual) * arm;
      h.block(k, m, n, 3).noalias() += w * a.head(n) * arm.transpose();
      h.block(m, k, 3, n).noalias() += w * arm * a.head(n).transpose();
      if (next) {
        h.block(k + n, m, n, 3).noalias() +=
            w * next->head(n) * arm.transpose();
        h.block(m, k + n, 3, n).noalias() +=
            w * arm * next->head(n).transpose();
      }
    }
    if (!next) return;
    const auto b = next->head(n);
    h.block(k + n, k + n, n, n).noalias() += w * b * b.transpose();
    h.block(k + n, k, n, n).noalias() += w * b * a.head(n).transpose();
    h.block(k, k + n, n, n).noalias() += w * a.head(n) * b.transpose();
    g.segment(k + n, n) += (w * residual) * b;
  }
};

void Graph::NodeFactors(Equations& q, int i) const {
  const auto& node = nodes_[i];
  const auto& x = node.x;
  if (i == 0 && prior_) {
    const auto& h = prior_->information;
    Eigen::VectorXd d(dim_ + q.shared);
    d.head(dim_) = x.head(dim_);
    if (estimate_arm_) d.tail<3>() = arm_;
    const Eigen::VectorXd g = prior_->gradient + h * (d - prior_->anchor);
    q.h.topLeftCorner(dim_, dim_) += h.topLeftCorner(dim_, dim_);
    q.g.head(dim_) += g.head(dim_);
    if (estimate_arm_) {
      q.h.topRightCorner(dim_, 3) += h.topRightCorner(dim_, 3);
      q.h.bottomLeftCorner(3, dim_) += h.bottomLeftCorner(3, dim_);
      q.h.bottomRightCorner<3, 3>() += h.bottomRightCorner<3, 3>();
      q.g.tail<3>() += g.tail<3>();
    }
  }
  const Matrix3 r = ref.Rotation(x[3]);
  const Matrix3 antenna_jac = r * node.local.rotation;
  const Vector3 arm = r * (node.local.rotation * arm_);
  const Vector3 antenna = x.head<3>() + arm;
  if (node.measurement.fix) {
    const auto& fix = *node.measurement.fix;
    for (int j = 0; j < 3; ++j) {
      State row = State::Unit(j);
      row[3] = Turn(arm)[j];
      q.Row(i, antenna[j] - node.position[j], std::max(.05, fix.sigma_enu_m[j]),
            row, nullptr, 2.5, antenna_jac.row(j).transpose());
    }
    return;
  }
  // Local antenna speed includes the body angular rate times the lever arm.
  const Vector3 expected = r * node.Velocity(arm_);
  const Matrix3 speed_jac = -r * node.rotation_rate;
  for (int j = 0; j < 3; ++j) {
    State row = State::Unit(4 + j);
    row[3] = -Turn(expected)[j];
    q.Row(i, x[4 + j] - expected[j],
          std::hypot(VelocitySigma(expected.norm()), node.velocity_sigma_mps),
          row, nullptr, 3., speed_jac.row(j).transpose());
  }
  const Matrix3 lift = ref.enu_from_ecef.transpose();
  const Vector3 p = ref.Ecef(antenna), v = lift * x.segment<3>(4);
  for (const auto& s : node.measurement.satellites) {
    const auto model = Model(s, p, v);
    const double elevation =
        ref.enu_from_ecef.row(2).dot((s.position_m - p).normalized());
    const double inflation = 1. / std::clamp(elevation, .25, 1.);
    const int k = 7 + System(s);
    State range = State::Unit(k);
    range.head<3>() = ref.enu_from_ecef * model.range_dp;
    range[3] = range.head<3>().dot(Turn(arm));
    q.Row(i, model.range + x[k], inflation * std::max(.3, s.sigma_range_m),
          range, nullptr, 2.5, antenna_jac.transpose() * range.head<3>());
    State rate = State::Unit(11);
    rate.head<3>() = ref.enu_from_ecef * model.rate_dp;
    rate[3] = rate.head<3>().dot(Turn(arm));
    rate.segment<3>(4) = ref.enu_from_ecef * model.rate_dv;
    q.Row(i, model.rate + x[11], inflation * std::max(.03, s.sigma_rate_mps),
          rate, nullptr, 2.5, antenna_jac.transpose() * rate.head<3>());
  }
}

void Graph::MotionFactors(Equations& q, int i) const {
  const auto& a = nodes_[i];
  const auto& b = nodes_[i + 1];
  const double dt = (b.Time() - a.Time()) * 1.e-9;
  const Matrix3 ra = ref.Rotation(a.x[3]), rb = ref.Rotation(b.x[3]);
  const Vector3 local = b.local.translation - a.local.translation;
  Vector3 da = .5 * (ra * local), db = .5 * (rb * local);
  // The short window already used the pixels and IMU packets. Only the
  // relative increment enters here, never two absolute poses from that map.
  const bool raw = dim_ == 12;
  const double weight = raw ? VelocityWeight(dt) : 0.;
  da -= weight * (ra * a.Velocity(arm_));
  db -= weight * (rb * b.Velocity(arm_));
  const Matrix3 arm_jac =
      weight * (ra * a.rotation_rate + rb * b.rotation_rate);
  const Vector3 step =
      da + db + weight * (a.x.segment<3>(4) + b.x.segment<3>(4));
  const Vector3 err = (b.x - a.x).head<3>() - step;
  const double distance = local.norm();
  const double sigma = std::hypot(IncrementSigma(dt, distance), b.odom_sigma_m);
  for (int j = 0; j < 3; ++j) {
    State left = -State::Unit(j), right = State::Unit(j);
    left[3] = -Turn(da)[j];
    right[3] = -Turn(db)[j];
    left[4 + j] = right[4 + j] = -weight;
    q.Row(i, err[j], sigma, left, &right, 3., arm_jac.row(j).transpose());
  }
  State left = -State::Unit(3), right = State::Unit(3);
  q.Row(i, b.x[3] - a.x[3], .005 * std::sqrt(dt) + .001 * distance, left,
        &right);
  if (!raw) return;
  // Clock and clock rate are kept in metres and m/s for conditioning.
  // A receiver reset only breaks clock continuity. Odometry remains valid.
  if (dt > 5. || b.clock_reset) return;
  for (int j = 7; j < 11; ++j) {
    if (!a.clock_valid[j - 7] || !b.clock_valid[j - 7]) continue;
    left = -State::Unit(j);
    right = State::Unit(j);
    left[11] = right[11] = -.5 * dt;
    q.Row(i, b.x[j] - a.x[j] - .5 * dt * (a.x[11] + b.x[11]),
          .5 * std::sqrt(dt), left, &right, 3.);
  }
  left = -State::Unit(11);
  right = State::Unit(11);
  q.Row(i, b.x[11] - a.x[11], .5 * std::sqrt(dt), left, &right, 3.);
}

bool Graph::Optimize() {
  const int count = static_cast<int>(nodes_.size());
  for (int iter = 0; iter < 5; ++iter) {
    Equations q(count, dim_, estimate_arm_);
    for (int i = 0; i < count; ++i) {
      NodeFactors(q, i);
      if (i + 1 < count) MotionFactors(q, i);
    }
    // Constellations can disappear. Do not constrain their unobservable
    // clock offsets beyond a tiny numerical damping of the trial step.
    q.h.diagonal().head(q.m).array() += 1.e-8;
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(q.h.topLeftCorner(q.m, q.m));
    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) return false;
    Eigen::VectorXd dx = ldlt.solve(-q.g.head(q.m));
    Vector3 step = Vector3::Zero();
    if (estimate_arm_) {
      // Eliminate translation, heading, velocity and clocks *before* testing
      // observability. A large antenna position Jacobian alone is misleading:
      // constant attitude makes the entire arm indistinguishable from origin.
      const auto cross = q.h.topRightCorner(q.m, 3);
      const Eigen::MatrixXd gain = ldlt.solve(cross);
      const Matrix3 info =
          q.h.bottomRightCorner<3, 3>() - cross.transpose() * gain;
      const Eigen::SelfAdjointEigenSolver<Matrix3> eigen(
          .5 * (info + info.transpose()));
      if (eigen.info() != Eigen::Success) return false;
      // The survey prior enters once per solve and is never marginalized.
      const double prior = 1. / Square(arm_sigma_);
      const Vector3 gradient = q.g.tail<3>() + cross.transpose() * dx +
                               prior * (arm_ - nominal_arm_);
      arm_rank_ = 0;
      arm_projector_.setZero();
      for (int j = 0; j < 3; ++j) {
        const double value = eigen.eigenvalues()[j];
        if (value < std::max(1., .25 * prior)) continue;
        ++arm_rank_;
        const Vector3 axis = eigen.eigenvectors().col(j);
        arm_projector_.noalias() += axis * axis.transpose();
        step -= axis * (axis.dot(gradient) / (value + prior));
      }
      if (!step.allFinite()) return false;
      // A bad epoch must not move the antenna outside the surveyed rig.
      if ((arm_ + step - nominal_arm_).norm() > 3. * arm_sigma_ ||
          (arm_ + step).norm() > 100.)
        step.setZero();
      arm_ += step;
      dx.noalias() -= gain * step;
    }
    if (!dx.allFinite()) return false;
    for (int i = 0; i < count; ++i)
      nodes_[i].x.head(dim_) += dx.segment(i * dim_, dim_);
    if (dx.lpNorm<Eigen::Infinity>() < 1.e-5 && step.norm() < 1.e-5) break;
  }
  return true;
}

bool Graph::Marginalize() {
  // Retire only the oldest receiver factors, their incoming prior and
  // the one outgoing edge. All observations at node 1 remain live.
  Equations q(2, dim_, estimate_arm_);
  NodeFactors(q, 0);
  MotionFactors(q, 0);
  Eigen::MatrixXd aa = q.h.topLeftCorner(dim_, dim_);
  aa.diagonal().array() += 1.e-9;
  const Eigen::LDLT<Eigen::MatrixXd> factor(aa);
  if (factor.info() != Eigen::Success || !factor.isPositive()) return false;
  const int kept = dim_ + q.shared;
  const Eigen::MatrixXd ab = q.h.topRightCorner(dim_, kept);
  GnssJointPrior p;
  p.information =
      q.h.bottomRightCorner(kept, kept) - ab.transpose() * factor.solve(ab);
  p.information = .5 * (p.information + p.information.transpose()).eval();
  p.gradient = q.g.tail(kept) - ab.transpose() * factor.solve(q.g.head(dim_));
  if (!p.information.allFinite() || !p.gradient.allFinite()) return false;
  p.anchor.resize(kept);
  p.anchor.head(dim_) = nodes_[1].x.head(dim_);
  if (estimate_arm_) p.anchor.tail<3>() = arm_;
  prior_ = std::move(p);
  nodes_.pop_front();
  return true;
}

std::vector<GnssJointEpoch> Graph::JointEpochs(bool include_priors) const {
  std::vector<GnssJointEpoch> epochs;
  epochs.reserve(nodes_.size());
  if (!include_priors) {
    for (const auto& n : nodes_)
      epochs.push_back(
          {n.measurement, n.x.segment<4>(7), n.x[11], n.clock_reset, {}});
    return epochs;
  }
  // Build all possible left cuts of this bounded graph on a private copy.
  // Each cut contains only older rows. Never reuse a posterior as a prior.
  Graph copy(*this);
  while (!copy.nodes_.empty()) {
    const auto& n = copy.nodes_.front();
    epochs.push_back({n.measurement, n.x.segment<4>(7), n.x[11], n.clock_reset,
                      copy.prior_});
    if (copy.nodes_.size() == 1) break;
    if (!copy.Marginalize()) return {};
  }
  return epochs;
}

bool Graph::Append(Node node) {
  if (node.Time() <= Last().Time()) return false;
  std::vector<State> before;
  const Vector3 before_arm = arm_;
  const int before_rank = arm_rank_;
  const Matrix3 before_projector = arm_projector_;
  for (const auto& n : nodes_) before.push_back(n.x);
  nodes_.push_back(std::move(node));
  if (Optimize() && (nodes_.size() <= capacity_ || Marginalize())) return true;
  nodes_.pop_back();
  arm_ = before_arm;
  arm_rank_ = before_rank;
  arm_projector_ = before_projector;
  for (size_t i = 0; i < before.size(); ++i) nodes_[i].x = before[i];
  return false;
}

bool Graph::Initialize(std::deque<Node> nodes) {
  nodes_ = std::move(nodes);
  prior_.reset();
  if (nodes_.size() < 3 || !Optimize()) return false;
  while (nodes_.size() > capacity_)
    if (!Marginalize()) return false;
  return true;
}
}  // namespace keyframe::gnss
