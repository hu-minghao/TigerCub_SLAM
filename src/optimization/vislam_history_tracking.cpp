#include "vislam_history_tracking.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

#include "vislam_projection.h"

namespace keyframe::inertial {
namespace {
Matrix3 Skew(const Vector3& p) {
  Matrix3 cross;
  cross << 0., -p.z(), p.y(), p.z(), 0., -p.x(), -p.y(), p.x(), 0.;
  return cross;
}
}  // namespace

HistoryPrior HistoryMotionPrior(const Preintegration& delta,
                                const Matrix3& world_from_body,
                                const CameraPose& bc) {
  using Motion = Eigen::Matrix<double, 9, 9>;
  using Pose = Eigen::Matrix<double, 6, 6>;
  // The whitening factor is lower triangular in (theta, v, p, bg, ba).
  // Its leading inverse gives the *marginal* covariance root, including
  // correlations induced by the acceleration and gyro measurements.
  const Motion root = delta.information.topLeftCorner<9, 9>()
      .triangularView<Eigen::Lower>().solve(Motion::Identity());
  Motion cov = root * root.transpose();
  // Allow uncertainty in the history anchor. This is a local prediction
  // model, never a second IMU factor in the subsequent joint solve.
  const double dt = delta.dt;
  Bias sigma;
  sigma << .0005, .0005, .0005, .06, .06, .06;
  const auto bias = (delta.bias_jacobian * sigma.asDiagonal()).eval();
  cov.noalias() += bias * bias.transpose();
  cov.topLeftCorner<3, 3>().diagonal().array() += .0005 * .0005;
  constexpr double v = .06 * .06;
  cov.block<3, 3>(3, 3).diagonal().array() += v;
  cov.block<3, 3>(3, 6).diagonal().array() += v * dt;
  cov.block<3, 3>(6, 3).diagonal().array() += v * dt;
  cov.bottomRightCorner<3, 3>().diagonal().array() += v * dt * dt + .001 * .001;

  // The SO(3) error is a right increment in body j. The v,p errors
  // are in body i. Include camera lever-arm motion when changing basis.
  const Matrix3 i_from_j = delta.rotation.toRotationMatrix();
  const Matrix3 world_from_i = world_from_body * i_from_j.transpose();
  Pose a = Pose::Zero(), pose_cov;
  a.topLeftCorner<3, 3>() = -bc.rotation;
  a.bottomLeftCorner<3, 3>() = -i_from_j * Skew(bc.translation) * bc.rotation;
  a.bottomRightCorner<3, 3>() = -i_from_j * bc.rotation;
  pose_cov << cov.topLeftCorner<3, 3>(), cov.topRightCorner<3, 3>(),
              cov.bottomLeftCorner<3, 3>(), cov.bottomRightCorner<3, 3>();
  Eigen::Matrix<double, 3, 6> cross;
  cross << cov.block<3, 3>(3, 0), cov.block<3, 3>(3, 6);
  const Pose weighted = pose_cov.ldlt().solve(a);
  return {a.transpose() * weighted, world_from_i * cross * weighted};
}

TrackingPairs RecentPairs(const ViewProjection& camera,
                          const std::vector<StereoFrame>& views,
                          const std::vector<Landmark>& points,
                          const std::vector<int>& ids,
                          const std::vector<size_t>& support) {
  TrackingPairs pairs;
  if (views.size() < 2) return pairs;
  const auto& current = views.back();
  // Turnover during fast motion often leaves only a pair of views in the
  // last joint fit. Require transverse baseline and subpixel agreement.
  std::unordered_map<int, Vector3> rays;
  for (auto it = views.rbegin(); it != views.rend() && it - views.rbegin() < 4; ++it) {
    const Vector3 center = it->pose.Center();
    for (const auto& o : it->observations) {
      if (support.at(o.point) != 2 || o.weight < .5f) continue;
      const auto& x = points[o.point].position;
      const Vector3 q = it->pose.Transform(x);
      if (camera.Depth(q) < .3 || !(camera.Error(q, o.pixel) <= 1.)) continue;
      if (&*it == &current) {
        rays.emplace(o.point, (x - center).normalized());
      } else if (const auto j = rays.find(o.point); j != rays.end() &&
                 j->second.cross((x - center).normalized()).squaredNorm() >= .0016) {
        pairs.emplace(ids[o.point], x);
      }
    }
  }
  return pairs;
}

// Between joint updates, solve a small conditional tracking problem in
// the latest metric map. These pose estimates are starting values, never
// residuals in the next joint solve. Unseen landmarks cannot vote here.
State TrackMetric(const ViewProjection& camera, const State& prediction,
                  const Preintegration& delta, const CameraPose& bc,
                  const std::unordered_map<int, Vector3>& points,
                  const StereoFrame& frame, const State& fallback,
                  HistoryTracking* tracking, const TrackingPairs* pairs,
                  double max_inertial_s) {
  if (tracking) *tracking = {"transport", 0};
  if (!(delta.dt > 0.) || delta.dt > 1.5) return fallback;
  if (pairs && !pairs->empty()) {
    size_t mature = 0;
    for (const auto& o : frame.observations)
      if (points.count(o.point) && ++mature >= 30) {
        pairs = nullptr;
        break;
      }
  }
  if (points.empty() && (!pairs || pairs->empty())) return fallback;
  const CameraPose initial = Inverse(Compose(CameraPose{prediction.Rotation(), prediction.Position()}, bc));
  using Step = Eigen::Matrix<double, 6, 1>;
  const auto prior = HistoryMotionPrior(delta, prediction.Rotation(), bc);
  Step x = Step::Zero();
  size_t inliers = 0, provisional = 0;
  for (int it = 0; it < 4; ++it) {
    Eigen::Matrix<double, 6, 6> h = prior.information;
    Step b = prior.information * x;
    inliers = provisional = 0;
    for (const auto& o : frame.observations) {
      const bool young = pairs && !points.count(o.point);
      const auto& candidates = young ? *pairs : points;
      const auto point = candidates.find(o.point);
      if (point == candidates.end()) continue;
      const Vector3 p = initial.Transform(point->second);
      const Vector3 q = p + x.head<3>().cross(p) + x.tail<3>();
      if (camera.Depth(p) < .3 || camera.Depth(q) < .3) continue;
      Eigen::Matrix<double, 2, 3> projection;
      Eigen::Vector2d uv;
      if (!camera.LeftJacobian(q, uv, projection)) continue;
      const Eigen::Vector2d residual =
          uv - Eigen::Vector2d(o.pixel.x, o.pixel.y);
      const double error = residual.norm();
      if (error > (it == 0 ? 28. : (it == 1 ? 7. : 3.))) continue;
      if (error < 2.5) {
        ++inliers;
        provisional += young;
      }
      const auto accumulate = [&](const Eigen::Vector2d& e) {
        Eigen::Matrix<double, 2, 6> j;
        j.rightCols<3>() = projection;
        j.leftCols<3>().noalias() = -projection * Skew(p);
        const double w = (young ? .25 : 1.) * o.weight * o.weight /
                         (1.44 * std::max(1., e.norm()));
        h.noalias() += w * j.transpose() * j;
        b.noalias() += w * j.transpose() * e;
      };
      accumulate(residual);
      if (o.right >= 0 && (!camera.raw() || o.right_y >= 0) &&
          camera.RightJacobian(q, uv, projection)) {
        // Rectification provides horizontal disparity only. Native
        // fisheye pairs supply two independent pixel coordinates.
        Eigen::Vector2d right(uv.x() - o.right, 0.);
        if (camera.raw())
          right.y() = uv.y() - o.right_y;
        else
          projection.row(1).setZero();
        if (right.norm() < (it == 0 ? 12. : 3.)) accumulate(right);
      }
    }
    const Step step = h.ldlt().solve(b);
    x -= step;
    if (step.norm() < 1.e-5) break;
  }
  if (tracking) {
    tracking->inliers = inliers;
    tracking->pair_inliers = provisional;
  }
  if (inliers - provisional + provisional / 4 < 10 || !x.allFinite() || x.head<3>().norm() > .025 ||
      x.tail<3>().norm() > .3) {
    // A stale inertial extrapolation can be far from both the current
    // local VI state and the last publication. It must not seed the next
    // history anchor after visual verification failed.
    if (delta.dt > max_inertial_s ||
        (prediction.Position() - fallback.Position()).norm() < .3)
      return fallback;
    if (tracking) tracking->mode = "inertial";
    return prediction;
  }
  if (tracking) tracking->mode = "pixels";
  Matrix3 r = Matrix3::Identity();
  if (x.head<3>().norm() > 1.e-12)
    r = Eigen::AngleAxisd(x.head<3>().norm(), x.head<3>().normalized())
            .toRotationMatrix();
  const Matrix3 back = initial.rotation.transpose() * r.transpose();
  const Matrix3 rotation = back * initial.rotation * prediction.Rotation();
  const Vector3 shift =
      -back * x.tail<3>() + (prediction.Rotation() - rotation) * bc.translation;
  State result = prediction;
  result.SetPose(rotation, prediction.Position() + shift);
  result.Velocity() += prior.velocity_gain * x;
  return result;
}
}  // namespace keyframe::inertial
