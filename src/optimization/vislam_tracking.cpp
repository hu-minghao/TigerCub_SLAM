#include "vislam_tracking.h"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "vislam_factors.h"

namespace keyframe::inertial {
CameraPose VisualFallback::Publish(
    int64_t timestamp, const CameraPose& camera_from_visual,
    const std::optional<CameraPose>& camera_from_metric, double increment_scale) {
  if (camera_from_metric)
    visual_from_metric_ = Compose(Inverse(camera_from_visual), *camera_from_metric);
  if (!visual_from_metric_) return camera_from_visual;
  auto next = camera_from_metric ? *camera_from_metric
                                 : Compose(camera_from_visual, *visual_from_metric_);
  if (!camera_from_metric && timestamp > published_ns_ && increment_scale != 1.) {
    // Pivot at the last optical centre. Keep the world origin, camera
    // rotation and physical IMU lever arm independent of monocular scale.
    const Vector3 travel = next.Center() - published_.Center();
    next.translation -= (increment_scale - 1.) * (next.rotation * travel);
    visual_from_metric_ = Compose(Inverse(camera_from_visual), next);
  }
  published_ns_ = timestamp;
  published_ = next;
  return published_;
}

std::optional<CameraPose> VisualFallback::Origin(
    int64_t timestamp, const CameraPose& camera_from_map) const {
  if (!visual_from_metric_ || timestamp != published_ns_) return std::nullopt;
  return Compose(Inverse(published_), camera_from_map);
}

CameraPose VisualFallback::Recenter(int64_t timestamp, const CameraPose& camera_from_map,
                                    const CameraPose& body_from_camera,
                                    const CameraPose& retained) const {
  if (!visual_from_metric_ || timestamp != published_ns_) return retained;
  const Vector3 body_in_map = Compose(body_from_camera, camera_from_map).Center();
  const Vector3 body_in_odom = Compose(body_from_camera, published_).Center();
  return {retained.rotation, body_in_odom - retained.rotation * body_in_map};
}

size_t AppendHistoryTracks(StereoFrame& frame, const LocalMapSnapshot& map,
                           const std::vector<Observation>& matches, size_t limit,
                           const cv::Mat& allowed_mask) {
  const size_t before = frame.observations.size();
  if (before >= limit || matches.empty()) return 0;
  std::unordered_set<int> present;
  for (const auto& o : frame.observations)
    if (const auto* p = map.FindPoint(o.point)) present.insert(p->canonical_id);
  for (auto hit : matches) {
    const auto* p = map.FindPoint(hit.point);
    if (!p || present.count(p->canonical_id) || !std::isfinite(hit.pixel.x) ||
        !std::isfinite(hit.pixel.y))
      continue;
    if (!allowed_mask.empty()) {
      const cv::Point pixel(cvRound(hit.pixel.x), cvRound(hit.pixel.y));
      if (!cv::Rect({}, allowed_mask.size()).contains(pixel) ||
          !allowed_mask.at<uchar>(pixel))
        continue;
    }
    if (std::any_of(frame.observations.begin(), frame.observations.end(),
                    [&](const auto& o) {
                      return cv::norm(o.pixel - hit.pixel) < 2.5;
                    }))
      continue;
    hit.point = p->canonical_id;
    hit.binding.reset();
    frame.observations.push_back(hit);
    present.insert(hit.point);
    if (frame.observations.size() >= limit) break;
  }
  return frame.observations.size() - before;
}

bool CoversMetricRestart(int64_t accepted, int64_t local, int64_t now,
                         bool restarting, std::string_view gate) {
  // Repeated local restarts cannot extend the time since the last
  // accepted metric measurement. A failed trial never refreshes it.
  const auto limit = gate == "inliers" || gate == "support"
                         ? kRestartVelocityNs
                         : kMaxRejectedNs;
  return accepted <= local && (accepted == local || restarting) &&
         now > local && now - accepted <= limit;
}

bool WeakVisualRejection(size_t observations, std::string_view gate,
                         std::string_view failure) {
  return observations < 30 &&
         (failure == "weak_visual" ||
          (failure == "visual_rejected" && (gate == "support" || gate == "inliers")));
}

VislamWindow RetryFromAccepted(const VislamWindow& committed,
                               const BiasMatrix& covariance) {
  VislamWindow trial;
  trial.gravity_magnitude = committed.gravity_magnitude;
  trial.keyframe_capacity = committed.keyframe_capacity;
  trial.recent_full_states = committed.recent_full_states;
  trial.fixed_capacity = committed.fixed_capacity;
  trial.boundary = committed.boundary;
  trial.baseline_center = committed.baseline_center;
  trial.accel_reference = committed.accel_reference;
  auto& anchor = trial.frames.emplace_back(committed.frames.back());
  anchor.RetireInterval();
  anchor.absorbed.clear();
  anchor.visual = {};
  anchor.visual.reference = anchor.state;
  anchor.visual.root.diagonal().setConstant(1e5);
  trial.bias_center = anchor.state.BiasValues();
  trial.restart_covariance = covariance;
  trial.restart_velocity = anchor.state.Velocity();
  trial.restart_speed_sigma = .1;
  return trial;
}

bool CanCoastAfterRejection(int rejected, int64_t since_anchor_ns,
                            const State& anchor, const Preintegration& delta,
                            int64_t max_age_ns) {
  if (rejected != 1 || since_anchor_ns <= 0 || since_anchor_ns > max_age_ns ||
      std::abs(delta.dt - since_anchor_ns * 1.e-9) > 1.e-8)
    return false;
  const Vector3 dv = VislamWindow::Gravity() * delta.dt +
                     anchor.Rotation() * delta.velocity;
  return delta.rotation.angularDistance(Eigen::Quaterniond::Identity()) <= .15 &&
         dv.norm() <= 1.;
}

std::optional<LinearFactor<6>> TrackingPrior(const State& last,
                                           const Preintegration& edge,
                                           const Vector3& gravity) {
  if (!(edge.dt > 0)) return std::nullopt;
  // Marginalize v and biases in covariance space. Taking a sub-block of
  // the information would condition on their true values being known.
  const auto root = edge.information.triangularView<Eigen::Lower>().solve(
      Eigen::Matrix<double, 15, 15>::Identity()).eval();
  Eigen::Matrix<double, 6, 15> pose;
  pose << root.topRows<3>(), root.middleRows<3>(6);
  BiasMatrix j;
  j << edge.bias_jacobian.topRows<3>(), edge.bias_jacobian.bottomRows<3>();
  // Start-state uncertainty is absent from preintegration. Conservative
  // tracking floors for bg, ba, attitude, position and speed respectively.
  j.leftCols<3>() *= .005;
  j.rightCols<3>() *= .1;
  BiasMatrix cov = pose * pose.transpose() + j * j.transpose();
  cov.diagonal().head<3>().array() += .001 * .001;
  cov.diagonal().tail<3>().array() += .002 * .002 + std::pow(.05 * edge.dt, 2);
  if (!cov.allFinite()) return std::nullopt;
  const Eigen::LLT<BiasMatrix> factor(cov);
  if (factor.info() != Eigen::Success) return std::nullopt;
  LinearFactor<6> prior;
  prior.reference = Propagate(last, edge, gravity);
  // Rotation uses a right perturbation at the predicted body. The position
  // innovation in AnchoredCost is in gravity coordinates, unlike delta p.
  BiasMatrix chart = BiasMatrix::Identity();
  chart.bottomRightCorner<3, 3>() = last.Rotation().transpose();
  prior.root = factor.matrixL().solve(chart);
  return prior;
}

double TrackingInnovation(const LinearFactor<6>& prior, const State& state) {
  const Eigen::AngleAxisd dr(prior.reference.Rotation().transpose() * state.Rotation());
  Bias dx;
  dx << dr.axis() * dr.angle(), state.Position() - prior.reference.Position();
  return (prior.root * dx).squaredNorm();
}

TrackingFit RefineTrackingPose(
    const LinearFactor<6>& prior, const WindowGeometry& geometry,
    const CameraPose& local_from_map, const LocalMapSnapshot& map,
    const std::unordered_set<int>& anchors, StereoFrame& frame) {
  TrackingFit result;
  const auto& factory = *geometry.factory;
  std::vector<Vector3> points;
  points.reserve(frame.observations.size());
  for (const auto& o : frame.observations)
    result.anchors += anchors.count(o.point);
  State state = prior.reference;
  ceres::Problem problem;
  problem.AddResidualBlock(PoseAnchorCost(prior), nullptr, state.pose.data());
  for (const auto& o : frame.observations) {
    const auto* point = map.FindPoint(o.point);
    if (!point || !point->position.allFinite()) continue;
    auto& p = points.emplace_back(local_from_map.Transform(geometry.scale * point->position));
    // Prefer landmarks already validated in a joint BA. A new two-view
    // triangulation can assist when old tracks are sparse, at reduced weight.
    const float weight = result.anchors >= 8 && !anchors.count(o.point)
                             ? .25f : 1.f;
    problem.AddResidualBlock(PixelCost(geometry, o),
                             DepthWeightedHuber(2.5, weight * point->depth_information),
                             state.pose.data(), p.data());
    problem.SetParameterBlockConstant(p.data());
  }
  if (points.size() < 8) return result;
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;
  options.max_num_iterations = 5;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  if (!summary.IsSolutionUsable()) return result;
  if (!(TrackingInnovation(prior, state) <= 36.)) return result;
  const auto local_from_camera =
      Compose({state.Rotation(), state.Position()}, geometry.body_from_camera);
  auto candidate = Compose(Inverse(local_from_camera), local_from_map);
  candidate.translation /= geometry.scale;
  size_t before = 0, after = 0, stable_before = 0, stable_after = 0;
  for (const auto& o : frame.observations) {
    const auto* p = map.FindPoint(o.point);
    if (!p) continue;
    if (factory.Inlier(frame.pose, o, {p->position}, 2.5)) {
      ++before;
      stable_before += anchors.count(o.point);
    }
    if (factory.Inlier(candidate, o, {p->position}, 2.5)) {
      ++after;
      stable_after += anchors.count(o.point);
    }
  }
  if (after < 8 || 10 * after < 9 * before || stable_after + 1 < stable_before)
    return result;
  frame.pose = candidate;
  result.used = true;
  return result;
}
}  // namespace keyframe::inertial
