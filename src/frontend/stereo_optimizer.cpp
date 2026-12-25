#include "tiger_vslam/depth_loss.h"
#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "tiger_vslam/bundle_solver.h"
#include "tiger_vslam/bundle_solver_internal.h"
#include "tiger_vslam/local_map_snapshot.h"
#include "tiger_vslam/pose_refinement_internal.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
namespace {
CameraPose PnPPose(const cv::Mat& vector, const cv::Mat& translation) {
  cv::Mat rotation;
  cv::Rodrigues(vector, rotation);
  CameraPose pose;
  for (int row = 0; row < 3; ++row) {
    pose.translation[row] = translation.at<double>(row);
    for (int col = 0; col < 3; ++col)
      pose.rotation(row, col) = rotation.at<double>(row, col);
  }
  return pose;
}

// OpenCV can report a consensus inconsistent with the pose returned after its
// final EPNP fit. Check the same left-image gate independently before Ceres.
bool HasPnPSupport(const Camera& camera, const CameraPose& pose,
                   const std::vector<Observation>& consensus,
                   const std::vector<Landmark>& points) {
  if (!pose.rotation.allFinite() || !pose.translation.allFinite()) return false;
  int support = 0;
  for (const auto& observation : consensus) {
    if (observation.point < 0) continue;
    const Vector3 local = pose.Transform(points.at(observation.point).position);
    if (!local.allFinite() || local.z() <= 0) continue;
    const double u = camera.fx * local.x() / local.z() + camera.cx;
    const double v = camera.fy * local.y() / local.z() + camera.cy;
    if (std::isfinite(u) && std::isfinite(v) &&
        std::hypot(u - observation.pixel.x, v - observation.pixel.y) <= 1.5 &&
        ++support >= 15)
      return true;
  }
  return false;
}

bool IsRigidPose(const CameraPose& pose) {
  if (!pose.rotation.allFinite() || !pose.translation.allFinite()) return false;
  const Matrix3 gram = pose.rotation.transpose() * pose.rotation;
  return (gram - Matrix3::Identity()).cwiseAbs().maxCoeff() <= 1e-6 &&
         std::abs(pose.rotation.determinant() - 1) <= 1e-6;
}

bool HasPriorSupport(const StereoFactorFactory& factory, const CameraPose& pose,
                     const std::vector<Observation>& consensus,
                     const std::vector<Landmark>& points) {
  if (!IsRigidPose(pose)) return false;
  int support = 0;
  for (const auto& observation : consensus)
    if (observation.point >= 0 &&
        factory.Inlier(pose, observation, points.at(observation.point), 2.5) &&
        ++support >= 15)
      return true;
  return false;
}
}  // namespace

StereoOptimizer::StereoOptimizer(
    Camera camera, std::shared_ptr<const StereoFactorFactory> factory,
    TrackingBudget budget)
    : camera_(camera),
      factory_(factory ? std::move(factory)
                       : std::make_shared<StereoFactorFactory>(camera)),
      budget_(budget) {}

namespace {
bool OptimizePoseImpl(const StereoFactorFactory& factory, CameraPose& pose,
                      const std::vector<Observation>& observations,
                      const std::vector<Landmark>& points, int iterations) {
  Variables variables(pose);
  ceres::Problem problem;
  for (const auto& observation : observations) {
    if (observation.point < 0) continue;
    // Ceres holds these blocks constant; it never modifies the shared map.
    double* point =
        const_cast<double*>(points.at(observation.point).position.data());
    problem.AddResidualBlock(
        factory.MakeCost(observation).release(),
        DepthWeightedHuber(1., points.at(observation.point).depth_information),
        variables.data.data(), point);
    problem.SetParameterBlockConstant(point);
  }
  ceres::Solver::Options options;
  options.max_num_iterations = iterations;
  options.linear_solver_type = ceres::DENSE_QR;
  options.num_threads = 1;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  if (!summary.IsSolutionUsable()) return false;
  const auto candidate = variables.Pose();
  if (!IsRigidPose(candidate)) return false;
  pose = candidate;
  return true;
}
}  // namespace

bool RefineTrackingPose(
    const StereoFactorFactory& factory, CameraPose& pose,
    std::vector<Observation>& inliers,
    const std::vector<Observation>& measurements,
    const std::vector<Landmark>& points, const TrackingBudget& budget,
    const std::function<bool(const CameraPose&, const Observation&)>& inlier) {
  if (!OptimizePoseImpl(factory, pose, inliers, points, budget.pose_iterations))
    return false;
  const auto collect = [&](const CameraPose& candidate,
                           std::vector<Observation>& accepted) {
    accepted.clear();
    for (const auto& observation : measurements)
      if (inlier(candidate, observation)) accepted.push_back(observation);
  };
  collect(pose, inliers);
  if (inliers.size() < 15) return false;

  auto candidate = pose;
  if (OptimizePoseImpl(factory, candidate, inliers, points,
                       budget.pose_refine_iterations)) {
    std::vector<Observation> polished;
    polished.reserve(inliers.size());
    collect(candidate, polished);
    // Keep the first pose when refinement reduces verified tracking support.
    if (polished.size() >= inliers.size()) {
      pose = candidate;
      inliers = std::move(polished);
    }
  }
  return true;
}

bool TryRefineInertialPrediction(
    const StereoFactorFactory& factory, StereoFrame& frame,
    const LocalMapSnapshot& snapshot, const TrackingBudget& budget,
    double meters_per_unit, PoseDiagnostics& diagnostics) {
  const auto& prior = frame.pose;
  const size_t inputs = frame.observations.size();
  if (inputs < 60 || !factory.geometry() || !IsRigidPose(prior) ||
      !std::isfinite(meters_per_unit) || meters_per_unit <= 0)
    return false;

  // The pose-only solve holds landmarks fixed. Use observation slots as
  // dense point indices so even sparse global IDs require only O(n) storage.
  auto measured = frame.observations;
  std::vector<Landmark> points;
  points.reserve(inputs);
  std::vector<Observation> support;
  support.reserve(inputs);
  const auto inlier = [&](const CameraPose& pose, const Observation& obs) {
    return factory.Inlier(pose, obs, points[obs.point], 2.5);
  };
  for (auto& obs : measured) {
    const auto* point = snapshot.FindPoint(obs.point);
    if (!point || !factory.ValidMeasurement(obs)) return false;
    obs.point = static_cast<int>(points.size());
    points.push_back({point->position, point->depth_information});
    if (inlier(prior, obs)) support.push_back(obs);
  }
  const size_t minimum = inputs - inputs / 3;
  // A single textured corner cannot constrain a fast rotation reliably.
  // Verify field-of-view coverage before and after the native-pixel fit.
  const auto supported = [&] {
    if (support.size() < minimum) return false;
    const auto& image = factory.geometry()->left();
    std::bitset<16> cells;
    for (const auto& obs : support) {
      const int x = std::clamp(int(4 * obs.pixel.x / image.width()), 0, 3);
      const int y = std::clamp(int(4 * obs.pixel.y / image.height()), 0, 3);
      cells.set(4 * y + x);
    }
    return cells.count() >= 6;
  };
  if (!supported()) return false;

  // Apply the full native-pixel fit and reclassify *all* tracks. Large
  // changes require independent geometric consensus, even with many inliers.
  auto refined = prior;
  if (!RefineTrackingPose(factory, refined, support, measured, points, budget,
                          inlier) ||
      !supported() ||
      meters_per_unit * (refined.Center() - prior.Center()).norm() > .01 ||
      Eigen::AngleAxisd(refined.rotation * prior.rotation.transpose()).angle() >
          .017453292519943295)
    return false;
  for (auto& obs : support) obs.point = frame.observations[obs.point].point;
  diagnostics = {static_cast<int>(inputs), 0, static_cast<int>(support.size())};
  frame.pose = refined;
  frame.observations = std::move(support);
  return true;
}

bool RecoverTrackingPose(
    const StereoFactorFactory& factory, const StereoFrame& frame,
    const CameraPose* pnp, const std::vector<Landmark>& points,
    const TrackingBudget& budget,
    const std::function<bool(const CameraPose&, const Observation&)>& inlier,
    CameraPose& pose, std::vector<Observation>& inliers) {
  if (!factory.geometry()) return false;
  const double gate_scale = factory.geometry()->workingModel()->rollingShutter() ? 16. : 4.;
  const int stereo_dimension = factory.kind() == StereoFactorKind::kModelPixel
                                   ? 4 : 3;
  for (const auto* seed : {&frame.pose, pnp}) {
    if (!seed || !IsRigidPose(*seed)) continue;
    auto refined = *seed;
    const Variables variables(refined);
    std::vector<Observation> cohort;
    for (const auto& obs : frame.observations) {
      if (obs.point < 0) continue;
      const int dimension = obs.right < 0 ? 2 : stereo_dimension;
      const double gate = gate_scale * factory.noise()->ChiSquareThreshold(dimension);
      double squared;
      if (factory.TrackingResidualSquared(refined, variables, obs,
                                          points[obs.point].position, squared) &&
          squared < gate)
        cohort.push_back(obs);
    }
    if (cohort.size() < 15 ||
        !RefineTrackingPose(factory, refined, cohort, frame.observations, points,
                            budget, inlier))
      continue;
    pose = refined;
    inliers = std::move(cohort);
    return true;
  }
  return false;
}

bool StereoOptimizer::TryRefineTrackedPose(StereoFrame& frame,
                                           const std::vector<Landmark>& points,
                                           PoseDiagnostics* diagnostics) const {
  constexpr double kMaxCenterCorrection = .05;
  constexpr double kMaxAngleRadians = .017453292519943295;
  const auto& prior = frame.pose;
  if (!IsRigidPose(prior)) return false;

  // Anchor alignment adjusts measurements on a cohort that has just passed
  // robust tracking. A substantial loss of support requires a fresh RANSAC.
  const size_t inputs = frame.observations.size();
  const size_t minimum_support = std::max<size_t>(15, inputs - inputs / 10);
  std::vector<Observation> prior_inliers;
  prior_inliers.reserve(inputs);
  const auto inlier = [&](const CameraPose& pose, const Observation& obs) {
    return factory_->InlierForValidatedMeasurement(pose, obs, points[obs.point],
                                                   2.5);
  };
  for (const auto& observation : frame.observations) {
    if (!factory_->ValidMeasurement(observation)) return false;
    if (inlier(prior, observation)) prior_inliers.push_back(observation);
  }
  if (prior_inliers.size() < minimum_support) return false;

  auto refined = prior;
  if (!OptimizePoseImpl(*factory_, refined, prior_inliers, points,
                        std::min(3, budget_.pose_refine_iterations)) ||
      !IsRigidPose(refined) ||
      (refined.Center() - prior.Center()).norm() > kMaxCenterCorrection ||
      Eigen::AngleAxisd(refined.rotation * prior.rotation.transpose()).angle() >
          kMaxAngleRadians) {
    return false;
  }

  std::vector<Observation> accepted;
  accepted.reserve(inputs);
  for (const auto& observation : frame.observations)
    if (inlier(refined, observation)) accepted.push_back(observation);
  if (accepted.size() < prior_inliers.size()) return false;
  frame.pose = refined;
  frame.observations = std::move(accepted);
  if (diagnostics)
    *diagnostics = {static_cast<int>(inputs), 0,
                    static_cast<int>(frame.observations.size())};
  return true;
}

bool StereoOptimizer::Track(StereoFrame& frame,
                            const std::vector<Landmark>& points,
                            PoseDiagnostics* diagnostics) const {
  if (factory_->kind() == StereoFactorKind::kModelPixel)
    return TrackModelPixels(*factory_, frame, points, camera_, diagnostics,
                            budget_);
  for (const auto& o : frame.observations)
    if (!factory_->ValidMeasurement(o)) return false;
  if (diagnostics) {
    *diagnostics = {};
    diagnostics->inputs = static_cast<int>(frame.observations.size());
  }
  if (frame.observations.size() < 15) return false;
  const CameraPose original_pose = frame.pose;
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> pixels;
  std::vector<int> mapped_indices;
  std::vector<Observation> candidates;
  for (size_t i = 0; i < frame.observations.size(); ++i) {
    const auto& feature = frame.observations[i];
    if (feature.point < 0) { candidates.push_back(feature); continue; }
    if (static_cast<size_t>(feature.point) >= points.size()) return false;
    const auto& point = points[feature.point].position;
    if (!point.allFinite()) return false;
    object.emplace_back(point.x(), point.y(), point.z());
    pixels.emplace_back(feature.pixel.x, feature.pixel.y);
    mapped_indices.push_back(static_cast<int>(i));
  }
  if (object.size() < 15) return false;
  cv::Mat translation(3, 1, CV_64F), vector, inliers;
  // Initialize each RANSAC hypothesis independently. OpenCV's iterative
  // extrinsic-guess path can return a pose inconsistent with its own inliers
  // in close-range scenes. Ceres performs the subsequent nonlinear refinement.
  const bool solved = cv::solvePnPRansac(
      object, pixels, camera_.Matrix(), cv::Mat(), vector, translation, false,
      200, 1.5, .999, inliers, cv::SOLVEPNP_EPNP);
  if (diagnostics) diagnostics->ransac_inliers = inliers.rows;
  const auto ransac_pose = solved ? PnPPose(vector, translation) : original_pose;
  auto pose = ransac_pose;
  std::vector<Observation> accepted;
  const auto inlier = [&](const CameraPose& candidate, const Observation& obs) {
    return obs.point >= 0 && factory_->InlierForValidatedMeasurement(
                                 candidate, obs, points[obs.point], 2.5);
  };
  const auto try_consensus = [&] {
    if (!solved || inliers.rows < 15) return false;
    for (int row = 0; row < inliers.rows; ++row)
      accepted.push_back(frame.observations[mapped_indices[inliers.at<int>(row)]]);
    if (!HasPnPSupport(camera_, pose, accepted, points)) {
      if (HasPriorSupport(*factory_, original_pose, accepted, points)) {
        pose = original_pose;
      } else {
        object.clear();
        pixels.clear();
        for (const auto& observation : accepted) {
          const auto& point = points.at(observation.point).position;
          object.emplace_back(point.x(), point.y(), point.z());
          pixels.emplace_back(observation.pixel.x, observation.pixel.y);
        }
        if (!cv::solvePnP(object, pixels, camera_.Matrix(), cv::Mat(), vector,
                          translation, false, cv::SOLVEPNP_ITERATIVE))
          return false;
        pose = PnPPose(vector, translation);
        if (!HasPnPSupport(camera_, pose, accepted, points)) return false;
      }
    }
    return RefineTrackingPose(*factory_, pose, accepted, frame.observations,
                              points, budget_, inlier);
  };
  if (!try_consensus() &&
      !RecoverTrackingPose(*factory_, frame, solved ? &ransac_pose : nullptr,
                           points, budget_, inlier, pose, accepted)) {
    if (!factory_->geometry() ||
        !factory_->geometry()->workingModel()->rollingShutter()) return false;
    const auto relaxed = [&](const CameraPose& candidate, const Observation& obs) {
      return obs.point >= 0 && factory_->InlierForValidatedMeasurement(
          candidate, obs, points[obs.point], 2.5, 4.);
    };
    if (!RecoverTrackingPose(*factory_, frame, solved ? &ransac_pose : nullptr,
                             points, budget_, relaxed, pose, accepted))
      return false;
  }
  if (diagnostics)
    diagnostics->refined_inliers = static_cast<int>(accepted.size());
  accepted.insert(accepted.end(), candidates.begin(), candidates.end());
  frame.pose = pose;
  frame.observations.swap(accepted);
  return true;
}

bool StereoOptimizer::Bundle(
    std::vector<StereoFrame>& frames, std::vector<Landmark>& points,
    const std::vector<int>& keyframes, int window, int iterations,
    const std::function<void()>& checkpoint, BundleTiming* timing,
    std::optional<std::chrono::steady_clock::time_point> deadline) const {
  using Clock = std::chrono::steady_clock;
  const auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start)
        .count();
  };
  if (timing) *timing = {};
  if (keyframes.size() < 2 || iterations <= 0) return false;
  const auto build_started = timing ? Clock::now() : Clock::time_point{};
  const auto budget_expired = [&] {
    if (!deadline || Clock::now() < *deadline) return false;
    if (timing) timing->build_ms = elapsed_ms(build_started);
    return true;
  };
  if (budget_expired()) return false;
  const int begin = std::max(0, static_cast<int>(keyframes.size()) - window);
  std::unordered_map<int, int> slot_of_point;
  std::vector<int> slot_points;
  std::vector<Vector3> positions;
  std::vector<std::vector<std::pair<int, Observation>>> features(
      keyframes.size());
  // The window keyframes take free pose blocks and contribute observations.
  for (size_t i = begin; i < keyframes.size(); ++i) {
    if (budget_expired()) return false;
    const auto& frame = frames[keyframes[i]];
    for (const auto& feature : frame.observations) {
      if (feature.point < 0) continue;
      const auto [it, inserted] = slot_of_point.emplace(
          feature.point, static_cast<int>(positions.size()));
      if (inserted) {
        slot_points.push_back(feature.point);
        positions.push_back(points[feature.point].position);
      }
      features[i].emplace_back(it->second, feature);
    }
  }
  // Older keyframes stay constant and constrain only the shared points.
  for (int i = 0; i < begin; ++i) {
    if (budget_expired()) return false;
    const auto& frame = frames[keyframes[i]];
    for (const auto& feature : frame.observations) {
      if (feature.point < 0) continue;
      const auto it = slot_of_point.find(feature.point);
      if (it == slot_of_point.end()) continue;
      features[i].emplace_back(it->second, feature);
    }
  }
  WindowBundleData data;
  data.poses.reserve(keyframes.size());
  for (int keyframe : keyframes) data.poses.push_back(frames[keyframe].pose);
  data.features = std::move(features);
  data.positions = std::move(positions);
  data.depth_information.reserve(slot_points.size());
  for (int id : slot_points)
    data.depth_information.push_back(points[id].depth_information);
  bool any_stereo = false;
  for (size_t i = begin; i < keyframes.size() && !any_stereo; ++i)
    for (const auto& observation : frames[keyframes[i]].observations)
      if (observation.right >= 0) { any_stereo = true; break; }
  data.deterministic = !any_stereo;
  data.fixed_count =
      any_stereo ? begin + 1 : std::max(2, begin + 1);
  const double window_build_ms = timing ? elapsed_ms(build_started) : 0;
  const auto result =
      SolveWindowBundle(*factory_, data, iterations, checkpoint, deadline);
  if (timing) {
    *timing = result.timing;
    timing->build_ms += window_build_ms;
  }
  if (!result.usable) throw std::runtime_error(result.error);
  if (!result.timing.solver_started) return false;
  const auto postprocess_started =
      timing ? std::chrono::steady_clock::now()
             : std::chrono::steady_clock::time_point{};
  bool changed = false;
  for (size_t i = begin; i < keyframes.size(); ++i) {
    auto& pose = frames[keyframes[i]].pose;
    changed |= pose.rotation != data.poses[i].rotation ||
               pose.translation != data.poses[i].translation;
    pose = data.poses[i];
  }
  for (size_t slot = 0; slot < slot_points.size(); ++slot) {
    auto& position = points[slot_points[slot]].position;
    changed |= position != data.positions[slot];
    position = data.positions[slot];
  }
  for (size_t i = begin; i < keyframes.size(); ++i) {
    auto& frame = frames[keyframes[i]];
    auto& mask = result.keep_mask[i];
    auto& features = frame.observations;
    const auto before = features.size();
    features.erase(std::remove_if(features.begin(), features.end(),
                                  [&](const Observation& feature) {
                                    const auto it = mask.find(feature.point);
                                    return it != mask.end() && !it->second;
                                  }),
                   features.end());
    changed |= features.size() != before;
  }
  if (timing) timing->postprocess_ms += elapsed_ms(postprocess_started);
  return changed;
}

}  // namespace keyframe
