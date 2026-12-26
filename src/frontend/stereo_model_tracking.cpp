#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>

#include "tiger_vslam/bundle_solver_internal.h"
#include "tiger_vslam/pose_refinement_internal.h"
#include "tiger_vslam/stereo_factor_factory.h"
namespace keyframe {
bool TrackModelPixels(const StereoFactorFactory& costs, StereoFrame& frame,
                      const std::vector<Landmark>& points, const Camera&,
                      PoseDiagnostics* diagnostics, TrackingBudget budget) {
  if (diagnostics) {
    *diagnostics = {};
    diagnostics->inputs = static_cast<int>(frame.observations.size());
  }
  if (frame.observations.size() < 15) return false;
  const auto& model = *costs.geometry()->workingModel();
  const bool monocular = model.monocular();
  std::vector<cv::Point3d> object;
  std::vector<cv::Point2d> pixels;
  for (const auto& feature : frame.observations) {
    Vector3 bearing;
    if (feature.point < 0 ||
        static_cast<size_t>(feature.point) >= points.size() ||
        !points[feature.point].position.allFinite() ||
        !costs.ValidateMeasurement(feature, &bearing))
      return false;
    // Very oblique bearings have an ill-conditioned perspective projection.
    // They still contribute to native-pixel refinement and verification.
    if (bearing.z() <= (monocular ? .2 : 1e-6)) continue;
    const auto& point = points.at(feature.point).position;
    object.emplace_back(point.x(), point.y(), point.z());
    pixels.emplace_back(bearing.x() / bearing.z(), bearing.y() / bearing.z());
  }
  auto pose = frame.pose;
  bool solved = false;
  cv::Mat translation, vector, inliers;
  if (object.size() >= 15) {
    const Camera& camera = model.nominalCamera();
    const double reproj_threshold =
        (monocular ? 2.5 : 1.5) / std::max(camera.fx, camera.fy);
    // A wide KB4 view loses many oblique rays in perspective PnP.
    // Use a four-point minimal sample on RS images. Native pixel
    // refinement below still checks every valid ray, including z <= 0.
    const bool rs = model.rollingShutter();
    solved = cv::solvePnPRansac(object, pixels, cv::Mat::eye(3, 3, CV_64F),
                                cv::Mat(), vector, translation, false,
                                rs ? 320 : 200, reproj_threshold, .999, inliers,
                                rs ? cv::SOLVEPNP_AP3P : cv::SOLVEPNP_EPNP);
    if (diagnostics) diagnostics->ransac_inliers = solved ? inliers.rows : 0;
  }
  const auto inlier = [&](const CameraPose& candidate, const Observation& obs) {
    return costs.InlierForValidatedMeasurement(candidate, obs, points[obs.point],
                                               2.5);
  };
  const auto accepted = [&](const CameraPose& candidate) {
    std::vector<Observation> out;
    for (const auto& obs : frame.observations)
      if (inlier(candidate, obs)) out.push_back(obs);
    return out;
  };
  const auto pnp_pose = [&] {
    cv::Mat rotation;
    cv::Rodrigues(vector, rotation);
    CameraPose hypothesis;
    for (int row = 0; row < 3; ++row) {
      hypothesis.translation[row] = translation.at<double>(row);
      for (int col = 0; col < 3; ++col)
        hypothesis.rotation(row, col) = rotation.at<double>(row, col);
    }
    return hypothesis;
  };
  const auto ransac_pose = solved ? pnp_pose() : frame.pose;
  auto best = accepted(frame.pose);
  if (solved && inliers.rows >= 15) {
    auto candidate = accepted(ransac_pose);
    if (candidate.size() > best.size()) {
      pose = ransac_pose;
      best = std::move(candidate);
    }
  }
  if (best.size() < 15 && object.size() >= 15) {
    // Normalized EPNP consensus can have fewer actual stereo supports than
    // reported left-image inliers. Try one independent fit before giving up;
    // the original noise/weight support gate still decides whether to use it.
    try {
      if (cv::solvePnP(object, pixels, cv::Mat::eye(3, 3, CV_64F), cv::Mat(),
                       vector, translation, false, cv::SOLVEPNP_ITERATIVE)) {
        const auto hypothesis = pnp_pose();
        if (hypothesis.rotation.allFinite() &&
            hypothesis.translation.allFinite() &&
            (hypothesis.rotation.transpose() * hypothesis.rotation -
             Matrix3::Identity())
                    .norm() <= 1e-6 &&
            std::abs(hypothesis.rotation.determinant() - 1) <= 1e-6) {
          auto candidate = accepted(hypothesis);
          if (candidate.size() >= 15) {
            pose = hypothesis;
            best = std::move(candidate);
          }
        }
      }
    } catch (const cv::Exception&) {
      // An ill-conditioned perspective fit can still have a native-pixel seed.
    }
  }
  bool tracked = best.size() >= 15 && RefineTrackingPose(
      costs, pose, best, frame.observations, points, budget, inlier);
  if (!tracked)
    tracked = RecoverTrackingPose(costs, frame, solved ? &ransac_pose : nullptr,
                                  points, budget, inlier, pose, best);
  if (!tracked && model.rollingShutter()) {
    // Residual RS warp and KLT drift can exceed the pixel gate. Retry
    // with twice the radius only in pose recovery. BA stays strict.
    const auto relaxed = [&](const CameraPose& candidate, const Observation& o) {
      return costs.InlierForValidatedMeasurement(candidate, o, points[o.point],
                                                 2.5, 4.);
    };
    tracked = RecoverTrackingPose(costs, frame, solved ? &ransac_pose : nullptr,
                                  points, budget, relaxed, pose, best);
    if (!tracked && frame.pose.rotation.allFinite() &&
        frame.pose.translation.allFinite()) {
      // All observations passed native measurement validation above.
      pose = frame.pose;
      best = frame.observations;
      tracked = RefineTrackingPose(costs, pose, best, frame.observations,
                                   points, budget, relaxed);
    }
  }
  if (!tracked) return false;
  if (diagnostics)
    diagnostics->refined_inliers = static_cast<int>(best.size());
  frame.pose = pose;
  frame.observations.swap(best);
  return true;
}
}  // namespace keyframe
