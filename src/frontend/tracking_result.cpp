#include "tiger_vslam/tracking_result.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "tiger_vslam/bundle_solver_internal.h"

namespace keyframe {
namespace {
void ValidateBindingIdentity(const StereoFrame& frame, const Observation& o) {
  if (!o.binding || !o.binding->geometry || !o.binding->noise)
    throw std::invalid_argument("missing tracking observation binding");
  const auto& b = *o.binding;
  const bool raw = b.geometry->kind() == StereoFactorKind::kModelPixel;
  if (b.noise->domain() != (raw ? "raw_sensor_pixel" : "rectified_pixel"))
    throw std::invalid_argument("tracking binding noise domain mismatch");
  if (!b.session || !b.group || !b.track || !b.measurements[0] ||
      (o.right >= 0 && !b.measurements[1]) || b.frame != frame.id ||
      b.timestamp != frame.timestamp)
    throw std::invalid_argument(
        "invalid or stale tracking observation identity");
}
std::vector<ObservationGroupId> UniqueGroups(
    std::vector<ObservationGroupId> groups) {
  groups.erase(std::remove(groups.begin(), groups.end(), 0), groups.end());
  std::sort(groups.begin(), groups.end());
  groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
  return groups;
}
void AddReason(TrackingResult& result, const std::string& reason) {
  if (!result.reason.empty()) result.reason += "; ";
  result.reason += reason;
}
bool ValidPose(const CameraPose& pose) {
  if (!pose.rotation.allFinite() || !pose.translation.allFinite()) return false;
  const Matrix3 gram = pose.rotation.transpose() * pose.rotation;
  return (gram - Matrix3::Identity()).cwiseAbs().maxCoeff() <= 1e-6 &&
         std::abs(pose.rotation.determinant() - 1) <= 1e-6;
}
}  // namespace

std::vector<ObservationGroupId> CaptureTrackingCohort(
    const StereoFrame& frame) {
  std::vector<ObservationGroupId> groups;
  groups.reserve(frame.observations.size());
  for (const auto& observation : frame.observations) {
    ValidateBindingIdentity(frame, observation);
    ValidateObservationMeasurement(observation);
    const auto& binding = *observation.binding;
    const auto& first = *frame.observations.front().binding;
    if (binding.session != first.session ||
        binding.geometry != first.geometry || binding.noise != first.noise)
      throw std::invalid_argument("mixed tracking observation bindings");
    groups.push_back(binding.group);
  }
  return UniqueGroups(std::move(groups));
}

TrackingResult DescribeTrackingWithPointLookup(
    const StereoFrame& frame,
    const std::vector<ObservationGroupId>& input_groups,
    const std::function<Vector3(int)>& point_lookup,
    const StereoFactorFactory& factory, bool success, bool initializing,
    const std::string& failure_reason,
    const std::vector<CrossKeyframeMatch>& temporal_matches) {
  TrackingResult result;
  result.frame = frame;
  result.relocalized = frame.status == "relocalized";
  result.reason = failure_reason;
  auto& quality = result.quality;
  const auto cohort = UniqueGroups(input_groups);
  quality.input_observations = static_cast<int>(cohort.size());
  quality.final_observations = static_cast<int>(frame.observations.size());

  const auto& geometry = factory.geometry();
  const auto& noise = factory.noise();
  const bool bound = geometry && noise;
  if (bound) {
    result.calibration_version = geometry->left().workingCalibrationVersion();
    result.noise_version = noise->version();
  } else {
    AddReason(result,
              "unbound tracking geometry or noise; evidence unavailable");
  }
  const bool valid_pose = ValidPose(frame.pose);
  // Avoid reinterpreting malformed rotations as valid angle-axis parameters.
  const Variables variables(valid_pose ? frame.pose : CameraPose{});
  std::array<bool, 16> cells{};
  std::vector<ObservationGroupId> final_groups;
  std::vector<double> norms;
  final_groups.reserve(frame.observations.size());
  norms.reserve(frame.observations.size());
  double total_squared = 0;
  int total_dof = 0;
  int initialization_support = 0;
  bool residuals_valid = bound && valid_pose && !frame.observations.empty();
  bool invalid_observation = false;
  for (const auto& observation : frame.observations) {
    if (bound) {
      const double x = observation.pixel.x, y = observation.pixel.y;
      const int width = geometry->left().width();
      const int height = geometry->left().height();
      if (std::isfinite(x) && std::isfinite(y) && x >= 0 && y >= 0 &&
          x < width && y < height) {
        const int col = static_cast<int>(4 * x / width);
        const int row = static_cast<int>(4 * y / height);
        cells[row * 4 + col] = true;
      }
    }
    try {
      ValidateBindingIdentity(frame, observation);
      if (bound && (observation.binding->geometry != geometry ||
                    observation.binding->noise != noise))
        throw std::invalid_argument("observation differs from bound factory");
      final_groups.push_back(observation.binding->group);
      const bool stereo =
          std::isfinite(observation.right) && observation.right >= 0 &&
          (factory.kind() == StereoFactorKind::kRectifiedStereo ||
           (std::isfinite(observation.right_y) && observation.right_y >= 0));
      if (bound && stereo) ++quality.stereo_observations;
      if (!bound || !factory.ValidMeasurement(observation))
        throw std::invalid_argument("observation differs from bound factory");
      if (stereo) ++initialization_support;
      if (observation.point < 0 && geometry->workingModel()->monocular())
        continue;
      double squared = 0;
      if (!valid_pose || observation.point < 0 ||
          !factory.TrackingResidualSquared(frame.pose, variables, observation,
                                           point_lookup(observation.point),
                                           squared))
        throw std::invalid_argument("invalid tracking point or projection");
      total_squared += squared;
      total_dof +=
          stereo ? (factory.kind() == StereoFactorKind::kModelPixel ? 4 : 3)
                 : 2;
      norms.push_back(std::sqrt(squared));
    } catch (const std::exception&) {
      residuals_valid = false;
      invalid_observation = true;
    }
  }
  final_groups = UniqueGroups(std::move(final_groups));
  for (auto group : final_groups)
    if (std::binary_search(cohort.begin(), cohort.end(), group))
      ++quality.retained_input_observations;
  if (!cohort.empty())
    quality.inlier_ratio =
        static_cast<double>(quality.retained_input_observations) /
        cohort.size();
  quality.occupied_cells =
      static_cast<int>(std::count(cells.begin(), cells.end(), true));
  quality.image_coverage = quality.occupied_cells / 16.;
  if (residuals_valid && total_dof > 0 && std::isfinite(total_squared)) {
    quality.normalized_rmse = std::sqrt(total_squared / total_dof);
    std::sort(norms.begin(), norms.end());
    const size_t rank = static_cast<size_t>(std::ceil(.95 * norms.size())) - 1;
    quality.mahalanobis_p95 = norms[rank];
  } else {
    AddReason(result, invalid_observation
                          ? "invalid observation, point or projection; "
                            "residual evidence unavailable"
                          : "residual evidence unavailable");
  }

  // Prospective points have no global measurement IDs yet. Keep their
  // evidence separate from the retained, previously mapped cohort.
  const bool recovered = frame.status == "temporal_recovery" &&
                         temporal_matches.size() >= kMinTemporalRecovery;
  const bool supported = initializing ? initialization_support >= 30
                                      : quality.final_observations >= 15 || recovered;
  result.pose_valid = success && valid_pose && supported;
  if (!result.pose_valid) {
    if (!success && failure_reason.empty())
      AddReason(result, "tracking failed");
    if (!valid_pose)
      AddReason(result, "invalid tracking pose (nonfinite or non-rigid)");
    if (!supported) AddReason(result, "insufficient tracking support");
    return result;
  }
  if (initializing) {
    result.state = TrackingState::kInitializing;
    return result;
  }
  if (recovered) {
    result.temporal_matches = temporal_matches;
    result.state = TrackingState::kDegraded;
    AddReason(result, "Three-view recovery");
    return result;
  }
  const bool poor_ratio = !quality.inlier_ratio || *quality.inlier_ratio < .5;
  if (poor_ratio)
    AddReason(result,
              "tracking cohort retention below threshold or unavailable");
  if (quality.occupied_cells < 4)
    AddReason(result, "insufficient image coverage");
  result.state = poor_ratio || quality.occupied_cells < 4 ||
                         !quality.normalized_rmse || !quality.mahalanobis_p95
                     ? TrackingState::kDegraded
                     : TrackingState::kTracking;
  return result;
}
TrackingResult DescribeTracking(
    const StereoFrame& frame,
    const std::vector<ObservationGroupId>& input_groups,
    const std::vector<Landmark>& points, const StereoFactorFactory& factory,
    bool success, bool initializing, const std::string& failure_reason) {
  return DescribeTrackingWithPointLookup(
      frame, input_groups, [&](int id) { return points.at(id).position; },
      factory, success, initializing, failure_reason);
}
}  // namespace keyframe
