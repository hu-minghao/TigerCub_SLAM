#ifndef TIGER_VSLAM_STEREO_FACTOR_FACTORY_H_
#define TIGER_VSLAM_STEREO_FACTOR_FACTORY_H_
#include "tiger_vslam/camera_projection_cost.h"
#include "tiger_vslam/observation_contract.h"
namespace keyframe {
struct TrackingResult;
struct Variables;

class StereoFactorFactory {
 public:
  explicit StereoFactorFactory(
      Camera camera,
      std::shared_ptr<const StereoObservationGeometry> geometry = {},
      SessionId expected_session = 0,
      std::shared_ptr<const ObservationNoise> noise = {});
  std::unique_ptr<ceres::CostFunction> MakeCost(
      const Observation& observation) const;
  // threshold is a legacy pixel gate only for unbound factories. Bound
  // factories use the noise context chi-square confidence and effective DOF.
  bool Inlier(const CameraPose& pose, const Observation& observation,
              const Landmark& point, double threshold) const;
  // Same test as Inlier with the noise chi-square threshold multiplied by
  // `threshold_scale`. Use > 1 only for the last-resort tracking fallback
  // (residual rolling-shutter / fast-motion distortion), never for map or
  // backend consistency checks.
  bool InlierWithScale(const CameraPose& pose, const Observation& observation,
                       const Landmark& point, double threshold_scale) const;
  bool ValidMeasurement(const Observation& observation) const;
  bool Valid(const CameraPose& pose, const Observation& observation,
             const Landmark& point) const;
  StereoFactorKind kind() const {
    return geometry_ ? geometry_->kind() : StereoFactorKind::kRectifiedStereo;
  }
  const std::shared_ptr<const StereoObservationGeometry>& geometry() const {
    return geometry_;
  }

  SessionId session() const { return expected_session_; }
  const std::shared_ptr<const ObservationNoise>& noise() const {
    return noise_;
  }

 private:
  friend class StereoOptimizer;
  friend bool TrackModelPixels(const StereoFactorFactory&, StereoFrame&,
                               const std::vector<Landmark>&, const Camera&,
                               PoseDiagnostics*, TrackingBudget);
  friend bool RecoverTrackingPose(
      const StereoFactorFactory&, const StereoFrame&, const CameraPose*,
      const std::vector<Landmark>&, const TrackingBudget&,
      const std::function<bool(const CameraPose&, const Observation&)>&,
      CameraPose&, std::vector<Observation>&);
  friend TrackingResult DescribeTrackingWithPointLookup(
      const StereoFrame&, const std::vector<ObservationGroupId>&,
      const std::function<Vector3(int)>&, const StereoFactorFactory&, bool,
      bool, const std::string&);
  bool ValidateMeasurement(const Observation& observation,
                           Vector3* left_bearing) const;
  bool InlierForValidatedMeasurement(const CameraPose& pose,
                                     const Observation& observation,
                                     const Landmark& point,
                                     double threshold) const;
  bool InlierForValidatedMeasurementScaled(const CameraPose& pose,
                                           const Observation& observation,
                                           const Landmark& point,
                                           double threshold,
                                           double threshold_scale) const;
  // Requires a bound factory and an observation checked by ValidMeasurement.
  bool TrackingResidualSquared(const CameraPose& pose,
                               const Variables& variables,
                               const Observation& observation,
                               const Vector3& point, double& squared) const;

  Camera camera_;
  std::shared_ptr<const StereoObservationGeometry> geometry_;
  SessionId expected_session_;
  std::shared_ptr<const ObservationNoise> noise_;
  std::shared_ptr<const StereoProjectionCosts> model_costs_;
};
bool TrackModelPixels(const StereoFactorFactory& factory, StereoFrame& frame,
                      const std::vector<Landmark>& points, const Camera& camera,
                      PoseDiagnostics* diagnostics, TrackingBudget budget = {});
}  // namespace keyframe
#endif
