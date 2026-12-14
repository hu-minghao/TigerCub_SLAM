#include "tiger_vslam/observation_contract.h"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <utility>
namespace keyframe {
namespace {
std::atomic<uint64_t> next_id{1};
uint64_t NewId() { return next_id.fetch_add(1, std::memory_order_relaxed); }
bool Same(const CameraModel& a, const CameraModel& b) {
  auto x = a.calibration(), y = b.calibration();
  return x.projection == y.projection && x.width == y.width &&
         x.height == y.height && x.intrinsics == y.intrinsics &&
         x.distortion == y.distortion;
}
void Require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}
bool PositiveCovariance(const Eigen::Matrix2d& covariance) {
  if (!covariance.allFinite()) return false;
  const double scale = covariance.cwiseAbs().maxCoeff();
  if (!(scale > 0)) return false;
  // Normalize before factoring so representable subnormal variances remain
  // valid, while a propagated covariance that lost a dimension is omitted.
  const Eigen::LLT<Eigen::Matrix2d> factor(covariance / scale);
  return factor.info() == Eigen::Success &&
         (factor.matrixL().toDenseMatrix().diagonal().array() > 0).all();
}
}  // namespace
SessionId NewObservationSession() { return NewId(); }
StereoObservationGeometry::StereoObservationGeometry(
    Camera camera, std::shared_ptr<const StereoModelContext> physical,
    std::shared_ptr<const StereoModelContext> working, ImageGeometry left,
    ImageGeometry right)
    : camera_(camera),
      physical_(std::move(physical)),
      working_(std::move(working)),
      left_(std::move(left)),
      right_(std::move(right)) {
  Require(physical_ && working_, "missing observation model");
  Require(physical_->monocular() == working_->monocular(),
          "inconsistent observation modalities");
  Require(left_.domain() == right_.domain() &&
              left_.cameraId() != right_.cameraId() &&
              left_.sourceCameraId() != right_.sourceCameraId(),
          "inconsistent image domains or camera identities");
  for (int i = 0; i < 2; ++i) {
    const auto& image = i ? right_ : left_;
    const auto& source = i ? physical_->rig().right() : physical_->rig().left();
    const auto& model = i ? working_->rig().right() : working_->rig().left();
    const auto& physical_body =
        i ? physical_->bodyFromRight() : physical_->bodyFromLeft();
    const auto& working_body =
        i ? working_->bodyFromRight() : working_->bodyFromLeft();
    const Eigen::Matrix3d rotation =
        physical_body.topLeftCorner<3, 3>().transpose() *
        working_body.topLeftCorner<3, 3>();
    Require(image.calibrationVersion() == physical_->fingerprint() &&
                image.workingCalibrationVersion() == working_->fingerprint() &&
                Same(image.sourceModel(), source) &&
                Same(image.workingModel(), model) &&
                image.sourceFromWorkingRotation().isApprox(rotation, 1e-8),
            "image calibration/model/rotation mismatch");
  }
  if (kind() == StereoFactorKind::kModelPixel)
    Require(physical_->fingerprint() == working_->fingerprint(),
            "raw geometry must preserve physical context");
  else {
    Require(working_->legacyCompatible() || working_->monocular(),
            "rectified geometry requires legacy stereo model");
    const auto& nominal = working_->nominalCamera();
    const std::array<double, 5> supplied{camera_.fx, camera_.fy, camera_.cx,
                                         camera_.cy, camera_.baseline};
    const std::array<double, 5> expected{nominal.fx, nominal.fy, nominal.cx,
                                         nominal.cy, nominal.baseline};
    // Rectification/extrinsic arithmetic may round at the last few bits.
    // Check each parameter independently without replacing legacy values.
    for (size_t i = 0; i < supplied.size(); ++i)
      Require(std::isfinite(supplied[i]) && std::isfinite(expected[i]) &&
                  std::abs(supplied[i] - expected[i]) <=
                      1e-9 * std::max({1., std::abs(supplied[i]),
                                       std::abs(expected[i])}),
              "legacy Camera differs from rectified working calibration");
  }
}
ObservationPublisher::ObservationPublisher(
    SessionId session,
    std::shared_ptr<const StereoObservationGeometry> geometry,
    std::shared_ptr<const ObservationNoise> noise)
    : session_(session),
      geometry_(std::move(geometry)),
      noise_(std::move(noise)) {
  Require(session_ && geometry_, "publisher requires session and geometry");
  const bool raw = geometry_->kind() == StereoFactorKind::kModelPixel;
  if (!noise_) noise_ = DefaultObservationNoise(raw);
  Require(noise_->domain() == (raw ? "raw_sensor_pixel" : "rectified_pixel"),
          "noise coordinate domain differs from observation geometry");
}
void ObservationPublisher::Stamp(StereoFrame& frame, double left_exposure,
                                 double right_exposure) {
  std::array<double, 2> exposure{left_exposure, right_exposure};
  for (double value : exposure)
    Require(std::isfinite(value) && value >= 0, "invalid exposure");
  // Validate the complete batch before publishing any new binding.
  for (const auto& o : frame.observations)
    if (o.binding) {
      const auto& b = *o.binding;
      Require(
          b.session == session_ && b.geometry == geometry_ && b.noise == noise_,
          "foreign observation binding");
      if (b.frame == frame.id) {
        Require(b.timestamp == frame.timestamp, "same-frame timestamp drift");
        for (int i = 0; i < 2; ++i)
          Require(exposure[i] == 0 || b.exposure_seconds[i] == 0 ||
                      exposure[i] == b.exposure_seconds[i],
                  "same-frame exposure drift");
      }
    }
  for (auto& o : frame.observations) {
    if (o.binding && o.binding->frame == frame.id) {
      const auto& old = o.binding->exposure_seconds;
      if ((old[0] == 0 && exposure[0] != 0) ||
          (old[1] == 0 && exposure[1] != 0)) {
        auto updated = *o.binding;
        for (int i = 0; i < 2; ++i)
          if (old[i] == 0) updated.exposure_seconds[i] = exposure[i];
        o.binding = std::make_shared<const ObservationBinding>(std::move(updated));
      }
      continue;
    }
    const TrackId track = o.binding ? o.binding->track : NewId();
    o.binding = std::make_shared<const ObservationBinding>(
        ObservationBinding{session_,
                           frame.id,
                           frame.timestamp,
                           NewId(),
                           track,
                           {NewId(), NewId()},
                           exposure,
                           geometry_,
                           noise_});
  }
}
void ValidateObservationMeasurement(const Observation& o) {
  Require(
      bool(o.binding) && bool(o.binding->geometry) && bool(o.binding->noise),
      "observation requires geometry and noise binding");
  const auto& b = *o.binding;
  const auto& g = *b.geometry;
  Require(b.noise->domain() == (g.kind() == StereoFactorKind::kModelPixel
                                    ? "raw_sensor_pixel"
                                    : "rectified_pixel"),
          "noise coordinate domain differs from observation geometry");
  Require(std::isfinite(o.pixel.x) && std::isfinite(o.pixel.y) &&
              std::isfinite(o.right) && std::isfinite(o.right_y) &&
              std::isfinite(o.weight) && o.weight > 0,
          "invalid measurement");
  const bool right = o.right >= 0, right_v = o.right_y >= 0;
  Require(!g.workingModel()->monocular() || !right,
          "monocular geometry has no right measurement");
  Require(!right_v || right, "right v without u");
  Require(g.kind() != StereoFactorKind::kModelPixel || right == right_v,
          "raw stereo requires both right coordinates");
  // Unit weight leaves the immutable covariance already validated by its
  // noise model unchanged. Other weights still need a representability check.
  if (o.weight == 1.f) return;
  // Validate the actual representable effective covariance exactly as the
  // descriptor does, without source mappings or derivative calculations.
  for (int i = 0; i < (right ? 2 : 1); ++i) {
    const Eigen::Matrix2d effective =
        b.noise->BaseCovariance(i != 0) / o.weight / o.weight;
    const Eigen::LLT<Eigen::Matrix2d> factor(effective);
    Require(effective.allFinite() && factor.info() == Eigen::Success &&
                (factor.matrixL().toDenseMatrix().diagonal().array() > 0).all(),
            "effective pixel covariance is not finite positive definite");
  }
}
StereoMeasurementGroup DescribeObservation(const Observation& o) {
  ValidateObservationMeasurement(o);
  const auto& b = *o.binding;
  const auto& g = *b.geometry;
  const bool right = o.right >= 0, right_v = o.right_y >= 0;
  StereoMeasurementGroup out{
      b.session,
      b.frame,
      b.group,
      b.track,
      o.point >= 0 ? std::optional<int>(o.point) : std::nullopt,
      {},
      g.kind(),
      o.weight,
      b.noise->version(),
      g.kind() == StereoFactorKind::kRectifiedStereo ? 3 : (right ? 4 : 2),
      right ? (g.kind() == StereoFactorKind::kRectifiedStereo ? 3 : 4) : 2};
  for (int i = 0; i < (right ? 2 : 1); ++i) {
    const auto& image = i ? g.right() : g.left();
    out.measurements.push_back({b.measurements[i], image.cameraId(), image.id(),
                                image.workingCalibrationVersion(),
                                image.domain(), b.timestamp,
                                b.exposure_seconds[i], image.sourceCameraId(),
                                i ? Eigen::Vector2d(o.right, o.right_y)
                                  : Eigen::Vector2d(o.pixel.x, o.pixel.y),
                                static_cast<uint8_t>(i && !right_v ? 1 : 3), 0,
                                std::nullopt, 0, std::nullopt, std::nullopt});
    auto& measurement = out.measurements.back();
    measurement.factor_components =
        i && g.kind() == StereoFactorKind::kRectifiedStereo ? 1 : 3;
    const Eigen::Matrix2d effective =
        b.noise->BaseCovariance(i != 0) / o.weight / o.weight;
    measurement.u_variance = effective(0, 0);
    if (measurement.valid_components != 3) continue;
    measurement.covariance = effective;
    SourcePixelEstimate source;
    if (image.ToSourcePixelWithJacobian(measurement.pixel, source.pixel,
                                        source.jacobian)) {
      source.covariance =
          source.jacobian * effective * source.jacobian.transpose();
      source.calibration_version = image.calibrationVersion();
      source.provenance = image.domain() == MeasurementDomain::kRawSensorPixel
                              ? SourcePixelProvenance::kRawIdentity
                              : SourcePixelProvenance::kDerivedFromWorking;
      if (PositiveCovariance(source.covariance))
        measurement.source = std::move(source);
    }
    BearingEstimate bearing;
    if (image.WorkingBearingWithJacobian(measurement.pixel, bearing.direction,
                                         bearing.jacobian)) {
      bearing.covariance =
          bearing.jacobian * effective * bearing.jacobian.transpose();
      Eigen::Matrix<double, 3, 2> tangent;
      tangent.col(0) = bearing.direction.unitOrthogonal();
      tangent.col(1) = bearing.direction.cross(tangent.col(0));
      const Eigen::Matrix2d tangent_covariance =
          tangent.transpose() * bearing.covariance * tangent;
      if (bearing.covariance.allFinite() &&
          PositiveCovariance(tangent_covariance))
        measurement.bearing = std::move(bearing);
    }
  }
  return out;
}
}  // namespace keyframe
