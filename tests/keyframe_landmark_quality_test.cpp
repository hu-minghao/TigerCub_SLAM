#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "tiger_vslam/landmark_quality.h"
#include "tiger_vslam/stereo_factor_factory.h"

using namespace keyframe;
namespace {
void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void Near(double actual, double expected, const char* message,
          double tolerance = 1e-8) {
  Check(std::isfinite(actual) &&
            std::abs(actual - expected) <= tolerance * std::max(1., expected),
        message);
}
std::shared_ptr<const StereoObservationGeometry> Geometry(
    const std::shared_ptr<const StereoModelContext>& context, bool raw) {
  ImageGeometrySpec left;
  left.camera_id = raw ? 0 : 2;
  left.source_camera_id = 0;
  left.domain = raw ? MeasurementDomain::kRawSensorPixel
                    : MeasurementDomain::kRectifiedPixel;
  left.source_model = left.working_model =
      MakeCameraModel(context->rig().left().calibration());
  left.calibration_version = left.working_calibration_version =
      context->fingerprint();
  left.processing_version = "quality-test";
  auto right = left;
  right.camera_id = raw ? 1 : 3;
  right.source_camera_id = 1;
  right.source_model = right.working_model =
      MakeCameraModel(context->rig().right().calibration());
  return std::make_shared<StereoObservationGeometry>(
      context->nominalCamera(), context, context, ImageGeometry(left),
      ImageGeometry(right));
}
struct Fixture {
  std::shared_ptr<const StereoObservationGeometry> geometry;
  std::shared_ptr<const ObservationNoise> noise;
  SessionId session = NewObservationSession();
  StereoFactorFactory factory;
  Fixture(std::shared_ptr<const StereoModelContext> context, bool raw,
          StereoNoiseConfig config = {})
      : geometry(Geometry(context, raw)),
        noise(std::make_shared<ObservationNoise>(
            config, raw ? "raw_sensor_pixel" : "rectified_pixel")),
        factory(geometry->camera(), geometry, session, noise) {}
  Observation Measure(const Vector3& point, float weight = 1) const {
    Eigen::Vector2d left, right;
    const auto& rig = geometry->workingModel()->rig();
    Check(rig.ProjectLeft(point, left) && rig.ProjectRight(point, right),
          "fixture projection");
    StereoFrame frame;
    frame.observations = {{0,
                           {float(left.x()), float(left.y())},
                           float(right.x()),
                           float(right.y()),
                           weight}};
    ObservationPublisher(session, geometry, noise).Stamp(frame);
    return frame.observations.front();
  }
};
std::shared_ptr<const StereoModelContext> Pinhole(double baseline = .2) {
  return std::make_shared<StereoModelContext>(
      Camera{200, 240, 320, 240, baseline}, 640, 480);
}
std::shared_ptr<const StereoModelContext> Wide(bool mixed) {
  CameraCalibration left{CameraProjection::kKannalaBrandt4,
                         1280,
                         960,
                         {180, 190, 640, 480},
                         {.01, .001, 0, 0}};
  auto right = left;
  right.intrinsics = {175, 185, 630, 470};
  if (mixed) {
    right.projection = CameraProjection::kRadTan;
    right.distortion = {.01, -.002, .001, -.001};
  }
  Eigen::Matrix4d body_left = Eigen::Matrix4d::Identity();
  auto body_right = body_left.eval();
  body_right.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(.12, Vector3::UnitY()).toRotationMatrix();
  body_right.topRightCorner<3, 1>() = Vector3(.2, .03, .01);
  return std::make_shared<StereoModelContext>(left, right, body_left,
                                              body_right);
}
// Independent pixel covariance: no production whitening or factor derivatives.
Eigen::Matrix2d Covariance(const PixelNoiseConfig& config) {
  Eigen::Matrix2d result;
  const double cross = config.sigma_u * config.sigma_v * config.correlation;
  result << config.sigma_u * config.sigma_u, cross, cross,
      config.sigma_v * config.sigma_v;
  return result;
}
double RawOracle(const Fixture& f, const Vector3& point, float weight,
                 bool pinhole) {
  Eigen::Matrix<double, 4, 3> projection;
  if (pinhole) {
    // The rectified pinhole rig has right coordinate x-b, with an independent
    // right v. This analytic oracle deliberately does not call MakeCost.
    const double x = point.x(), y = point.y(), z = point.z();
    const double b = f.geometry->camera().baseline;
    projection << 200 / z, 0, -200 * x / (z * z), 0, 240 / z,
        -240 * y / (z * z), 200 / z, 0, -200 * (x - b) / (z * z), 0, 240 / z,
        -240 * y / (z * z);
  } else {
    const auto& rig = f.geometry->workingModel()->rig();
    for (int col = 0; col < 3; ++col) {
      Vector3 plus = point, minus = point;
      plus[col] += 1e-5;
      minus[col] -= 1e-5;
      Eigen::Vector2d lp, rp, lm, rm;
      Check(rig.ProjectLeft(plus, lp) && rig.ProjectRight(plus, rp) &&
                rig.ProjectLeft(minus, lm) && rig.ProjectRight(minus, rm),
            "finite difference oracle projections");
      projection.col(col).head<2>() = (lp - lm) / 2e-5;
      projection.col(col).tail<2>() = (rp - rm) / 2e-5;
    }
  }
  Eigen::Matrix4d pixels = Eigen::Matrix4d::Zero();
  pixels.topLeftCorner<2, 2>() = Covariance(f.noise->config().left);
  pixels.bottomRightCorner<2, 2>() = Covariance(f.noise->config().right);
  const Matrix3 information = weight * weight * projection.transpose() *
                              pixels.ldlt().solve(projection);
  const Vector3 gradient = point.normalized();
  return std::sqrt(gradient.dot(information.ldlt().solve(gradient)));
}
void RectifiedDisparityAndScaling() {
  StereoNoiseConfig config;
  config.left = {2, 3, .4};
  config.right = {4, 9, -.3};
  Fixture f(Pinhole(), false, config);
  const Vector3 point(.2, .1, 4);
  const auto observation = f.Measure(point, .5f);
  auto quality = EvaluateLandmarkQuality(f.factory, observation, point);
  Check(quality.available(), "rectified quality missing");
  Check(quality.dof == 3 && quality.inlier, "rectified DOF/inlier");
  Near(quality.distance, 4, "rectified z distance");
  const double sigma = 16 / (200 * .2) * std::sqrt(4 + 16) / .5;
  Near(quality.sigma, sigma, "independent disparity uncertainty");
  Near(quality.relative_sigma, sigma / 4, "relative uncertainty");
  Check(quality.weak_depth, "weak depth diagnostic");
  Near(quality.chi_square_threshold, f.noise->ChiSquareThreshold(3),
       "noise confidence DOF threshold");
  Near(quality.squared_error, 0, "exact pinhole residual");
  const Vector3 left_ray(.05, .025, 1), right_ray(0, .025, 1);
  Near(quality.parallax_radians,
       std::acos(left_ray.normalized().dot(right_ray.normalized())),
       "measured ray parallax");
  auto changed = observation;
  changed.right_y += 100;
  Near(EvaluateLandmarkQuality(f.factory, changed, point).sigma, sigma,
       "derived rectified right v was counted");
  Near(EvaluateLandmarkQuality(f.factory, f.Measure(point), point).sigma,
       sigma / 2, "patch square root information applied once");
  auto doubled = config;
  doubled.left.sigma_u *= 2;
  doubled.left.sigma_v *= 2;
  doubled.right.sigma_u *= 2;
  doubled.right.sigma_v *= 2;
  Fixture noisier(Pinhole(), false, doubled), wider(Pinhole(.4), false, config);
  Near(EvaluateLandmarkQuality(noisier.factory, noisier.Measure(point, .5f),
                               point)
           .sigma,
       2 * sigma, "noise two scaling");
  Near(EvaluateLandmarkQuality(wider.factory, wider.Measure(point, .5f), point)
           .sigma,
       sigma / 2, "baseline two scaling");
  const Vector3 far(.4, .2, 8);
  Near(EvaluateLandmarkQuality(f.factory, f.Measure(far, .5f), far).sigma,
       4 * sigma, "depth squared scaling");
  changed = observation;
  changed.pixel.x += 60;
  const auto outlier = EvaluateLandmarkQuality(f.factory, changed, point);
  Check(outlier.available() && !outlier.inlier,
        "single residual must not erase conditional covariance");
  Near(outlier.sigma, sigma, "residual cannot modify conditional precision");
  Check(observation.pixel.x == 330 && point.z() == 4,
        "quality evaluation mutated inputs");
}
void RawNoiseAndModels() {
  StereoNoiseConfig config{{2, 5, .8}, {4, 3, .8}, .99};
  Fixture raw(Pinhole(), true, config);
  const Vector3 point(.7, .3, 4);
  auto quality =
      EvaluateLandmarkQuality(raw.factory, raw.Measure(point, .7f), point);
  Check(quality.available() && quality.dof == 4 && quality.inlier,
        "raw quality dimensions");
  Near(quality.distance, point.norm(), "raw range instead of z");
  Near(quality.sigma, RawOracle(raw, point, .7f, true),
       "independent analytic correlated projection oracle");
  auto displaced = raw.Measure(point, .7f);
  displaced.pixel.x += 60;
  const auto outlier = EvaluateLandmarkQuality(raw.factory, displaced, point);
  Check(outlier.available() && !outlier.inlier,
        "raw outlier must retain conditional covariance");
  Near(outlier.sigma, quality.sigma, "raw residual changed covariance");
  auto independent = config;
  independent.left.correlation = independent.right.correlation = 0;
  Fixture diagonal(Pinhole(), true, independent);
  const auto uncorrelated = EvaluateLandmarkQuality(
      diagonal.factory, diagonal.Measure(point, .7f), point);
  Check(std::abs(uncorrelated.sigma - quality.sigma) > .01,
        "correlation fixture must change propagated precision");
  for (bool mixed : {false, true}) {
    Fixture wide(Wide(mixed), true, config);
    const Vector3 p = mixed ? Vector3(.7, .2, 4) : Vector3(2, .2, -.4);
    quality = EvaluateLandmarkQuality(wide.factory, wide.Measure(p, .7f), p);
    Check(quality.available() && quality.inlier && quality.dof == 4,
          "actual KB rear bearing or mixed rig rejected");
    Near(quality.distance, p.norm(), "wide range");
    Near(quality.sigma, RawOracle(wide, p, .7f, false),
         "wide finite difference covariance oracle", 1e-6);
    const auto& rig = wide.geometry->workingModel()->rig();
    const Vector3 right_direction =
        (rig.rotation() * p + rig.translation()).normalized();
    Near(quality.parallax_radians,
         std::acos(
             p.normalized().dot(rig.rotation().transpose() * right_direction)),
         "rotated rig parallax in common frame", 1e-6);
    if (!mixed) {
      const auto opposite = wide.Measure(-p);
      auto wrong = wide.Measure(p);
      wrong.pixel = opposite.pixel;
      Check(EvaluateLandmarkQuality(wide.factory, wrong, p).reason ==
                LandmarkQualityReason::kNonpositiveRange,
            "wrong left measured-ray direction accepted");
      wrong = wide.Measure(p);
      wrong.right = opposite.right;
      wrong.right_y = opposite.right_y;
      Check(EvaluateLandmarkQuality(wide.factory, wrong, p).reason ==
                LandmarkQualityReason::kNonpositiveRange,
            "wrong right measured-ray direction accepted");
    }
  }
}
void Unavailable(const LandmarkQuality& quality, LandmarkQualityReason reason) {
  if (quality.available() || quality.reason != reason)
    throw std::runtime_error(std::string("incorrect unavailable reason: ") +
                             LandmarkQualityReasonName(quality.reason) +
                             ", expected " + LandmarkQualityReasonName(reason));
  Check(std::isnan(quality.sigma) && std::isnan(quality.relative_sigma) &&
            !quality.weak_depth,
        "unavailable covariance claimed bogus precision");
}
void MissingAndInvalid() {
  Fixture f(Pinhole(), true);
  const Vector3 point(.2, .1, 4);
  const auto measured = f.Measure(point);
  auto mono = measured;
  mono.right = mono.right_y = -1;
  auto quality = EvaluateLandmarkQuality(f.factory, mono, point);
  Unavailable(quality, LandmarkQualityReason::kMonocular);
  Check(quality.dof == 2, "mono independent DOF");
  auto invalid = measured;
  invalid.binding.reset();
  Unavailable(EvaluateLandmarkQuality(f.factory, invalid, point),
              LandmarkQualityReason::kInvalidMeasurement);
  StereoFactorFactory legacy(f.geometry->camera());
  Unavailable(EvaluateLandmarkQuality(legacy, measured, point),
              LandmarkQualityReason::kInvalidMeasurement);
  Fixture foreign(Pinhole(), true);
  Unavailable(EvaluateLandmarkQuality(foreign.factory, measured, point),
              LandmarkQualityReason::kInvalidMeasurement);
  invalid = measured;
  invalid.pixel.x = std::numeric_limits<float>::quiet_NaN();
  Unavailable(EvaluateLandmarkQuality(f.factory, invalid, point),
              LandmarkQualityReason::kInvalidMeasurement);
  invalid = measured;
  invalid.weight = 0;
  Unavailable(EvaluateLandmarkQuality(f.factory, invalid, point),
              LandmarkQualityReason::kInvalidMeasurement);
  invalid = measured;
  invalid.right_y = -1;
  Unavailable(EvaluateLandmarkQuality(f.factory, invalid, point),
              LandmarkQualityReason::kInvalidMeasurement);
  Vector3 nonfinite = point;
  nonfinite.x() = std::numeric_limits<double>::infinity();
  Unavailable(EvaluateLandmarkQuality(f.factory, measured, nonfinite),
              LandmarkQualityReason::kNonfinite);
  Unavailable(EvaluateLandmarkQuality(f.factory, measured, Vector3::Zero()),
              LandmarkQualityReason::kInvalidGeometry);
  for (bool raw : {false, true}) {
    Fixture tiny(Pinhole(1e-10), raw), regular(Pinhole(), raw);
    auto mono_measurement = regular.Measure(point);
    mono_measurement.right = mono_measurement.right_y = -1;
    const auto monocular =
        EvaluateLandmarkQuality(regular.factory, mono_measurement, point);
    Unavailable(monocular, LandmarkQualityReason::kMonocular);
    Check(monocular.dof == 2, "raw/rectified monocular DOF");
    Check(
        !EvaluateLandmarkQuality(regular.factory, regular.Measure(point), point)
             .weak_depth,
        "well constrained point mislabeled weak");
    Unavailable(
        EvaluateLandmarkQuality(tiny.factory, tiny.Measure(point), point),
        LandmarkQualityReason::kDegenerate);
    const Vector3 far(0, 0, 1e8);
    Unavailable(
        EvaluateLandmarkQuality(regular.factory, regular.Measure(far), far),
        LandmarkQualityReason::kDegenerate);
  }
  Fixture fish(Wide(false), true);
  const auto& rig = fish.geometry->workingModel()->rig();
  const Vector3 epipole = -.5 * rig.rotation().transpose() * rig.translation();
  Unavailable(
      EvaluateLandmarkQuality(fish.factory, fish.Measure(epipole), epipole),
      LandmarkQualityReason::kDegenerate);
  Fixture rectified(Pinhole(), false);
  Unavailable(EvaluateLandmarkQuality(rectified.factory,
                                      rectified.Measure(point), -point),
              LandmarkQualityReason::kNonpositiveRange);
}
void TemporalEvidence() {
  Fixture f(Pinhole(), false);
  const Vector3 point(0., 0., 20.);
  DepthEvidence evidence;
  auto add = [&](double x, bool bad = false) {
    CameraPose pose;
    pose.translation.x() = -x;
    auto pixel = f.Measure(pose.Transform(point));
    if (bad) pixel.pixel.x += 20;
    evidence.Add(f.factory, pose, pixel, point);
  };
  for (int i = 0; i < 20; ++i) add(0.);
  add(.5);
  add(1., true);
  Check(evidence.Information(.2f) == .2f,
        "Repeated or outlying pixels promoted a weak point");
  add(1.);
  Check(evidence.Information(.2f) == 1.f,
        "Three independent inlier bearings failed to mature depth");
  Check(DepthEvidence{}.Information(.8f) == .8f,
        "Empty window demoted an earlier solution");
}
void Reasons() {
  using Reason = LandmarkQualityReason;
  const std::pair<Reason, const char*> reasons[] = {
      {Reason::kAvailable, "available"},
      {Reason::kUnknownBirth, "unknown_birth"},
      {Reason::kNoReference, "no_reference"},
      {Reason::kNoInlierReference, "no_inlier_reference"},
      {Reason::kMonocular, "monocular"},
      {Reason::kInvalidMeasurement, "invalid_measurement"},
      {Reason::kInvalidGeometry, "invalid_geometry"},
      {Reason::kNonpositiveRange, "nonpositive_range"},
      {Reason::kDegenerate, "degenerate"},
      {Reason::kNonfinite, "nonfinite"}};
  for (const auto& reason : reasons)
    Check(std::strcmp(LandmarkQualityReasonName(reason.first), reason.second) ==
              0,
          "reason serialization");
}
}  // namespace
int main() {
  int failures = 0;
  for (auto test : {RectifiedDisparityAndScaling, RawNoiseAndModels,
                    MissingAndInvalid, TemporalEvidence, Reasons}) {
    try {
      test();
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      ++failures;
    }
  }
  return failures ? 1 : 0;
}
