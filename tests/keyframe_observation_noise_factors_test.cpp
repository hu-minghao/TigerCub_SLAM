#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "tiger_vslam/bundle_solver_internal.h"
#include "tiger_vslam/stereo_factor_factory.h"
using namespace keyframe;
namespace {
void Check(bool b, const char* message) {
  if (!b) throw std::runtime_error(message);
}
template <class F>
void Reject(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid contract accepted");
}
std::shared_ptr<const StereoObservationGeometry> Geometry(bool raw = true) {
  Camera c{200, 200, 320, 240, .2};
  auto context = std::make_shared<StereoModelContext>(c, 640, 480);
  auto model = MakeCameraModel(context->rig().left().calibration());
  ImageGeometrySpec l;
  l.camera_id = raw ? 0 : 2;
  l.source_camera_id = 0;
  l.domain = raw ? MeasurementDomain::kRawSensorPixel
                 : MeasurementDomain::kRectifiedPixel;
  l.source_model = model;
  l.working_model = model;
  l.calibration_version = context->fingerprint();
  l.working_calibration_version = context->fingerprint();
  l.processing_version = "test";
  auto r = l;
  r.camera_id = raw ? 1 : 3;
  r.source_camera_id = 1;
  return std::make_shared<StereoObservationGeometry>(
      c, context, context, ImageGeometry(l), ImageGeometry(r));
}

void Whiten(bool raw, bool stereo) {
  auto g = Geometry(raw);
  StereoNoiseConfig cfg;
  cfg.left = {2, 3, .4};
  cfg.right = {4, 5, -.3};
  auto noise = std::make_shared<ObservationNoise>(
      cfg, raw ? "raw_sensor_pixel" : "rectified_pixel");
  auto session = NewObservationSession();
  StereoFrame frame;
  frame.observations = {
      {0, {331, 246}, stereo ? 318.f : -1.f, stereo ? 244.f : -1.f, .7f}};
  ObservationPublisher(session, g, noise).Stamp(frame);
  auto o = frame.observations[0];
  StereoFactorFactory factory(g->camera(), g, session, noise);
  auto cost = factory.MakeCost(o);
  auto inner =
      raw ? StereoProjectionCosts(g->workingModel()).MakeCost(o)
          : std::unique_ptr<ceres::CostFunction>(BundleCost(g->camera(), o));
  const int n = cost->num_residuals();
  // The legacy rectified reference uses a zero-padded third row for left-only
  // observations. Allocate all reference rows, then compare the active ones.
  const int reference_rows = inner->num_residuals();
  Check(n == (stereo ? (raw ? 4 : 3) : 2), "measurement dimension");
  double pose[6] = {.02, -.01, .03, .03, .02, .01}, point[3] = {.2, .1, 4};
  const double* args[] = {pose, point};
  Eigen::VectorXd actual(n), original(reference_rows);
  std::vector<double> jp(n * 6), jx(n * 3);
  std::vector<double> ip(reference_rows * 6), ix(reference_rows * 3);
  double* js[] = {jp.data(), jx.data()};
  double* is[] = {ip.data(), ix.data()};
  Check(cost->Evaluate(args, actual.data(), js), "whitened evaluate");
  Check(inner->Evaluate(args, original.data(), is), "inner evaluate");
  // Independent lower-triangular inverse oracle, not production W.
  Eigen::MatrixXd w = Eigen::MatrixXd::Identity(n, n);
  auto block = [&](int row, const PixelNoiseConfig& c) {
    const double t = std::sqrt(1 - c.correlation * c.correlation);
    w(row, row) = 1 / c.sigma_u;
    w(row + 1, row) = -c.correlation / (c.sigma_u * t);
    w(row + 1, row + 1) = 1 / (c.sigma_v * t);
  };
  block(0, cfg.left);
  if (raw && stereo) block(2, cfg.right);
  if (!raw && stereo) w(2, 2) = 1 / cfg.right.sigma_u;
  Check((actual - w * original.head(n)).norm() < 1e-11,
        "anisotropic correlated whitening/weight once");
  using Rows =
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Check((Eigen::Map<Rows>(jp.data(), n, 6) -
         w * Eigen::Map<Rows>(ip.data(), reference_rows, 6).topRows(n))
                .norm() < 1e-10,
        "pose Jacobian whitening");
  Check((Eigen::Map<Rows>(jx.data(), n, 3) -
         w * Eigen::Map<Rows>(ix.data(), reference_rows, 3).topRows(n))
                .norm() < 1e-10,
        "point Jacobian whitening");
  for (int b = 0; b < 2; ++b) {
    double* partial[] = {b == 0 ? jp.data() : nullptr,
                         b == 1 ? jx.data() : nullptr};
    Check(cost->Evaluate(args, actual.data(), partial), "partial Jacobian");
    for (int col = 0; col < (b ? 3 : 6); ++col) {
      double* values = b ? point : pose;
      const double old = values[col];
      Eigen::VectorXd plus(n), minus(n);
      values[col] = old + 1e-6;
      Check(cost->Evaluate(args, plus.data(), nullptr), "plus");
      values[col] = old - 1e-6;
      Check(cost->Evaluate(args, minus.data(), nullptr), "minus");
      values[col] = old;
      for (int row = 0; row < n; ++row)
        Check(std::abs((plus[row] - minus[row]) / 2e-6 -
                       (b ? jx[row * 3 + col] : jp[row * 6 + col])) < 1e-4,
              "finite difference Jacobian");
    }
  }
  double* none[] = {nullptr, nullptr};
  Check(cost->Evaluate(args, actual.data(), none), "null Jacobian blocks");
  auto foreign = std::make_shared<ObservationNoise>(cfg, noise->domain());
  Check(!StereoFactorFactory(g->camera(), g, session, foreign)
             .ValidMeasurement(o),
        "noise pointer identity");
  Reject([&] {
    StereoFactorFactory bad(g->camera(), g, session,
                            DefaultObservationNoise(!raw));
  });
  auto twice_cfg = cfg;
  twice_cfg.left.sigma_u *= 2;
  twice_cfg.left.sigma_v *= 2;
  twice_cfg.right.sigma_u *= 2;
  twice_cfg.right.sigma_v *= 2;
  auto twice_noise =
      std::make_shared<ObservationNoise>(twice_cfg, noise->domain());
  auto twice_frame = frame;
  twice_frame.observations[0].binding.reset();
  ObservationPublisher(session, g, twice_noise).Stamp(twice_frame);
  Eigen::VectorXd half(n);
  StereoFactorFactory(g->camera(), g, session, twice_noise)
      .MakeCost(twice_frame.observations[0])
      ->Evaluate(args, half.data(), nullptr);
  Check((half - actual / 2).norm() < 1e-10 &&
            std::abs(half.squaredNorm() - actual.squaredNorm() / 4) < 1e-9,
        "sigma two scaling");
  auto invalid = o;
  auto tiny = std::make_shared<ObservationNoise>(
      StereoNoiseConfig{{1e-150, 1e-150, 0}, {1, 1, 0}, .95}, noise->domain());
  auto tiny_frame = frame;
  tiny_frame.observations[0].binding.reset();
  tiny_frame.observations[0].weight = std::numeric_limits<float>::max();
  ObservationPublisher(session, g, tiny).Stamp(tiny_frame);
  Check(!StereoFactorFactory(g->camera(), g, session, tiny)
             .ValidMeasurement(tiny_frame.observations[0]),
        "underflow effective covariance accepted");
}
void Gate(bool raw, bool stereo) {
  auto g = Geometry(raw);
  auto session = NewObservationSession();
  StereoFrame f;
  f.observations = {
      {0, {330, 245}, stereo ? 320.f : -1.f, stereo ? 245.f : -1.f, .5f}};
  ObservationPublisher(session, g).Stamp(f);
  StereoFactorFactory factory(g->camera(), g, session);
  Landmark point{Vector3(.2, .1, 4)};
  auto o = f.observations[0];
  const int dof = stereo ? (raw ? 4 : 3) : 2;
  const double boundary =
      std::sqrt(DefaultObservationNoise(raw)->ChiSquareThreshold(dof)) /
      o.weight;
  o.pixel.x = float(330 + .999 * boundary);
  Check(factory.Inlier({}, o, point, .00001), "chi square below boundary");
  o.pixel.x = float(330 + 1.001 * boundary);
  Check(!factory.Inlier({}, o, point, 1e10), "chi square above boundary");
  o.pixel.x = 330;
  auto bad = point;
  bad.position.z() = -4;
  Check(!factory.Inlier({}, o, bad, 1e10), "invalid projection accepted");
  bad.position.x() = std::numeric_limits<double>::quiet_NaN();
  Check(!factory.Inlier({}, o, bad, 1e10), "nonfinite projection accepted");
}
void Legacy() {
  Camera c{200, 200, 320, 240, .2};
  Observation o{0, {332, 246}, 321, 245, .7f};
  StereoFactorFactory legacy(c);
  auto old = std::unique_ptr<ceres::CostFunction>(BundleCost(c, o));
  auto current = legacy.MakeCost(o);
  double pose[6] = {.01, .02, -.01, .03, -.02, .01}, p[3] = {.2, .1, 4};
  const double* args[] = {pose, p};
  double a[3], b[3], aj[18], bj[18];
  double* ja[] = {aj, nullptr};
  double* jb[] = {bj, nullptr};
  Check(old->Evaluate(args, a, ja) && current->Evaluate(args, b, jb),
        "legacy evaluation");
  Check(
      std::memcmp(a, b, sizeof(a)) == 0 && std::memcmp(aj, bj, sizeof(aj)) == 0,
      "legacy numerical equivalence");
  for (double threshold : {1., 2.5, 10.})
    Check(legacy.Inlier({}, o, {Vector3(.2, .1, 4)}, threshold) ==
              BundleInlier(c, {}, o, {Vector3(.2, .1, 4)}, threshold),
          "legacy gate");
}
}  // namespace
int main() {
  for (bool raw : {false, true})
    for (bool stereo : {false, true}) {
      Whiten(raw, stereo);
      Gate(raw, stereo);
    }
  Legacy();
}
