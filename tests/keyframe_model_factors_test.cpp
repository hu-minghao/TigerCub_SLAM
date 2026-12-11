#include <stdexcept>

#include "tiger_vslam/bundle_solver_internal.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/stereo_factor_factory.h"
using namespace keyframe;
namespace {
void Check(bool b, const char* m) {
  if (!b) throw std::runtime_error(m);
}
template <class F>
void Reject(F f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::exception&) {
    rejected = true;
  }
  Check(rejected, "invalid accepted");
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
}  // namespace
void Jacobian(ceres::CostFunction& cost, bool rear = false) {
  double pose[6] = {.02, -.01, .03, .03, .02, .01},
         point[3] = {rear ? 2. : .2, .1, rear ? -.4 : 4.};
  const double* args[] = {pose, point};
  int n = cost.num_residuals();
  std::vector<double> r(n), jp(n * 6), jx(n * 3);
  double* j[] = {jp.data(), jx.data()};
  Check(cost.Evaluate(args, r.data(), j), "evaluate failed");
  for (int block = 0; block < 2; ++block)
    for (int col = 0; col < (block ? 3 : 6); ++col) {
      double* v = block ? point : pose;
      double old = v[col];
      std::vector<double> plus(n), minus(n);
      v[col] = old + 1e-6;
      Check(cost.Evaluate(args, plus.data(), nullptr), "plus failed");
      v[col] = old - 1e-6;
      Check(cost.Evaluate(args, minus.data(), nullptr), "minus failed");
      v[col] = old;
      for (int row = 0; row < n; ++row)
        Check(std::abs((plus[row] - minus[row]) / 2e-6 -
                       (block ? jx[row * 3 + col] : jp[row * 6 + col])) < 1e-4,
              "Jacobian mismatch");
    }
}
void WideAngleAndGrouping() {
  CameraCalibration fish{CameraProjection::kKannalaBrandt4,
                         1280,
                         960,
                         {180, 190, 640, 480},
                         {.01, .001, 0, 0}};
  auto right = fish;
  right.intrinsics = {175, 185, 630, 470};
  Eigen::Matrix4d a = Eigen::Matrix4d::Identity(), b = a;
  b.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(.12, Vector3::UnitY()).toRotationMatrix();
  b.topRightCorner<3, 1>() = Vector3(.2, .03, .01);
  auto ctx = std::make_shared<StereoModelContext>(fish, right, a, b);
  ImageGeometrySpec l;
  l.camera_id = 0;
  l.source_camera_id = 0;
  l.source_model = l.working_model = MakeCameraModel(fish);
  l.calibration_version = l.working_calibration_version = ctx->fingerprint();
  l.processing_version = "wide";
  auto r = l;
  r.camera_id = r.source_camera_id = 1;
  r.source_model = r.working_model = MakeCameraModel(right);
  auto g = std::make_shared<StereoObservationGeometry>(
      ctx->nominalCamera(), ctx, ctx, ImageGeometry(l), ImageGeometry(r));
  auto s = NewObservationSession();
  ObservationPublisher pub(s, g);
  StereoFactorFactory factory(g->camera(), g, s);
  Vector3 point(2, .2, -.4);
  Eigen::Vector2d lp, rp;
  Check(ctx->rig().ProjectLeft(point, lp) && ctx->rig().ProjectRight(point, rp),
        "wide projection");
  StereoFrame f;
  f.observations = {
      {0, {float(lp.x()), float(lp.y())}, float(rp.x()), float(rp.y())}};
  pub.Stamp(f);
  auto o = f.observations[0];
  Check(factory.Valid({}, o, {point}) && factory.Inlier({}, o, {point}, .001),
        "negative z wrongly clipped");
  auto cost = factory.MakeCost(o);
  Jacobian(*cost);
  Jacobian(*cost, true);
  double pose[6] = {};
  const double* args[] = {pose, point.data()};
  double residuals[4];
  Check(cost->Evaluate(args, residuals, nullptr), "negative z residual");
  for (double value : residuals)
    Check(std::abs(value) < 1e-4, "extrinsics direction");
  auto outside = o;
  outside.right = 1000000;
  Check(!factory.ValidMeasurement(outside), "out of model domain accepted");
  o.pixel.x += 3;
  o.right_y += 4;
  ceres::Problem problem;
  auto block =
      problem.AddResidualBlock(factory.MakeCost(o).release(),
                               new ceres::HuberLoss(1), pose, point.data());
  Check(problem.NumResidualBlocks() == 1 && problem.NumResiduals() == 4,
        "group split or duplicate");
  Check(problem.GetLossFunctionForResidualBlock(block) != nullptr,
        "missing grouped robust loss");
  double value;
  Check(problem.Evaluate(ceres::Problem::EvaluateOptions(), &value, nullptr,
                         nullptr, nullptr),
        "robust evaluate");
  Check(std::abs(value - 4.5) < 1e-3, "Huber must act on entire 4D group");
  std::vector<Landmark> rear_points;
  StereoFrame rear_frame;
  for (int i = 0; i < 24; ++i) {
    Vector3 p(2 + .03 * (i % 6), .05 * (i / 6 - 2), -.4 - .01 * i);
    rear_points.push_back({p});
    Eigen::Vector2d lpx, rpx;
    Check(ctx->rig().ProjectLeft(p, lpx) && ctx->rig().ProjectRight(p, rpx),
          "rear scene projection");
    rear_frame.observations.push_back(
        {i, {float(lpx.x()), float(lpx.y())}, float(rpx.x()), float(rpx.y())});
  }
  pub.Stamp(rear_frame);
  PoseDiagnostics diagnostics;
  Check(StereoOptimizer(g->camera(),
                        std::make_shared<StereoFactorFactory>(factory))
            .Track(rear_frame, rear_points, &diagnostics),
        "rear bearings lost in PnP filter");
  Check(diagnostics.ransac_inliers == 0 && diagnostics.refined_inliers == 24,
        "rear bearings must use full model refinement");
}
int main() {
  WideAngleAndGrouping();
  auto rect = Geometry(false);
  for (int field = 0; field < 5; ++field) {
    auto mismatch = rect->camera();
    double* values[] = {&mismatch.fx, &mismatch.fy, &mismatch.cx, &mismatch.cy,
                        &mismatch.baseline};
    *values[field] += field == 4 ? .1 : 200;
    Reject([&] { StereoFactorFactory bad(mismatch, rect); });
  }
  auto rounded = rect->camera();
  rounded.fx += 1e-10;
  StereoFrame rect_frame;
  rect_frame.observations = {{0, {330, 245}, 320}};
  auto session = NewObservationSession();
  ObservationPublisher(session, rect).Stamp(rect_frame);
  StereoFactorFactory tolerant(rounded, rect, session);
  auto tolerant_cost = tolerant.MakeCost(rect_frame.observations[0]);
  double tolerant_pose[6] = {}, tolerant_point[3] = {1, 0, 4};
  const double* tolerant_args[] = {tolerant_pose, tolerant_point};
  double tolerant_residual[3], original_residual[3];
  Check(tolerant_cost->Evaluate(tolerant_args, tolerant_residual, nullptr),
        "tolerant legacy eval");
  std::unique_ptr<ceres::CostFunction> original_tolerant(
      BundleCost(rounded, rect_frame.observations[0]));
  original_tolerant->Evaluate(tolerant_args, original_residual, nullptr);
  Check(tolerant_residual[0] == original_residual[0],
        "factory replaced original Camera values");
  StereoFactorFactory raw_placeholder(Camera{}, Geometry());
  Check(raw_placeholder.kind() == StereoFactorKind::kModelPixel,
        "raw placeholder rejected");
  auto g = Geometry();
  auto s = NewObservationSession();
  ObservationPublisher pub(s, g);
  StereoFrame f;
  f.observations = {{0, {330, 245}, 320, 245}};
  pub.Stamp(f);
  StereoFactorFactory raw(g->camera(), g, s), legacy(g->camera());
  auto o = f.observations[0];
  auto c = raw.MakeCost(o);
  Check(c->num_residuals() == 4, "raw dimension");
  Jacobian(*c);
  auto lc = legacy.MakeCost(o);
  Check(lc->num_residuals() == 3, "legacy dimension");
  Jacobian(*lc);
  double pose[6] = {}, point[3] = {.2, .1, 4};
  const double* a[] = {pose, point};
  double r[4], q[4];
  Check(c->Evaluate(a, r, nullptr), "raw eval");
  o.right_y += 5;
  auto changed = raw.MakeCost(o);
  changed->Evaluate(a, q, nullptr);
  Check(std::abs(q[3] - r[3] + 5) < 1e-8, "right v ignored");
  lc->Evaluate(a, r, nullptr);
  legacy.MakeCost(o)->Evaluate(a, q, nullptr);
  for (int i = 0; i < 3; ++i) Check(r[i] == q[i], "legacy right v changed");
  std::unique_ptr<ceres::CostFunction> original(BundleCost(g->camera(), o));
  original->Evaluate(a, q, nullptr);
  for (int i = 0; i < 3; ++i) Check(r[i] == q[i], "legacy math changed");
  o.right = o.right_y = -1;
  Check(raw.MakeCost(o)->num_residuals() == 2, "mono dimension");
  auto left_only = legacy.MakeCost(o);
  Check(left_only->num_residuals() == 2, "rectified left-only dimension");
  Jacobian(*left_only);
  Check(!StereoFactorFactory(g->camera(), g, NewObservationSession())
             .ValidMeasurement(o),
        "foreign identity accepted");
  o.binding.reset();
  Check(!raw.ValidMeasurement(o), "unbound production accepted");
}
