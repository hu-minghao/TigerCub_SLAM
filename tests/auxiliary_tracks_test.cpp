#include <cmath>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "../src/frontend/auxiliary_tracker.h"
#include "../src/optimization/auxiliary_landmarks.h"
#include "../src/optimization/vislam_factors.h"
#include "tiger_vslam/rolling_shutter.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_pipeline_config.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;

void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void Invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("Invalid input was accepted");
}

auto Sensor(double x) {
  const CameraCalibration c{CameraProjection::kKannalaBrandt4,
                            960,
                            768,
                            {275., 275., 480., 384.},
                            {0., 0., 0., 0.}};
  Eigen::Matrix4d body = Eigen::Matrix4d::Identity();
  body.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(1.57, Vector3::UnitX()).toRotationMatrix();
  body.topRightCorner<3, 1>() = Vector3(x, -.02, -.013);
  return std::make_shared<const StereoModelContext>(c, body);
}

cv::Point2f Measure(const StereoModelContext& model, const CameraPose& wb,
                    const Vector3& point) {
  const auto& e = model.bodyFromLeft();
  const Vector3 p = e.topLeftCorner<3, 3>().transpose() *
                    (wb.rotation.transpose() * (point - wb.translation) -
                     e.topRightCorner<3, 1>());
  Eigen::Vector2d pixel;
  Check(model.rig().left().project(p, pixel), "synthetic projection");
  return {float(pixel.x()), float(pixel.y())};
}

void Geometry() {
  std::vector<StereoFrame> views(4);
  std::vector<CameraPose> poses(4);
  const auto a = Sensor(.024), b = Sensor(-.024);
  const Vector3 x(.12, -1., .72);
  const cv::Point2f primary(530, 120);
  for (int i = 0; i < 4; ++i) {
    auto& wb = poses[i];
    wb.translation.x() = .025 * i;
    auto frame = std::make_shared<AuxiliaryFrame>();
    views[i].observations.push_back({0, primary});
    // Equal track IDs from different cameras must stay disjoint.
    frame->views.push_back({2, i, a, {{7, Measure(*a, wb, x), primary}}});
    frame->views.push_back({3, i, b, {{7, Measure(*b, wb, x)}}});
    views[i].auxiliary = frame;
  }
  const auto points = BuildAuxiliaryLandmarks(views, poses, {x});
  Check(points.size() == 2 && points[0].camera_id == 2 &&
            points[1].camera_id == 3 && points[0].primary == 0 &&
            points[1].primary == -1,
        "cross-camera vs temporal association");
  Check((points[1].position - x).norm() < 1.e-4,
        "wrong triangulation or extrinsic direction");
  Check(points[0].samples.size() == 4, "duplicate/missing factor");
  Check(BuildAuxiliaryLandmarks(views, poses, {x + Vector3::UnitX()})[0]
                .primary == -1,
        "geometrically inconsistent vote accepted");
  auto duplicate = std::make_shared<AuxiliaryFrame>(*views[0].auxiliary);
  duplicate->views.push_back(duplicate->views.front());
  views[0].auxiliary = duplicate;
  Invalid([&] { BuildAuxiliaryLandmarks(views, poses, {x}); });
  views[0].auxiliary.reset();
  for (int i = 1; i < 4; ++i)
    views[i].observations.front().point = i < 3 ? i : 0;
  auto sparse = BuildAuxiliaryLandmarks(views, poses, {x, x, x});
  Check(sparse.size() == 2 && sparse[0].primary == -1,
        "single vote or missing image");
  for (auto& wb : poses) wb = {};
  Check(BuildAuxiliaryLandmarks(views, poses, {x, x, x}).empty(),
        "zero baseline");
}

void Jacobian() {
  auto model = Sensor(.024);
  State state;
  const CameraPose wb{
      Eigen::AngleAxisd(.13, Vector3::UnitZ()).toRotationMatrix(),
      {.1, .2, -.1}};
  state.SetPose(wb.rotation, wb.translation);
  Vector3 x(.12, -1., .72);
  auto uv = Measure(*model, wb, x);
  std::unique_ptr<ceres::CostFunction> cost(AuxiliaryPixelCost(model, uv, .75));
  double* data[] = {state.pose.data(), x.data()};
  double pose[12], xyz[6], r[2];
  double* jac[] = {pose, xyz};
  Check(cost->Evaluate(data, r, jac) && std::hypot(r[0], r[1]) < .0001,
        "pixel residual");
  for (int b = 0; b < 2; ++b) {
    const int n = b ? 3 : 6;
    for (int k = 0; k < n; ++k) {
      double a[2], c[2];
      const double center = data[b][k], eps = 1.e-6;
      data[b][k] = center + eps;
      Check(cost->Evaluate(data, a, nullptr), "positive perturbation");
      data[b][k] = center - eps;
      Check(cost->Evaluate(data, c, nullptr), "negative perturbation");
      data[b][k] = center;
      for (int row = 0; row < 2; ++row)
        Check(std::abs(jac[b][row * n + k] - (a[row] - c[row]) / (2 * eps)) <
                  .0001,
              "pixel Jacobian");
    }
  }
}

void RecoverRotation() {
  const auto sensor = Sensor(.024);
  const Vector3 truth(.004, -.003, .002);
  Eigen::Matrix4d extrinsic = sensor->bodyFromLeft();
  extrinsic.topLeftCorner<3, 3>() *= RotationIncrement(truth);
  const StereoModelContext physical(sensor->rig().left().calibration(),
                                    extrinsic);
  std::vector<Vector3> points;
  CameraRotationSupport support, weak;
  for (int k = 0; k < 24; ++k) {
    points.emplace_back(.13 * (k % 6 - 2), -1., .18 * (k / 6 - 1));
    const auto p = Measure(physical, {}, points.back());
    for (int i = 0; i < 3; ++i) {
      support.Observe(k, i, p);
      weak.Observe(0, i, p);
    }
  }
  Check(!weak.Sufficient() && support.Sufficient(), "shared landmark count");
  CameraRotations rotations;
  ceres::Problem problem;
  Check(!AddCameraRotation(problem, rotations, {}, 2, .004, weak) &&
            !AddCameraRotation(problem, rotations, {}, 2, 0., support) &&
            rotations.empty(),
        "missing support or zero prior must fix the sensor");
  Invalid([&] { AddCameraRotation(problem, rotations, {}, 0, .004, support); });
  double* delta = AddCameraRotation(problem, rotations, {}, 2, .004, support);
  State body;
  body.SetPose(Matrix3::Identity(), Vector3::Zero());
  for (auto& p : points) {
    const auto pixel = Measure(physical, {}, p);
    problem.AddResidualBlock(RotatingAuxiliaryCost(sensor, pixel, .35), nullptr,
                             body.pose.data(), p.data(), delta);
    problem.SetParameterBlockConstant(p.data());
  }
  problem.SetParameterBlockConstant(body.pose.data());
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_QR;
  options.max_num_iterations = 10;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  Check(summary.IsSolutionUsable() && (rotations.at(2) - truth).norm() < .00012,
        "incorrect auxiliary rotation or increment convention");
  Check((sensor->bodyFromLeft().topRightCorner<3, 1>() -
         extrinsic.topRightCorner<3, 1>())
                .norm() < 1.e-12,
        "rotation changed camera centre");
}

void Tracker(const std::filesystem::path& dir) {
  // Two extra sensors, a missing exposure, and identical textured inputs.
  // This checks indexing, descriptor association and track reset, not depth.
  const CameraCalibration cal{CameraProjection::kKannalaBrandt4,
                              320,
                              240,
                              {150., 150., 160., 120.},
                              {0., 0., 0., 0.}};
  StereoRigCalibration rig;
  rig.left = rig.right = cal;
  rig.body_from_right(0, 3) = .05;
  rig.image_mode = StereoImageMode::kRawModel;
  cv::Mat image(240, 320, CV_8UC1);
  cv::RNG(7).fill(image, cv::RNG::UNIFORM, 0, 255);
  StereoImages pair{image, image};
  StereoSequence reference(rig, {10, 20, 30, 40}, [&](int) { return pair; });
  std::filesystem::create_directories(dir / "cam0");
  std::ofstream(dir / "cam0/sensor.yaml") << "row_delay: 0.0\n";
  for (int id : {2, 3}) {
    const auto cam = dir / ("cam" + std::to_string(id));
    std::filesystem::create_directories(cam / "data");
    std::ofstream(cam / "sensor.yaml")
        << "camera_model: pinhole\ndistortion_model: equidistant\n"
           "intrinsics: [150,150,160,120]\ndistortion_coefficients: [0,0,0,0]\n"
           "resolution: [320,240]\nT_BS:\n  data: [1,0,0,"
        << .01 * id << ",0,1,0,0,0,0,1,0,0,0,0,1]\n";
    std::ofstream(cam / "data.csv") << "10,a.png\n20,b.png\n40,c.png\n";
    std::ofstream(cam / "capture.csv") << "10,11\n20,21\n40,41\n";
    for (auto file : {"a.png", "b.png", "c.png"})
      Check(cv::imwrite((cam / "data" / file).string(), image), "test image");
  }
  StereoConfig config;
  config.auxiliary_cameras = {2, 3};
  AuxiliaryTracker tracker(reference, config, dir, dir, {});
  std::vector<cv::Point2f> points;
  cv::goodFeaturesToTrack(image, points, 150, .01, 20);
  StereoFrame frame;
  for (size_t i = 0; i < points.size(); ++i)
    frame.observations.push_back({int(i), points[i], points[i].x, points[i].y});
  uint64_t first = 0;
  for (int stamp : {10, 20, 30, 40}) {
    frame.timestamp = stamp;
    tracker.Observe(pair, frame);
    const auto& views = frame.auxiliary->views;
    if (stamp == 30) {
      Check(views.empty(), "missing exposure was fabricated");
      continue;
    }
    Check(views.size() == 2 && views[1].camera_id == 3 &&
              views[0].capture_ns == stamp + 1,
          "rig identity");
    const auto& features = views[0].pixels;
    Check(features.size() > 10 && features.front().primary.has_value(),
          "ORB on identical images");
    if (stamp == 10) first = features.front().track;
    if (stamp == 20) Check(first == features.front().track, "LK continuity");
    if (stamp == 40)
      Check(first != features.front().track, "track crosses input gap");
  }
}

void Timing(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  const auto path = dir / "capture.csv";
  std::ofstream(path) << "10,11\n30,29\n";
  RollingShutterSpec spec;
  ReadCaptureTimes(path, {10, 30}, spec);
  Check(spec.right_capture_ns.at(30) == 29, "sparse capture key");
  Invalid([&] {
    RollingShutterSpec other;
    ReadCaptureTimes(path, {10, 20, 30}, other);
  });
  for (const auto bad : {"10,11\n20,11\n", "10,12000000\n", "10,11\n10,12\n"}) {
    std::ofstream(path) << bad;
    Invalid([&] {
      RollingShutterSpec other;
      ReadCaptureTimes(path, {10}, other);
    });
  }
}
}  // namespace

int main(int argc, char** argv) {
  Check(argc == 2, "missing test path");
  Geometry();
  Jacobian();
  RecoverRotation();
  Timing(argv[1]);
  Tracker(argv[1]);
}
