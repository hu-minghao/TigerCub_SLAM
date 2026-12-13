#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include <opencv2/core.hpp>

#include "tiger_vslam/mono_loop_geometry.h"
#include "tiger_vslam/sim3.h"

using namespace keyframe;
int main() {
  const int n = 60, outliers = 8;
  LoopFeatures ref, cur;
  ref.frame = 10; cur.frame = 500;
  ref.timestamp = 1; cur.timestamp = 2;
  ref.descriptors = cv::Mat(n + outliers, 32, CV_8U);
  cur.descriptors = cv::Mat(n + outliers, 32, CV_8U);
  cv::RNG rng(7);
  rng.fill(ref.descriptors, cv::RNG::UNIFORM, 0, 256);
  rng.fill(cur.descriptors, cv::RNG::UNIFORM, 0, 256);
  for (int i = 0; i < n; ++i) ref.descriptors.row(i).copyTo(cur.descriptors.row(i));
  Eigen::Matrix3d R =
      (Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  const double s = 0.8;
  const Eigen::Vector3d t(0.5, -0.2, 0.3);
  std::uniform_real_distribution<double> u(-2.0, 2.0);
  std::mt19937 gen(11);
  ref.camera_points.resize(n + outliers);
  cur.camera_points.resize(n + outliers);
  ref.depth_valid.assign(n + outliers, 1);
  cur.depth_valid.assign(n + outliers, 1);
  ref.keypoints.resize(n + outliers);
  cur.keypoints.resize(n + outliers);
  ref.observations.resize(n + outliers);
  cur.observations.resize(n + outliers);
  for (int i = 0; i < n + outliers; ++i) {
    Eigen::Vector3d p(u(gen), u(gen), std::abs(u(gen)) + 0.5);
    ref.camera_points[i] = p;
    cur.camera_points[i] = i < n ? Eigen::Vector3d(s * (R * p) + t)
                                 : Eigen::Vector3d(u(gen), u(gen), u(gen));
    ref.keypoints[i] = cv::KeyPoint(cv::Point2f(100 + i, 120 + i), 1);
    cur.keypoints[i] = cv::KeyPoint(cv::Point2f(110 + i, 130 + i), 1);
    ref.observations[i] = Observation{i, {100.f + i, 120.f + i}, -1, -1, 1};
    cur.observations[i] = Observation{i, {110.f + i, 130.f + i}, -1, -1, 1};
  }
  auto result = VerifyMonoSim3Loop(ref, cur, 0.02, 200, 15);
  if (!result.accepted) {
    std::cerr << "FAIL: not accepted: " << result.reason << "\n";
    return 1;
  }
  const double scale_err = std::abs(result.constraint.scale - s);
  const double rot_err = std::acos(std::clamp(
                             ((result.current_from_reference.rotation.transpose() *
                               R).trace() - 1) / 2, -1.0, 1.0)) * 180 / M_PI;
  const double trans_err =
      (result.current_from_reference.translation - t).norm();
  std::cout << "matches=" << result.matches << " inliers=" << result.inliers
            << " scale_err=" << scale_err << " rot_err=" << rot_err
            << " trans_err=" << trans_err << "\n";
  if (result.inliers < 55 || scale_err > 0.01 || rot_err > 1.0 ||
      trans_err > 0.05) {
    std::cerr << "FAIL: accuracy\n";
    return 1;
  }
  const auto camera = MakeCameraModel(
      {CameraProjection::kPinhole, 640, 480, {350, 350, 320, 240}, {}});
  if (VerifyMonoSim3Loop(ref, cur, .02, 200, 15, camera.get()).accepted) {
    std::cerr << "FAIL: matching 3D shape must also agree with measured pixels\n";
    return 1;
  }
  const auto project = [&](const Vector3& p) {
    return cv::Point2f(350 * p.x() / p.z() + 320,
                       350 * p.y() / p.z() + 240);
  };
  for (int i = 0; i < n; ++i) {
    ref.observations[i].pixel = project(ref.camera_points[i]);
    cur.observations[i].pixel = project(cur.camera_points[i]);
  }
  if (!VerifyMonoSim3Loop(ref, cur, .02, 200, 15, camera.get()).accepted) {
    std::cerr << "FAIL: the measured pixels must support the true Sim3\n";
    return 1;
  }
  const auto fisheye = MakeCameraModel({CameraProjection::kKannalaBrandt4,
      640, 480, {160, 160, 320, 240}, {0, 0, 0, 0}});
  for (int i = 0; i < n; ++i) {
    const Vector3 p(4.0 + u(gen), .3 * u(gen), -.5 + .1 * u(gen));
    const Vector3 q = .9 * p + Vector3(.15, .03, .04);
    ref.camera_points[i] = p;
    cur.camera_points[i] = q;
    Eigen::Vector2d a, b;
    if (p.z() >= 0 || q.z() >= 0 || !fisheye->project(p, a) ||
        !fisheye->project(q, b))
      return 1;
    ref.observations[i].pixel = cv::Point2f(a.x(), a.y());
    cur.observations[i].pixel = cv::Point2f(b.x(), b.y());
  }
  const auto wide = VerifyMonoSim3Loop(ref, cur, .02, 200, 15, fisheye.get());
  if (!wide.accepted || wide.inliers < 55 || std::abs(wide.constraint.scale - .9) > .01) {
    std::cerr << "FAIL: valid peripheral rays must support a fisheye Sim3\n";
    return 1;
  }
  for (int i = 0; i < n; ++i) {
    cur.camera_points[i] *= 1. + .008 * std::sin(i * 1.25);
  }
  const auto noisy = VerifyMonoSim3Loop(ref, cur, .02, 300, 15, fisheye.get());
  for (auto& point : ref.camera_points) point *= 80;
  for (auto& point : cur.camera_points) point *= 120;
  const auto rescaled = VerifyMonoSim3Loop(ref, cur, .02, 300, 15, fisheye.get());
  if (!noisy.accepted || !rescaled.accepted || noisy.inliers != rescaled.inliers ||
      std::abs(rescaled.constraint.scale - noisy.constraint.scale * 1.5) > 1e-9 ||
      (rescaled.current_from_reference.translation -
       120 * noisy.current_from_reference.translation).norm() > 1e-8) {
    std::cerr << "FAIL: noisy monocular loop depends on arbitrary map units\n";
    return 1;
  }
  std::cout << "mono loop sim3 OK\n";
  return 0;
}
