#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include <opencv2/core.hpp>

#include "tiger_vslam/mono_initializer.h"

using namespace keyframe;

namespace {
int Fail(const std::string& msg) {
  std::cerr << "FAIL: " << msg << "\n";
  return 1;
}

bool CheckFisheyeInitialization() {
  const CameraCalibration calibration{CameraProjection::kKannalaBrandt4,
      512, 512, {185, 185, 256, 256}, {.003, .0007, -.002, .0002}};
  // A textured occluder can match perfectly across two frames. Exclude it
  // from ORB detection on either side of the initialization pair.
  cv::Mat texture(512, 512, CV_8U);
  cv::RNG(19).fill(texture, cv::RNG::UNIFORM, 0, 256);
  const cv::Mat hidden = cv::Mat::zeros(texture.size(), CV_8U);
  MonoInitializerConfig detect;
  detect.min_matches = 2000;  // Only exercise feature extraction and matching.
  if (InitializeMonocular(texture, texture, calibration, detect).matches == 0 ||
      InitializeMonocular(texture, texture, calibration, detect, hidden).matches ||
      InitializeMonocular(texture, texture, calibration, detect, {}, hidden).matches)
    return false;
  const auto camera = MakeCameraModel(calibration);
  const auto rotation =
      Eigen::AngleAxisd(.08, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Vector3d translation(.8, .12, .08);
  std::mt19937 random(29);
  std::uniform_real_distribution<double> angle(.2, 1.8), azimuth(0, 2 * M_PI),
      range(3, 9);
  std::vector<cv::Point2f> first, second;
  const auto in_image = [](const Eigen::Vector2d& p) {
    return p.minCoeff() >= 0 && p.maxCoeff() < 512;
  };
  for (int i = 0; i < 480; ++i) {
    const double theta = angle(random), phi = azimuth(random);
    const Eigen::Vector3d p = range(random) * Eigen::Vector3d(
        std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi),
        std::cos(theta));
    Eigen::Vector2d a, b;
    if (camera->project(p, a) && camera->project(rotation * p + translation, b) &&
        in_image(a) && in_image(b)) {
      first.emplace_back(a.x(), a.y());
      second.emplace_back(b.x(), b.y());
    }
  }
  MonoInitializerConfig config;
  config.calibrated_essential = true;
  const auto result = InitializeFromCorrespondences(first, second, calibration,
                                                     config);
  if (!result.success ||
      Eigen::AngleAxisd(result.rotation.transpose() * rotation).angle() > .015 ||
      result.translation.dot(translation.normalized()) < .99)
    return false;
  int peripheral = 0;
  for (size_t i = 0; i < result.points3d.size(); ++i) {
    if (result.points3d[i].z() < 0) ++peripheral;
    Eigen::Vector2d pixel;
    if (!camera->project(result.points3d[i], pixel) ||
        (pixel - Eigen::Vector2d(result.points0[i].x, result.points0[i].y)).norm()
            > .01)
      return false;
  }
  return peripheral >= 10;
}
}  // namespace

int main() {
  CameraCalibration calibration;
  calibration.projection = CameraProjection::kPinhole;
  calibration.width = 752;
  calibration.height = 480;
  calibration.intrinsics = {458.0, 457.0, 367.0, 248.0};

  std::mt19937 rng(7);
  std::uniform_real_distribution<double> x(-4.0, 4.0);
  std::uniform_real_distribution<double> y(-2.5, 2.5);
  std::uniform_real_distribution<double> z(4.0, 10.0);
  std::normal_distribution<double> noise(0.0, 0.25);

  Eigen::Matrix3d R =
      (Eigen::AngleAxisd(0.10, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(-0.05, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  Eigen::Vector3d t(0.9, 0.1, 0.2);

  std::vector<cv::Point2f> p0, p1;
  std::vector<Eigen::Vector3d> truth;
  const double fx = calibration.intrinsics[0], fy = calibration.intrinsics[1];
  const double cx = calibration.intrinsics[2], cy = calibration.intrinsics[3];
  for (int i = 0; i < 220; ++i) {
    Eigen::Vector3d P(x(rng), y(rng), z(rng));
    Eigen::Vector3d Q = R * P + t;
    if (P.z() < 0.5 || Q.z() < 0.5) continue;
    cv::Point2f a(fx * P.x() / P.z() + cx + noise(rng),
                  fy * P.y() / P.z() + cy + noise(rng));
    cv::Point2f b(fx * Q.x() / Q.z() + cx + noise(rng),
                  fy * Q.y() / Q.z() + cy + noise(rng));
    if (a.x < 0 || a.y < 0 || a.x >= calibration.width ||
        a.y >= calibration.height || b.x < 0 || b.y < 0 ||
        b.x >= calibration.width || b.y >= calibration.height)
      continue;
    p0.push_back(a);
    p1.push_back(b);
    truth.push_back(P);
  }
  if (p0.size() < 120) return Fail("not enough synthetic correspondences");

  MonoInitializerConfig config;
  config.min_matches = 40;
  config.min_inliers = 40;
  config.min_triangulated = 40;
  MonoInitialization init =
      InitializeFromCorrespondences(p0, p1, calibration, config);
  if (!init.success) return Fail("initialization did not succeed");
  std::cout << "model=" << init.model << " triangulated=" << init.triangulated
            << " parallax=" << init.parallax_deg << " deg\n";

  const double rot_err =
      std::acos(std::clamp(((init.rotation.transpose() * R).trace() - 1) / 2,
                           -1.0, 1.0)) * 180 / M_PI;
  if (rot_err > 2.0)
    return Fail("rotation error too large: " + std::to_string(rot_err));

  const double dot = std::abs(init.translation.normalized().dot(t.normalized()));
  const double dir_err = std::acos(std::clamp(dot, -1.0, 1.0)) * 180 / M_PI;
  if (dir_err > 5.0)
    return Fail("translation direction error too large: " +
                std::to_string(dir_err));

  // Recovered map has arbitrary scale; compare after a single scale fit.
  std::vector<double> ratios;
  for (size_t i = 0; i < init.points3d.size() && i < truth.size(); ++i)
    ratios.push_back(truth[i].norm() / init.points3d[i].norm());
  std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2,
                   ratios.end());
  const double scale = ratios[ratios.size() / 2];
  double sum = 0;
  size_t used = 0;
  for (size_t i = 0; i < init.points3d.size() && i < truth.size(); ++i) {
    sum += (scale * init.points3d[i] - truth[i]).norm();
    ++used;
  }
  const double mean_err = used ? sum / used : 1e9;
  if (mean_err > 0.15)
    return Fail("scale-aligned point error too large: " +
                std::to_string(mean_err));

  MonoInitialization too_few =
      InitializeFromCorrespondences({p0.begin(), p0.begin() + 10},
                                    {p1.begin(), p1.begin() + 10}, calibration,
                                    config);
  if (too_few.success) return Fail("should reject too few correspondences");
  config.calibrated_essential = true;
  const auto essential = InitializeFromCorrespondences(p0, p1, calibration, config);
  if (!essential.success || essential.model != "essential" ||
      essential.inliers < essential.triangulated)
    return Fail("calibrated fallback must triangulate its own inliers");
  if (!CheckFisheyeInitialization())
    return Fail("fisheye bootstrap must retain physical pixels and wide rays");

  std::cout << "mono initializer OK (rot=" << rot_err
            << " deg, dir=" << dir_err << " deg, mean 3D=" << mean_err
            << " m)\n";
  return 0;
}
