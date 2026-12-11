#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include "tiger_vslam/sim3.h"

using namespace keyframe;
int main() {
  Eigen::Matrix3d R =
      (Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()) *
       Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitX()))
          .toRotationMatrix();
  const double s = 0.37;
  const Eigen::Vector3d t(1.0, -0.5, 2.0);
  std::mt19937 rng(3);
  std::uniform_real_distribution<double> u(-2.0, 2.0);
  std::vector<Eigen::Vector3d> src, dst;
  for (int i = 0; i < 60; ++i) {
    Eigen::Vector3d p(u(rng), u(rng), u(rng));
    src.push_back(p);
    dst.push_back(s * (R * p) + t);
  }
  // Outliers
  for (int i = 0; i < 10; ++i) {
    src.push_back(Eigen::Vector3d(u(rng), u(rng), u(rng)));
    dst.push_back(Eigen::Vector3d(u(rng), u(rng), u(rng)));
  }
  std::vector<unsigned char> mask;
  auto est = RansacSim3(src, dst, 0.01, 200, &mask);
  if (!est) { std::cerr << "FAIL: no estimate\n"; return 1; }
  const double scale_err = std::abs(est->scale - s);
  const double rot_err = std::acos(std::clamp(
                             ((est->rotation.transpose() * R).trace() - 1) / 2,
                             -1.0, 1.0)) * 180 / M_PI;
  const double trans_err = (est->translation - t).norm();
  int inliers = 0;
  for (auto v : mask) inliers += v;
  std::cout << "scale_err=" << scale_err << " rot_err=" << rot_err
            << " trans_err=" << trans_err << " inliers=" << inliers << "\n";
  if (scale_err > 0.01 || rot_err > 1.0 || trans_err > 0.05 || inliers < 55)
    { std::cerr << "FAIL: accuracy\n"; return 1; }
  std::cout << "sim3 OK\n";
  return 0;
}
