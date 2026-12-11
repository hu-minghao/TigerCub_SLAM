#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "tiger_vslam/sim3_segment_correction.h"

using namespace keyframe;
int main() {
  CameraPose ref;
  ref.rotation =
      Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix();
  ref.translation = Eigen::Vector3d(1.0, 0.2, 0.1);
  CameraPose cur;
  cur.rotation =
      Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitX()).toRotationMatrix();
  cur.translation = Eigen::Vector3d(2.0, 0.5, -0.3);
  Sim3 M;
  M.scale = 1.1;
  M.rotation =
      Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  M.translation = Eigen::Vector3d(0.3, -0.2, 0.15);
  const Sim3 G = LoopCorrectionFromConstraint(ref, cur, M);
  const CameraPose corrected = TransformPoseBySim3(cur, G);
  // Expected corrected pose: P_R * M^-1.
  Sim3 expected = Sim3::Compose(
      [&] { Sim3 s; s.rotation = ref.rotation.transpose();
            s.translation = ref.Center(); return s; }(),
      M.inverse());
  CameraPose expected_pose;
  expected_pose.rotation = expected.rotation.transpose();
  expected_pose.translation = -expected_pose.rotation * expected.translation;
  const double rot_err =
      std::acos(std::clamp(((corrected.rotation.transpose() *
                            expected_pose.rotation).trace() - 1) / 2, -1.0,
                          1.0)) * 180 / M_PI;
  const double trans_err =
      (corrected.translation - expected_pose.translation).norm();
  std::cout << "rot_err=" << rot_err << " trans_err=" << trans_err << "\n";
  if (rot_err > 0.01 || trans_err > 0.01) {
    std::cerr << "FAIL: correction pose\n";
    return 1;
  }
  // Projection invariance for a point under the corrected pose.
  const Eigen::Vector3d X_world(1.5, -0.4, 2.0);
  const Eigen::Vector3d moved = G * X_world;
  const Eigen::Vector3d cam_old = cur.Transform(X_world);
  const Eigen::Vector3d cam_new = corrected.Transform(moved);
  const Eigen::Vector2d uv_old(cam_old.x() / cam_old.z(),
                               cam_old.y() / cam_old.z());
  const Eigen::Vector2d uv_new(cam_new.x() / cam_new.z(),
                               cam_new.y() / cam_new.z());
  const double uv_err = (uv_old - uv_new).norm();
  std::cout << "uv_err=" << uv_err << "\n";
  if (uv_err > 1e-9) { std::cerr << "FAIL: projection\n"; return 1; }
  std::cout << "sim3 segment correction OK\n";
  return 0;
}
