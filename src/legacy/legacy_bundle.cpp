#include "tiger_vslam/ceres_manifold_compat.h"
#include "tiger_vslam/legacy.h"

struct BAResidual {
  BAResidual(Vec2 observed, Intrinsics intrinsics)
      : observed(observed), intrinsics(intrinsics) {}
  template <typename T>
  bool operator()(const T* const rotation, const T* const camera_center,
                  const T* const point, T* residual) const {
    T relative[3] = {point[0] - camera_center[0], point[1] - camera_center[1],
                     point[2] - camera_center[2]};
    T pc[3];
    ceres::AngleAxisRotatePoint(rotation, relative, pc);
    if (pc[2] <= T(1e-9)) {
      residual[0] = T(1000);
      residual[1] = T(1000);
      return true;
    }
    residual[0] =
        T(intrinsics.fx) * pc[0] / pc[2] + T(intrinsics.cx) - T(observed.x());
    residual[1] =
        T(intrinsics.fy) * pc[1] / pc[2] + T(intrinsics.cy) - T(observed.y());
    return true;
  }
  Vec2 observed;
  Intrinsics intrinsics;
};

class FixedDistanceParameterization final
    : public keyframe::ceres_compat::CustomParameterization {
 public:
  FixedDistanceParameterization(Vec3 anchor, double distance)
      : anchor_(anchor), distance_(distance) {}
#if TIGER_CERES_HAS_MANIFOLD
  int AmbientSize() const override { return 3; }
  int TangentSize() const override { return 2; }
  bool PlusJacobian(const double* x, double* jacobian) const override {
    return Jacobian(x, jacobian);
  }
  bool Minus(const double* y, const double* x, double* delta) const override {
    // Two tangent coordinates spanning the fixed-distance sphere at x.
    Vec3 direction = Vec3(x[0], x[1], x[2]) - anchor_;
    if (direction.norm() < 1e-12) direction = Vec3::UnitX();
    direction.normalize();
    Vec3 first, second;
    basis(direction, first, second);
    // Invert the normalization in Plus within the local hemisphere.
    const Vec3 radius = Vec3(y[0], y[1], y[2]) - anchor_;
    const double along = radius.dot(direction);
    if (!(along > 0.)) return false;
    delta[0] = radius.dot(first) / along;
    delta[1] = radius.dot(second) / along;
    return true;
  }
  bool MinusJacobian(const double* x, double* j) const override {
    if (!(distance_ > 0.)) return false;
    double plus[6];
    Jacobian(x, plus);
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < 3; ++i)
        j[k * 3 + i] = plus[i * 2 + k] / (distance_ * distance_);
    return true;
  }
#else
  int GlobalSize() const override { return 3; }
  int LocalSize() const override { return 2; }
  bool ComputeJacobian(const double* x, double* jacobian) const override {
    return Jacobian(x, jacobian);
  }
#endif
  bool Plus(const double* x, const double* delta,
            double* output) const override {
    Vec3 direction = Vec3(x[0], x[1], x[2]) - anchor_;
    if (direction.norm() < 1e-12) direction = Vec3::UnitX();
    direction.normalize();
    Vec3 first, second;
    basis(direction, first, second);
    const Vec3 updated =
        anchor_ +
        distance_ *
            (direction + delta[0] * first + delta[1] * second).normalized();
    for (int i = 0; i < 3; ++i) output[i] = updated[i];
    return true;
  }

 private:
  bool Jacobian(const double* x, double* jacobian) const {
    Vec3 direction = Vec3(x[0], x[1], x[2]) - anchor_;
    if (direction.norm() < 1e-12) direction = Vec3::UnitX();
    direction.normalize();
    Vec3 first, second;
    basis(direction, first, second);
    for (int row = 0; row < 3; ++row) {
      jacobian[row * 2] = distance_ * first[row];
      jacobian[row * 2 + 1] = distance_ * second[row];
    }
    return true;
  }

 private:
  static void basis(const Vec3& direction, Vec3& first, Vec3& second) {
    const Vec3 reference = std::abs(direction.z()) < .9 ? Vec3::UnitZ().eval()
                                                        : Vec3::UnitY().eval();
    first = (reference - direction * direction.dot(reference)).normalized();
    second = direction.cross(first).normalized();
  }
  Vec3 anchor_;
  double distance_;
};

double KeyframeVslam::window_rmse(int begin,
                                  const std::vector<int>& points) const {
  double sum = 0;
  int count = 0;
  for (int point_index : points)
    for (const auto& observation : map_[point_index].observations) {
      if (observation.first < begin ||
          observation.first >= static_cast<int>(keyframes_.size()))
        continue;
      const auto& keyframe = keyframes_[observation.first];
      const cv::Point2f pixel = keyframe.keypoints[observation.second].pt;
      const Vec2 error =
          project(keyframe.pose, map_[point_index].xyz, intrinsics_) -
          Vec2(pixel.x, pixel.y);
      sum += error.squaredNorm();
      ++count;
    }
  return count ? std::sqrt(sum / count) : 0;
}

KeyframeVslam::BAStats KeyframeVslam::local_bundle_adjustment() {
  BAStats stats;
  if (keyframes_.size() < 2 || map_.empty()) return stats;
  const int begin = std::max(
      0, static_cast<int>(keyframes_.size()) - config_.local_ba_window);
  stats.window = static_cast<int>(keyframes_.size()) - begin;
  std::vector<int> points;
  for (size_t point = 0; point < map_.size(); ++point) {
    int observations = 0;
    for (const auto& item : map_[point].observations)
      if (item.first >= begin) ++observations;
    if (observations >= 2) points.push_back(static_cast<int>(point));
  }
  stats.points = static_cast<int>(points.size());
  if (points.empty()) return stats;
  stats.before = window_rmse(begin, points);
  struct PoseVariables {
    std::array<double, 3> rotation, center;
  };
  std::vector<PoseVariables> poses(stats.window);
  for (int index = begin; index < static_cast<int>(keyframes_.size());
       ++index) {
    const Eigen::AngleAxisd angle_axis(keyframes_[index].pose.R);
    const Vec3 rotation = angle_axis.angle() * angle_axis.axis();
    const Vec3 position = center(keyframes_[index].pose);
    poses[index - begin] = {{rotation.x(), rotation.y(), rotation.z()},
                            {position.x(), position.y(), position.z()}};
  }
  ceres::Problem problem;
  for (auto& pose : poses) {
    problem.AddParameterBlock(pose.rotation.data(), 3);
    problem.AddParameterBlock(pose.center.data(), 3);
  }
  problem.SetParameterBlockConstant(poses.front().rotation.data());
  problem.SetParameterBlockConstant(poses.front().center.data());
  if (poses.size() > 1) {
    const Vec3 anchor(poses.front().center[0], poses.front().center[1],
                      poses.front().center[2]);
    const Vec3 second(poses[1].center[0], poses[1].center[1],
                      poses[1].center[2]);
    if ((second - anchor).norm() > 1e-9)
      keyframe::ceres_compat::SetManifold(
          problem, poses[1].center.data(),
          new FixedDistanceParameterization(anchor, (second - anchor).norm()));
  }
  for (int point_index : points) {
    problem.AddParameterBlock(map_[point_index].xyz.data(), 3);
    for (const auto& observation : map_[point_index].observations) {
      if (observation.first < begin ||
          observation.first >= static_cast<int>(keyframes_.size()))
        continue;
      const cv::Point2f pixel =
          keyframes_[observation.first].keypoints[observation.second].pt;
      auto& pose = poses[observation.first - begin];
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<BAResidual, 2, 3, 3, 3>(
              new BAResidual(Vec2(pixel.x, pixel.y), intrinsics_)),
          new ceres::HuberLoss(3.0), pose.rotation.data(), pose.center.data(),
          map_[point_index].xyz.data());
      ++stats.observations;
    }
  }
  ceres::Solver::Options options;
  options.max_num_iterations = config_.local_ba_iterations;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.num_threads = 1;
  options.minimizer_progress_to_stdout = false;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  if (!summary.IsSolutionUsable()) throw std::runtime_error("Local BA failed");
  stats.cost = summary.final_cost;
  for (int index = begin; index < static_cast<int>(keyframes_.size());
       ++index) {
    const auto& variables = poses[index - begin];
    const Vec3 rotation(variables.rotation[0], variables.rotation[1],
                        variables.rotation[2]);
    double matrix_data[9];
    ceres::AngleAxisToRotationMatrix(rotation.data(), matrix_data);
    Mat3 rotation_matrix;
    for (int col = 0; col < 3; ++col)
      for (int row = 0; row < 3; ++row)
        rotation_matrix(row, col) = matrix_data[col * 3 + row];
    const Vec3 position(variables.center[0], variables.center[1],
                        variables.center[2]);
    keyframes_[index].pose = pose_from_center(rotation_matrix, position);
    for (auto& record : records_)
      if (record.frame_id == keyframes_[index].frame_id) {
        record.pose = keyframes_[index].pose;
        break;
      }
  }
  stats.after = window_rmse(begin, points);
  return stats;
}
