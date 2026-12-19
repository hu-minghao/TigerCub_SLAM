#include "tiger_vslam/stereo_joint.h"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

#include "tiger_vslam/depth_loss.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
namespace {
struct PoseVariables {
  std::array<double, 6> values;
  explicit PoseVariables(const CameraPose& pose) {
    const Eigen::AngleAxisd rotation(pose.rotation);
    const Vector3 vector = rotation.axis() * rotation.angle();
    for (int i = 0; i < 3; ++i) {
      values[i] = vector[i];
      values[i + 3] = pose.translation[i];
    }
  }
  CameraPose Pose() const {
    const Vector3 vector(values[0], values[1], values[2]);
    const double angle = vector.norm();
    return {angle > 1e-12
                ? Eigen::AngleAxisd(angle, vector / angle).toRotationMatrix()
                : Matrix3::Identity(),
            Vector3(values[3], values[4], values[5])};
  }
};
struct Reprojection {
  Camera camera;
  Observation observation;
  template <class T>
  bool operator()(const T* pose, const T* point, T* residual) const {
    T local[3];
    ceres::AngleAxisRotatePoint(pose, point, local);
    for (int i = 0; i < 3; ++i) local[i] += pose[i + 3];
    const T depth = local[2] > T(.01) ? local[2] : T(.01);
    const T u = T(camera.fx) * local[0] / depth + T(camera.cx);
    residual[0] = u - T(observation.pixel.x);
    residual[1] =
        T(camera.fy) * local[1] / depth + T(camera.cy) - T(observation.pixel.y);
    residual[2] =
        observation.right >= 0
            ? u - T(camera.fx * camera.baseline) / depth - T(observation.right)
            : T(0);
    for (int i = 0; i < 3; ++i) residual[i] *= T(observation.weight);
    return true;
  }
};
bool Accepted(const Camera& camera, const StereoFrame& frame,
              const Observation& feature, const Landmark& point,
              double threshold) {
  const Vector3 local = frame.pose.Transform(point.position);
  if (!local.allFinite() || local.z() < .05) return false;
  const double u = camera.fx * local.x() / local.z() + camera.cx;
  const double v = camera.fy * local.y() / local.z() + camera.cy;
  double squared =
      std::pow(u - feature.pixel.x, 2) + std::pow(v - feature.pixel.y, 2);
  if (feature.right >= 0)
    squared += std::pow(
        u - camera.fx * camera.baseline / local.z() - feature.right, 2);
  return squared < threshold * threshold;
}
class Checkpoint : public ceres::IterationCallback {
 public:
  explicit Checkpoint(const std::function<void()>& callback)
      : callback_(callback) {}
  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary&) override {
    if (callback_) callback_();
    return ceres::SOLVER_CONTINUE;
  }

 private:
  const std::function<void()>& callback_;
};
}  // namespace
bool JointStereoOptimizer::Optimize(
    std::vector<StereoFrame>& frames, std::vector<Landmark>& points, int begin,
    int iterations, const std::function<void()>& checkpoint) const {
  if (frames.size() < 2 || iterations <= 0) return false;
  begin = std::max(0, begin);
  if (begin >= static_cast<int>(frames.size())) return false;
  std::vector<int> selected(points.size(), -1);
  std::vector<int> point_ids;
  std::vector<Vector3> positions;
  for (int i = begin; i < static_cast<int>(frames.size()); ++i)
    for (const auto& feature : frames[i].observations) {
      auto& slot = selected.at(feature.point);
      if (slot >= 0) continue;
      slot = static_cast<int>(positions.size());
      point_ids.push_back(feature.point);
      positions.push_back(points[feature.point].position);
    }
  // Keep parameter addresses stable throughout both solve/prune rounds.
  std::vector<PoseVariables> variables;
  variables.reserve(frames.size());
  for (const auto& frame : frames) variables.emplace_back(frame.pose);
  bool changed = false;
  for (int pass = 0; pass < 2; ++pass) {
    if (checkpoint) checkpoint();
    ceres::Problem problem;
    auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
    size_t residuals = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
      bool used = false;
      for (const auto& feature : frames[i].observations) {
        const int slot = selected.at(feature.point);
        if (slot < 0) continue;
        double* point = positions[slot].data();
        problem.AddResidualBlock(
            factory_ ? factory_->MakeCost(feature).release()
                     : new ceres::AutoDiffCostFunction<Reprojection, 3, 6, 3>(
                           new Reprojection{camera_, feature}),
            DepthWeightedHuber(pass == 0 ? 1.0 : .7,
                               points[feature.point].depth_information),
            variables[i].values.data(), point);
        ordering->AddElementToGroup(point, 0);
        used = true;
        ++residuals;
      }
      if (!used) continue;
      ordering->AddElementToGroup(variables[i].values.data(), 1);
      if (static_cast<int>(i) <= begin)
        problem.SetParameterBlockConstant(variables[i].values.data());
    }
    if (!residuals) return changed;
    ceres::Solver::Options options;
    options.max_num_iterations = iterations;
    const bool large = frames.size() - begin > 300;
    options.linear_solver_type =
        large ? ceres::ITERATIVE_SCHUR : ceres::SPARSE_SCHUR;
    options.preconditioner_type = ceres::SCHUR_JACOBI;
    options.linear_solver_ordering = ordering;
    options.max_linear_solver_iterations = 100;
    options.num_threads = 2;
    options.function_tolerance = 1e-7;
    options.gradient_tolerance = 1e-10;
    Checkpoint callback(checkpoint);
    options.callbacks.push_back(&callback);
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if (!summary.IsSolutionUsable())
      throw std::runtime_error("Joint stereo BA failed: " +
                               summary.BriefReport());
    std::cout << "Joint stereo BA pass " << pass + 1 << ": " << residuals
              << " observations; " << summary.BriefReport() << std::endl;
    for (size_t slot = 0; slot < positions.size(); ++slot) {
      auto& position = points[point_ids[slot]].position;
      changed |= position != positions[slot];
      position = positions[slot];
    }
    for (int i = begin + 1; i < static_cast<int>(frames.size()); ++i) {
      const auto pose = variables[i].Pose();
      changed |= frames[i].pose.rotation != pose.rotation ||
                 frames[i].pose.translation != pose.translation;
      frames[i].pose = pose;
    }
    // Historical fixed poses must use the new points when rejecting residuals.
    for (int i = begin; i < static_cast<int>(frames.size()); ++i) {
      auto& features = frames[i].observations;
      const size_t before = features.size();
      features.erase(
          std::remove_if(features.begin(), features.end(),
                         [&](const Observation& feature) {
                           if (factory_)
                             return !factory_->Inlier(frames[i].pose, feature,
                                                      points[feature.point],
                                                      pass == 0 ? 3.0 : 2.5);
                           return !Accepted(camera_, frames[i], feature,
                                            points[feature.point],
                                            pass == 0 ? 3.0 : 2.5);
                         }),
          features.end());
      changed |= features.size() != before;
      if (before >= 15 && features.size() < 15)
        throw std::runtime_error("Joint BA removed frame support at " +
                                 std::to_string(i));
    }
  }
  return changed;
}
}  // namespace keyframe
