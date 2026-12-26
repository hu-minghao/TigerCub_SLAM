#include "tiger_vslam/stereo_pose_graph.h"

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <Eigen/Geometry>

#include "tiger_vslam/ceres_manifold_compat.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <queue>
#include <stdexcept>

namespace keyframe {
namespace {
// q maps the body into the world. A left increment around world +Z
// preserves q^-1 * g for every node, including vertical camera views.
class YawParameterization final : public ceres_compat::CustomParameterization {
 public:
#if TIGER_CERES_HAS_MANIFOLD
  int AmbientSize() const override { return 4; }
  int TangentSize() const override { return 1; }
  bool PlusJacobian(const double* q, double* j) const override {
    Jacobian(q, j);
    return true;
  }
  bool Minus(const double* y, const double* x, double* delta) const override {
    const double inverse[4] = {x[0], -x[1], -x[2], -x[3]};
    double relative[4];
    ceres::QuaternionProduct(y, inverse, relative);
    delta[0] = 2. * std::atan2(relative[3], relative[0]);
    return true;
  }
  bool MinusJacobian(const double* q, double* j) const override {
    // The yaw tangent of a unit quaternion has norm 1/2.
    Jacobian(q, j);
    for (int i = 0; i < 4; ++i) j[i] *= 4.;
    return true;
  }
#else
  int GlobalSize() const override { return 4; }
  int LocalSize() const override { return 1; }
  bool ComputeJacobian(const double* q, double* j) const override {
    Jacobian(q, j);
    return true;
  }
#endif
  bool Plus(const double* q, const double* delta, double* output) const override {
    const double h = .5 * delta[0];
    const double yaw[4] = {std::cos(h), 0., 0., std::sin(h)};
    ceres::QuaternionProduct(yaw, q, output);
    return true;
  }

 private:
  static void Jacobian(const double* q, double* j) {
    j[0] = -.5 * q[3];
    j[1] = -.5 * q[2];
    j[2] =  .5 * q[1];
    j[3] =  .5 * q[0];
  }
};

struct GraphNode {
  std::array<double, 3> center{};
  std::array<double, 4> camera_to_world{};  // Ceres order: w, x, y, z.
};

bool IsValidRotation(const Matrix3& rotation) {
  if (!rotation.allFinite()) return false;
  return (rotation.transpose() * rotation - Matrix3::Identity()).norm() <=
             1e-6 &&
         std::abs(rotation.determinant() - 1) <= 1e-6;
}

void ValidatePose(const CameraPose& pose, const char* description) {
  if (!pose.translation.allFinite() || !IsValidRotation(pose.rotation))
    throw std::invalid_argument(std::string("Invalid ") + description +
                                " pose in stereo pose graph");
}

// Freeze the measured tilt at both endpoints of a gravity graph. The
// nearest admissible relative rotation is a twist about world +Z. Solving
// in the world basis works even for a vertical optical axis and avoids
// extracting Euler headings. Tilt is checked by the loop verifier. Its
// irreducible error must not dilute the Huber weight on xyz and yaw.
Matrix3 GravityRelativeRotation(const Matrix3& from, const Matrix3& to,
                                const Matrix3& measurement) {
  const Matrix3 delta = from.transpose() * measurement * to;
  const double x = delta(0, 0) + delta(1, 1);
  const double y = delta(1, 0) - delta(0, 1);
  if (std::hypot(x, y) < 1.e-10)
    throw std::invalid_argument("Ambiguous yaw for opposite gravity directions");
  const auto yaw = Eigen::AngleAxisd(std::atan2(y, x), Vector3::UnitZ());
  return from * yaw.toRotationMatrix() * to.transpose();
}

struct RelativePoseResidual {
  RelativePoseResidual(const StereoPoseGraphEdge& edge, const Matrix3& rotation)
      : translation(edge.measurement.translation) {
    for (size_t axis = 0; axis < sqrt_information.size(); ++axis) {
      sqrt_information[axis] =
          edge.information_diagonal
              ? std::sqrt((*edge.information_diagonal)[axis])
              : 1.0 / (axis < 3 ? edge.translation_sigma_m
                                : edge.rotation_sigma_rad);
    }
    const Eigen::Quaterniond measured(rotation);
    measured_inverse = {measured.w(), -measured.x(), -measured.y(),
                        -measured.z()};
  }

  template <typename T>
  bool operator()(const T* const center_a, const T* const quaternion_a,
                  const T* const center_b, const T* const quaternion_b,
                  T* residual) const {
    const T inverse_a[4] = {quaternion_a[0], -quaternion_a[1], -quaternion_a[2],
                            -quaternion_a[3]};
    T difference[3], measured_translation[3], relative_rotation[4];
    for (int axis = 0; axis < 3; ++axis)
      difference[axis] = center_b[axis] - center_a[axis];
    // Q_a rotates camera a into world, so inverse(Q_a) maps C_b-C_a into a.
    ceres::QuaternionRotatePoint(inverse_a, difference, measured_translation);
    ceres::QuaternionProduct(inverse_a, quaternion_b, relative_rotation);
    for (int axis = 0; axis < 3; ++axis) {
      residual[axis] = (measured_translation[axis] - T(translation[axis])) *
                       T(sqrt_information[axis]);
    }

    T inverse_measurement[4], error_rotation[4], angle_axis[3];
    for (int i = 0; i < 4; ++i) inverse_measurement[i] = T(measured_inverse[i]);
    // q and -q encode the same rotation. Select the representative on the
    // shortest arc before converting the error quaternion to Log_SO3.
    ceres::QuaternionProduct(inverse_measurement, relative_rotation,
                             error_rotation);
    if (error_rotation[0] < T(0)) {
      for (T& component : error_rotation) component = -component;
    }
    ceres::QuaternionToAngleAxis(error_rotation, angle_axis);
    for (int axis = 0; axis < 3; ++axis)
      residual[axis + 3] = angle_axis[axis] * T(sqrt_information[axis + 3]);
    return true;
  }

  Vector3 translation;
  std::array<double, 4> measured_inverse{};
  std::array<double, 6> sqrt_information;
};

class CheckpointCallback final : public ceres::IterationCallback {
 public:
  CheckpointCallback(const std::function<void()>& checkpoint,
                     const std::function<void(int, int)>& progress,
                     int total_iterations)
      : checkpoint_(checkpoint),
        progress_(progress),
        total_iterations_(total_iterations) {}

  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary& summary) override {
    try {
      if (checkpoint_) checkpoint_();
      if (progress_)
        progress_(std::min(summary.iteration + 1, total_iterations_),
                  total_iterations_);
      return ceres::SOLVER_CONTINUE;
    } catch (...) {
      exception_ = std::current_exception();
      return ceres::SOLVER_ABORT;
    }
  }

  void RethrowIfCancelled() const {
    if (exception_) std::rethrow_exception(exception_);
  }

 private:
  const std::function<void()>& checkpoint_;
  const std::function<void(int, int)>& progress_;
  const int total_iterations_;
  std::exception_ptr exception_;
};

void ValidateGraph(const std::vector<CameraPose>& initial,
                   const std::vector<StereoPoseGraphEdge>& edges,
                   int iterations) {
  if (initial.empty())
    throw std::invalid_argument("Stereo pose graph cannot be empty");
  if (iterations <= 0)
    throw std::invalid_argument("Pose graph iterations must be positive");
  for (const auto& pose : initial) ValidatePose(pose, "initial");
  if (initial.size() == 1) {
    if (!edges.empty())
      throw std::invalid_argument("Single-node pose graph cannot have edges");
    return;
  }
  if (edges.empty())
    throw std::invalid_argument("Stereo pose graph must be connected");

  std::vector<std::vector<int>> adjacent(initial.size());
  for (const auto& edge : edges) {
    if (edge.from < 0 || edge.to < 0 || edge.from == edge.to ||
        static_cast<size_t>(edge.from) >= initial.size() ||
        static_cast<size_t>(edge.to) >= initial.size() ||
        !std::isfinite(edge.translation_sigma_m) ||
        edge.translation_sigma_m <= 0 ||
        !std::isfinite(edge.rotation_sigma_rad) || edge.rotation_sigma_rad <= 0)
      throw std::invalid_argument("Invalid stereo pose graph edge");
    if (edge.information_diagonal &&
        std::any_of(edge.information_diagonal->begin(),
                    edge.information_diagonal->end(), [](double weight) {
                      return !std::isfinite(weight) || weight <= 0;
                    }))
      throw std::invalid_argument("Invalid stereo pose graph information");
    ValidatePose(edge.measurement, "edge measurement");
    adjacent[edge.from].push_back(edge.to);
    adjacent[edge.to].push_back(edge.from);
  }

  std::vector<bool> reached(initial.size(), false);
  std::queue<int> pending;
  reached[0] = true;
  pending.push(0);
  while (!pending.empty()) {
    const int current = pending.front();
    pending.pop();
    for (const int neighbor : adjacent[current]) {
      if (!reached[neighbor]) {
        reached[neighbor] = true;
        pending.push(neighbor);
      }
    }
  }
  if (std::find(reached.begin(), reached.end(), false) != reached.end())
    throw std::invalid_argument("Stereo pose graph must be connected");
}
StereoPoseGraphResult SolvePoseGraph(
    LoopModel model,
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, int iterations,
    const std::function<void()>& checkpoint,
    const std::function<void(int, int)>& progress, double time_budget_ms) {
  if (!std::isfinite(time_budget_ms) || time_budget_ms < 0)
    throw std::invalid_argument("Invalid graph solve time budget");
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  const auto remaining_ms = [&] {
    return time_budget_ms -
           std::chrono::duration<double, std::milli>(Clock::now() - started)
               .count();
  };
  ValidateGraph(initial, edges, iterations);
  if (checkpoint) checkpoint();

  StereoPoseGraphResult result;
  result.poses = initial;
  if (initial.size() == 1) {
    result.usable = true;
    return result;
  }
  if (time_budget_ms > 0 && remaining_ms() <= 0) {
    result.budget_exhausted = true;
    return result;
  }

  std::vector<GraphNode> nodes;
  nodes.reserve(initial.size());
  for (const auto& pose : initial) {
    const Vector3 center = pose.Center();
    const Eigen::Quaterniond quaternion(pose.rotation.transpose());
    nodes.push_back(
        {{center.x(), center.y(), center.z()},
         {quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z()}});
  }

  ceres::Problem problem;
  for (auto& node : nodes) {
    problem.AddParameterBlock(node.center.data(), 3);
    problem.AddParameterBlock(node.camera_to_world.data(), 4);
    ceres_compat::SetManifold(
        problem, node.camera_to_world.data(),
        model == LoopModel::kGravity4DoF ? new YawParameterization
                                         : ceres_compat::Quaternion());
  }
  for (const auto& edge : edges) {
    Matrix3 rotation = edge.measurement.rotation;
    if (model == LoopModel::kGravity4DoF)
      rotation = GravityRelativeRotation(initial[edge.from].rotation,
                                         initial[edge.to].rotation, rotation);
    auto* cost =
        new ceres::AutoDiffCostFunction<RelativePoseResidual, 6, 3, 4, 3, 4>(
            new RelativePoseResidual(edge, rotation));
    ceres::LossFunction* loss = edge.loop ? new ceres::HuberLoss(3.0) : nullptr;
    problem.AddResidualBlock(cost, loss, nodes[edge.from].center.data(),
                             nodes[edge.from].camera_to_world.data(),
                             nodes[edge.to].center.data(),
                             nodes[edge.to].camera_to_world.data());
  }
  problem.SetParameterBlockConstant(nodes.front().center.data());
  problem.SetParameterBlockConstant(nodes.front().camera_to_world.data());

  CheckpointCallback callback(checkpoint, progress, iterations);
  ceres::Solver::Options options;
  options.max_num_iterations = iterations;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.num_threads = 1;
  options.function_tolerance = 1e-12;
  options.gradient_tolerance = 1e-12;
  options.update_state_every_iteration = true;
  if (checkpoint || progress) options.callbacks.push_back(&callback);
  if (time_budget_ms > 0) {
    const double remaining = remaining_ms();
    if (remaining <= 0) {
      result.budget_exhausted = true;
      return result;
    }
    options.max_solver_time_in_seconds = remaining / 1000.0;
  }
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  callback.RethrowIfCancelled();
  result.budget_exhausted = time_budget_ms > 0 && remaining_ms() <= 0;

  result.initial_cost = summary.initial_cost;
  result.final_cost = summary.final_cost;
  result.iterations =
      std::max(0, static_cast<int>(summary.iterations.size()) - 1);
  if (!summary.IsSolutionUsable() || !std::isfinite(summary.initial_cost) ||
      !std::isfinite(summary.final_cost) ||
      summary.final_cost > summary.initial_cost) {
    return result;
  }

  std::vector<CameraPose> optimized;
  optimized.reserve(nodes.size());
  // Preserve the fixed gauge exactly, including its original matrix entries.
  optimized.push_back(initial.front());
  for (size_t i = 1; i < nodes.size(); ++i) {
    const auto& node = nodes[i];
    const Eigen::Quaterniond q(node.camera_to_world[0], node.camera_to_world[1],
                               node.camera_to_world[2],
                               node.camera_to_world[3]);
    CameraPose pose;
    pose.rotation = q.normalized().toRotationMatrix().transpose();
    const Vector3 center(node.center[0], node.center[1], node.center[2]);
    pose.translation = -pose.rotation * center;
    if (!pose.translation.allFinite() || !IsValidRotation(pose.rotation))
      return result;
    optimized.push_back(pose);
  }
  result.poses = std::move(optimized);
  result.usable = true;
  return result;
}
}  // namespace

StereoPoseGraphResult OptimizeStereoPoseGraph(
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, int iterations,
    const std::function<void()>& checkpoint,
    const std::function<void(int, int)>& progress) {
  return OptimizeStereoPoseGraph(initial, edges, iterations, checkpoint,
                                 progress, 0.0);
}

StereoPoseGraphResult OptimizeStereoPoseGraph(
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, int iterations,
    const std::function<void()>& checkpoint,
    const std::function<void(int, int)>& progress, double time_budget_ms) {
  return SolvePoseGraph(LoopModel::kSE3, initial, edges, iterations, checkpoint,
                        progress, time_budget_ms);
}

StereoPoseGraphResult OptimizeMetricPoseGraph(
    const std::vector<CameraPose>& initial,
    const std::vector<StereoPoseGraphEdge>& edges, LoopModel model,
    int iterations, const std::function<void()>& checkpoint,
    double time_budget_ms) {
  if (model != LoopModel::kGravity4DoF && model != LoopModel::kSE3)
    throw std::invalid_argument("Invalid metric loop model");
  return SolvePoseGraph(model, initial, edges, iterations, checkpoint, {},
                        time_budget_ms);
}
}  // namespace keyframe
