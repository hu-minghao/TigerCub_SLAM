#include "tiger_vslam/stereo_direct.h"
#include "tiger_vslam/landmark_range.h"

#include <ceres/ceres.h>

#include <array>
#include <iostream>
#include <map>
#include <memory>

#include "tiger_vslam/stereo_direct_residuals.h"
namespace keyframe {
namespace {
struct Variable {
  std::array<double, 8> values{};
  explicit Variable(const CameraPose& pose) {
    const Eigen::AngleAxisd angle(pose.rotation);
    const Vector3 v = angle.axis() * angle.angle();
    for (int k = 0; k < 3; ++k) {
      values[k] = v[k];
      values[k + 3] = pose.translation[k];
    }
  }
  CameraPose Pose() const {
    const Vector3 v(values[0], values[1], values[2]);
    return {v.norm() > 1e-12
                ? Eigen::AngleAxisd(v.norm(), v.normalized()).toRotationMatrix()
                : Matrix3::Identity(),
            Vector3(values[3], values[4], values[5])};
  }
};
class Checkpoint : public ceres::IterationCallback {
 public:
  explicit Checkpoint(const std::function<void()>& callback)
      : callback_(callback) {}
  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary& summary) override {
    std::cout << "Photometric iteration " << summary.iteration << ": cost "
              << summary.cost << std::endl;
    if (callback_) callback_();
    return ceres::SOLVER_CONTINUE;
  }

 private:
  const std::function<void()>& callback_;
};
struct Track {
  int host = -1;
  Observation anchor;
  double rho = 0;
  std::vector<std::pair<int, Observation>> targets;
};
}  // namespace
bool PhotometricBundle::Optimize(
    std::vector<StereoFrame>& frames, std::vector<Landmark>& points,
    const std::vector<int>& keyframes,
    const std::function<StereoImages(int)>& read, int iterations,
    const std::function<void()>& checkpoint) const {
  if (keyframes.size() < 2) return false;
  std::map<int, Variable> variables;
  std::map<int, cv::Mat> images;
  std::vector<Track> tracks(points.size());
  for (int index : keyframes) {
    if (checkpoint) checkpoint();
    variables.emplace(index, Variable(frames.at(index).pose));
    images.emplace(index, read(index).left);
    for (const auto& feature : frames[index].observations) {
      if (feature.right < 0) continue;
      auto& track = tracks.at(feature.point);
      if (track.host < 0) {
        const double depth =
            frames[index].pose.Transform(points[feature.point].position).z();
        if (!std::isfinite(depth) || depth < kMinLandmarkRange ||
            depth > kMaxLandmarkRange)
          continue;
        track.host = index;
        track.anchor = feature;
        track.rho = 1 / depth;
      } else if (track.host != index)
        track.targets.emplace_back(index, feature);
    }
  }
  ceres::Problem problem;
  auto ordering = std::make_shared<ceres::ParameterBlockOrdering>();
  size_t selected = 0, patches = 0, eligible = 0, ordinal = 0;
  for (const auto& track : tracks)
    eligible += static_cast<size_t>(track.host >= 0 && !track.targets.empty());
  const size_t stride = std::max(size_t(1), (eligible + 29999) / 30000);
  for (auto& track : tracks) {
    if (track.host < 0 || track.targets.empty() || selected >= 30000) continue;
    if (ordinal++ % stride) continue;
    direct::Patch patch;
    patch.camera = camera_;
    patch.pixel = track.anchor.pixel;
    bool valid = true;
    double mean = 0, squared = 0;
    for (int k = 0; k < 8; ++k) {
      double value;
      if (!direct::Sample(images.at(track.host),
                          double(patch.pixel.x + direct::kPattern[k][0]),
                          double(patch.pixel.y + direct::kPattern[k][1]),
                          value)) {
        valid = false;
        break;
      }
      patch.intensities[k] = value;
      mean += value;
      squared += value * value;
    }
    if (!valid || squared / 8 - mean * mean / 64 < 16) continue;
    auto* host = variables.at(track.host).values.data();
    bool used = false;
    for (const auto& target : track.targets) {
      auto* state = variables.at(target.first).values.data();
      patch.target = images.at(target.first);
      std::array<double, 8> initial;
      if (!patch(host, state, &track.rho, initial.data())) continue;
      double error = 0;
      for (double v : initial) error += v * v;
      if (error > 8 * 4) continue;
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<direct::Patch, 8, 8, 8, 1>(
              new direct::Patch(patch)),
          new ceres::HuberLoss(3), host, state, &track.rho);
      problem.AddResidualBlock(
          new ceres::AutoDiffCostFunction<direct::Reprojection, 3, 8, 8, 1>(
              new direct::Reprojection{camera_, track.anchor, target.second}),
          new ceres::HuberLoss(2), host, state, &track.rho);
      ordering->AddElementToGroup(host, 1);
      ordering->AddElementToGroup(state, 1);
      ++patches;
      used = true;
    }
    if (!used) continue;
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<direct::StereoDepth, 1, 1>(
            new direct::StereoDepth{track.anchor.pixel.x - track.anchor.right,
                                    camera_.fx * camera_.baseline}),
        new ceres::HuberLoss(2), &track.rho);
    problem.SetParameterLowerBound(&track.rho, 0, 1. / 65);
    problem.SetParameterUpperBound(&track.rho, 0, 1. / kMinLandmarkRange);
    ordering->AddElementToGroup(&track.rho, 0);
    ++selected;
  }
  if (!patches) return false;
  for (auto& item : variables) {
    auto* state = item.second.values.data();
    if (!problem.HasParameterBlock(state)) continue;
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<direct::BrightnessPrior, 2, 8>(
            new direct::BrightnessPrior),
        nullptr, state);
    problem.SetParameterLowerBound(state, 6, -.7);
    problem.SetParameterUpperBound(state, 6, .7);
    problem.SetParameterLowerBound(state, 7, -60);
    problem.SetParameterUpperBound(state, 7, 60);
    if (item.first == keyframes.front())
      problem.SetParameterBlockConstant(state);
  }
  ceres::Solver::Options options;
  options.max_num_iterations = iterations;
  options.linear_solver_type = ceres::ITERATIVE_SCHUR;
  options.preconditioner_type = ceres::SCHUR_JACOBI;
  options.linear_solver_ordering = ordering;
  options.max_linear_solver_iterations = 100;
  options.num_threads = 2;
  options.function_tolerance = 1e-7;
  Checkpoint callback(checkpoint);
  options.callbacks.push_back(&callback);
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  std::cout << "Joint photometric BA: " << selected << " depths, " << patches
            << " patches; " << summary.BriefReport() << std::endl;
  if (!summary.IsSolutionUsable())
    throw std::runtime_error("Photometric BA failed: " + summary.BriefReport());
  bool changed = false;
  for (const auto& item : variables) {
    const auto pose = item.second.Pose();
    auto& current = frames[item.first].pose;
    changed |= current.rotation != pose.rotation ||
               current.translation != pose.translation;
    current = pose;
  }
  for (size_t i = 0; i < tracks.size(); ++i) {
    const auto& track = tracks[i];
    if (track.host < 0 || !problem.HasParameterBlock(&track.rho)) continue;
    const double z = 1 / track.rho;
    const Vector3 local((track.anchor.pixel.x - camera_.cx) * z / camera_.fx,
                        (track.anchor.pixel.y - camera_.cy) * z / camera_.fy,
                        z);
    const auto& pose = frames[track.host].pose;
    const Vector3 position =
        pose.rotation.transpose() * (local - pose.translation);
    changed |= points[i].position != position;
    points[i].position = position;
  }
  return changed;
}
}  // namespace keyframe
