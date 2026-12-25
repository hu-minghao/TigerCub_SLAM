#include <cmath>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/stereo_pose_graph.h"

namespace {
using namespace keyframe;

void Require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

Matrix3 Rotation(double angle, const Vector3& axis) {
  return Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
}

void TestPolicy() {
  for (const bool mono : {true, false}) {
    StereoConfig config;
    config.monocular = mono;
    Require(ResolveLoopModel(config) == (mono ? LoopModel::kSim3 : LoopModel::kSE3),
            "visual mapping must retain its original gauge");
    config.online_vislam = PreintegrationMethod::kTangent;
    Require(ResolveLoopModel(config) == LoopModel::kGravity4DoF,
            "both VI rigs have metric scale and known gravity");
    for (auto model : {LoopModel::kOff, LoopModel::kSE3, LoopModel::kGravity4DoF}) {
      config.loop_model = ParseLoopModel(LoopModelName(model));
      Require(ResolveLoopModel(config) == model, "VI loop override ignored");
    }
    config.loop_model = LoopModel::kSim3;
    bool rejected = false;
    try { ResolveLoopModel(config); }
    catch (const std::invalid_argument&) { rejected = true; }
    Require(rejected, "Sim3 can silently change inertial scale");
    config.online_vislam.reset();
    config.loop_model = LoopModel::kGravity4DoF;
    rejected = false;
    try { ResolveLoopModel(config); }
    catch (const std::invalid_argument&) { rejected = true; }
    Require(rejected, "visual-only rig has no gravity direction");
  }
}

void TestTiltedLoop() {
  // A non-level sensor, and headings crossing the +/-pi cut.
  std::vector<CameraPose> nodes;
  std::vector<StereoPoseGraphEdge> edges;
  for (int i = 0; i < 10; ++i) {
    CameraPose p{Rotation(3.08 + .02 * i, Vector3::UnitZ()) *
                     Rotation(.6 + .03 * i, {1., 2., .1}),
                 {.22 * i, .16 * i, .015 * i}};
    nodes.push_back(Inverse(p));
    if (i) edges.push_back({i-1, i, Compose(nodes[i-1], p), .03, .01});
  }
  auto desired = Inverse(nodes.back());
  desired.rotation = Rotation(-.025, Vector3::UnitZ()) *
                     Rotation(.018, Vector3::UnitX()) * desired.rotation;
  desired.translation += Vector3(.1, .02, -.05);
  edges.push_back({0, 9, Compose(nodes.front(), desired), .02, .008, true});
  const auto four = OptimizeMetricPoseGraph(nodes, edges, LoopModel::kGravity4DoF);
  const auto six = OptimizeMetricPoseGraph(nodes, edges, LoopModel::kSE3);
  // In a gravity graph the measured roll/pitch discrepancy cannot be
  // reduced. It must not push a good yaw/translation into the Huber tail.
  auto untilted = edges;
  auto level = desired;
  level.rotation = Rotation(-.025, Vector3::UnitZ()) * nodes.back().rotation.transpose();
  untilted.back().measurement = Compose(nodes.front(), level);
  const auto yaw = OptimizeMetricPoseGraph(nodes, untilted, LoopModel::kGravity4DoF);
  Require(yaw.usable && std::abs(yaw.initial_cost - four.initial_cost) < 1.e-8 &&
              (yaw.poses.back().Center() - four.poses.back().Center()).norm() < 1.e-8,
          "Fixed roll and pitch should not downweight a gravity loop");
  for (const auto* fit : {&four, &six}) {
    Require(fit->usable && fit->final_cost < fit->initial_cost, "no descent");
    Require((fit->poses[0].Center() - nodes[0].Center()).norm() < 1.e-12,
            "gauge moved");
    Require((fit->poses.back().Center() - desired.translation).norm() < .02,
            "relative translation not corrected in metres");
    Require((fit->poses.back().rotation - nodes.back().rotation).norm() > .01,
            "yaw correction missing");
  }
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto& r = four.poses[i].rotation;
    Require((r.col(2) - nodes[i].rotation.col(2)).norm() < 1.e-12,
            "4DoF changed measured gravity in the body");
    Require(std::abs(r.determinant() - 1.) < 1.e-12, "scale changed");
  }
  Require((six.poses.back().rotation.col(2) - nodes.back().rotation.col(2)).norm() > .005,
          "SE3 comparison must permit tilt");
}
}  // namespace

int main() {
  try {
    TestPolicy();
    TestTiltedLoop();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
