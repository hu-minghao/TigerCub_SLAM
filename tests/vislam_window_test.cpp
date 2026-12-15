#include <algorithm>
#include <stdexcept>

#include "../src/optimization/vislam_factors.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
const Camera camera{400, 400, 320, 240, .1};

void StoppedBaseline() {
  VislamWindow window;
  window.keyframe_capacity = 3;
  // The first, even more distant frame has no overlap. Frame 1 sees the
  // same scene as the stop. Subsequent keyframes have almost zero motion.
  for (int i = 0; i < 100; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    const double x = i == 0 ? -2. : i == 1 ? -1. : .001 * (i % 3);
    f.state.SetPose(Matrix3::Identity(), {x, 0, 0});
    WindowGeometry geometry;
    for (int p = 0; p < 30; ++p) {
      auto& track = geometry.tracks.emplace_back();
      track.position = {.01 * p, .2, 4. + .01 * p};
      for (size_t j = 0; j < window.frames.size(); ++j) {
        const int id = window.frames[j].id;
        // First lose all support, then change feature ids at the stop.
        if (!id || (i >= 20 && i < 25) || id >= 40) continue;
        track.observations.emplace_back(j, Observation{});
      }
    }
    const auto drop = window.SelectRemoval(geometry);
    if (i < 3) {
      Check(!drop, "Premature keyframe removal");
      continue;
    }
    Check(drop && window.protected_id == 1 && window.frames[*drop].id != 1 &&
              window.frames[*drop].id != i,
          "Lost the only useful baseline at a prolonged stop");
    window.frames.erase(window.frames.begin() + *drop);
    if (i >= 40)
      Check(window.frames[1].id < 40, "Lost the supporting endpoint");
  }
  auto& moving = window.frames.emplace_back();
  moving.id = 100;
  moving.state.SetPose(Matrix3::Identity(), {3., 0, 0});
  Check(window.SelectRemoval({}) && window.protected_id == -1,
        "Disconnected baseline stayed locked after departure");
  WindowGeometry same;
  for (size_t j = 0; j < window.frames.size(); ++j)
    window.frames[j].state.SetPose(
        Eigen::AngleAxisd(.3 * j, Vector3::UnitY()).toRotationMatrix(),
        Vector3::Zero());
  for (int p = 0; p < 10; ++p) {
    auto& track = same.tracks.emplace_back();
    track.position = {0., .1 * p, 4.};
    for (size_t j = 0; j < window.frames.size(); ++j)
      track.observations.emplace_back(j, Observation{});
  }
  Check(window.SelectRemoval(same) && window.protected_id == -1,
        "Pure rotation reported a triangulation baseline");
}

void CheckJacobian(ceres::CostFunction* raw, std::vector<double*> params) {
  const std::unique_ptr<ceres::CostFunction> cost(raw);
  const int n = cost->num_residuals();
  Eigen::VectorXd r(n), plus(n), minus(n);
  for (size_t b = 0; b < params.size(); ++b) {
    const int cols = cost->parameter_block_sizes()[b];
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> j(
        n, cols);
    std::vector<double*> jac(params.size(), nullptr);
    jac[b] = j.data();
    Check(cost->Evaluate(params.data(), r.data(), jac.data()),
          "Factor evaluation failed");
    for (int k = 0; k < cols; ++k) {
      double& value = params[b][k];
      const double old = value, h = 1e-6;
      value = old + h;
      Check(cost->Evaluate(params.data(), plus.data(), nullptr),
            "Positive perturbation");
      value = old - h;
      Check(cost->Evaluate(params.data(), minus.data(), nullptr),
            "Negative perturbation");
      value = old;
      Check(((plus - minus) / (2 * h) - j.col(k)).norm() < 1e-5,
            "Wrong window factor Jacobian");
    }
  }
}
void Jacobians() {
  StereoFactorFactory factory(camera);
  WindowGeometry geometry;
  geometry.factory = &factory;
  geometry.scale = 1.01;
  geometry.body_from_camera = {
      Eigen::AngleAxisd(.25, Vector3::UnitX()).toRotationMatrix(),
      {.1, .2, .15}};
  State a, b;
  a.SetPose(Eigen::AngleAxisd(.21, Vector3::UnitY()).toRotationMatrix(),
            {.2, .1, -.3});
  b.SetPose(Eigen::AngleAxisd(-.54, Vector3::UnitZ()).toRotationMatrix(),
            {.5, .2, .3});
  Vector3 point(.25, .1, 4.);
  CheckJacobian(PixelCost(geometry, {1, {310, 235}, 300}),
                {a.pose.data(), point.data()});
  WindowPrior prior;
  prior.ids = {1, 2};
  prior.reference = {b, a};
  prior.root = Eigen::MatrixXd::Random(30, 30);
  prior.offset = Eigen::VectorXd::Random(30);
  CheckJacobian(PriorCost(prior), {a.pose.data(), b.pose.data()});
}

void MixedWindow() {
  StereoFactorFactory factory(camera);
  VislamWindow window;
  window.keyframe_capacity = 3;
  const ImuNoise noise{.002, .03, .00002, .003};
  for (int i = 0; i <= 32; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.keyframe = i % 2 == 0 || i > 22;
    f.state.SetPose(Matrix3::Identity(), {.05 * i, 0, 0});
    f.state.Velocity() = Vector3::UnitX();
    if (!i) {
      f.visual.reference = f.state;
      f.visual.root.diagonal().setConstant(1e5);
      continue;
    }
    for (int j = 0; j <= 10; ++j)
      f.from_previous.push_back(
          {(10 * (i - 1) + j) * 5000000LL, Vector3::Zero(), -window.Gravity()});
    WindowGeometry geometry;
    geometry.factory = &factory;
    for (int p = 0; p <= 24; ++p) {
      auto& t = geometry.tracks.emplace_back();
      t.point = p;
      const Vector3 truth(.15 * (p % 6) - .3, .2 * (p / 6) - .3, 4.);
      t.position = truth + Vector3(.01, -.01, .02);
      for (size_t j = 0; j < window.frames.size(); ++j) {
        const int id = window.frames[j].id;
        // Track 24 is born on ordinary frame 1, retired at step 7.
        if (p == 24 && (id == 0 || i > 7)) continue;
        const float u = 320 + 100 * (truth.x() - .05 * id),
                    v = 240 + 100 * truth.y();
        t.observations.emplace_back(j, Observation{p, {u, v}, u - 10});
      }
    }
    Check(window.Solve(noise, PreintegrationMethod::kTangent, &geometry),
          "Joint stereo/IMU solve failed");
    Check((geometry.tracks.front().position - Vector3(-.3, -.3, 4.)).norm() <
              1e-4,
          "Joint solve did not recover shared XYZ");
    Check(std::abs(window.frames.back().state.Position().x() - .05 * i) < 1e-5,
          "Interior marginalization changed constant velocity");
    if (i < 6) continue;
    const size_t expected = i <= 22 ? 6 : i <= 24 ? 5 : i <= 26 ? 4 : 3;
    Check(window.prior && window.frames.size() == expected &&
              window.prior->ids.size() == expected &&
              window.frames.front().id == 0 && window.protected_id == 0,
          "Wrong surviving baseline/prior");
    if (i > 22 && i <= 27 && i % 2)
      Check(window.expired_id == i - 6 && window.dropped_id >= 0,
            "Ordinary expiration must coexist with keyframe removal");
    if (i <= 22 && i % 2)
      Check(window.dropped_id == i - 6, "Wrong ordinary frame removed");
    if (i == 7)
      Check(window.frames.back().absorbed.count(24),
            "Retired pixels were not consumed");
    for (size_t j = 1; j < window.frames.size(); ++j) {
      const auto& state = window.frames[j];
      Check(window.prior->ids[j] == state.id &&
                state.from_previous.empty() ==
                    (state.id > window.frames[j - 1].id + 1),
            "Duplicate or missing IMU edge after interior removal");
    }
  }
}
}  // namespace
void TestVislamWindow() {
  StoppedBaseline();
  Jacobians();
  MixedWindow();
}
