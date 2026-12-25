#include <iostream>
#include <stdexcept>

#include "../src/loop/metric_loop_origin.h"
#include "../src/loop/metric_visit.h"
#include "../src/optimization/vislam_projection.h"
#include "tiger_vslam/metric_loop.h"
#include "tiger_vslam/online_vislam.h"

namespace {
using namespace keyframe;

void Check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

void TestDepthSource() {
  inertial::ViewProjection camera({430., 425., 320., 240., .09}, nullptr);
  Observation o{3, {320.f, 240.f}};
  const Vector3 local(0., 0., 2.);
  const Vector3 metric(0., 0., 2.2);
  Check(MetricLoopPoints{local, metric}.Select(camera, o) == metric,
        "Jointly estimated depth lost on the way to loop verification");
  o.right = 320. - 430. * .09 / local.z();
  Check(MetricLoopPoints{local, metric}.Select(camera, o) == local,
        "Newer stereo disparity disagrees with the old history point");
  o.right = -1.;
  Check(MetricLoopPoints{local, {}}.Select(camera, o) == local &&
            MetricLoopPoints{local, Vector3(.1, 0., 2.)}.Select(camera, o) == local &&
            MetricLoopPoints{local, Vector3(0., 0., 6.)}.Select(camera, o) == local,
        "Unvalidated or inconsistent loop geometry replaced a local landmark");
}

void TestVerification() {
  inertial::ViewProjection camera({430., 425., 320., 240., .09}, nullptr);
  const CameraPose correct{
      Eigen::AngleAxisd(.03, Vector3(.1, -.4, .7).normalized()).toRotationMatrix(),
      {-.075, .035, .02}};
  std::vector<Landmark> points;
  std::vector<Observation> matches;
  for (int i = 0; i < 90; ++i) {
    double depth = 1.5 + .33 * (i % 7);
    points.push_back({depth * Vector3(.11 * (i % 10 - 5), .09 * (i / 10 - 4), 1.)});
    auto& o = matches.emplace_back();
    o.point = i;
    Check(camera.Left(correct.Transform(points.back().position), o.pixel), "projection");
    if (i % 5 == 0) o.pixel += cv::Point2f(12, -18);
  }
  const auto result = FitMetricLoop(camera, {}, points, matches);
  Check(result && result->inliers == 72 && result->median_px < .01, "outlier gate");
  Check((result->target_from_host.translation - correct.translation).norm() < .0001 &&
            (result->target_from_host.rotation - correct.rotation).norm() < .0001,
        "recover relative transform without scale");
  // The same pixel support in a further scene constrains rotation just as
  // well, but its metric translation is proportionately less certain.
  auto far = points;
  for (auto& p : far) p.position *= 3.;
  const auto distant = FitMetricLoop(camera, {}, far, matches);
  Check(distant && result->translation_sigma_m > 0. && result->rotation_sigma_rad > 0. &&
            std::abs(distant->translation_sigma_m / result->translation_sigma_m - 3.) < .01 &&
            std::abs(distant->rotation_sigma_rad / result->rotation_sigma_rad - 1.) < .01,
        "PnP confidence ignored range or applied metric scale to angles");
  matches.resize(6);
  Check(!FitMetricLoop(camera, {}, points, matches), "too few independent pixels");
  matches.resize(40, matches[0]);
  Check(!FitMetricLoop(camera, {}, points, matches), "duplicated matches");
}

void TestGravityReconstructionAfterSE3() {
  ImuOdometrySample sample{};
  sample.odom_from_body.translation = {1., 3., -2.};
  sample.velocity = {1., -.5, 2.};
  sample.gravity_from_odom.translation = {0., .4, .2};
  const auto gravity = sample.GravityFromBody();
  const auto body_velocity = sample.BodyVelocity();
  sample.Reexpress({Eigen::AngleAxisd(.03, Vector3::UnitX()).toRotationMatrix(),
                    {.02, .01, -.03}});
  Check((sample.GravityFromBody().translation - gravity.translation).norm() < 1.e-12 &&
            (sample.GravityFromBody().rotation - gravity.rotation).norm() < 1.e-12 &&
            (sample.BodyVelocity() - body_velocity).norm() < 1.e-12,
        "loop frame must not rotate physical IMU gravity or body velocity");
}

void TestDelayedMapRefit() {
  CameraPose published;
  published.translation = {7., 2., 0.};
  const CameraPose earlier{Matrix3::Identity(), {1., 0., 0.}};
  const CameraPose later{Eigen::AngleAxisd(.2, Vector3::UnitZ()).toRotationMatrix(),
                         {1., .1, 0.}};
  const std::vector<MetricRefit> refresh{{1000, earlier}, {3000, later}};
  auto result = RefitMetricNode(refresh, 2000, published);
  const auto expected = Eigen::AngleAxisd(.1, Vector3::UnitZ()).toRotationMatrix();
  Check(result && (result->rotation - expected).norm() < 1.e-12 &&
            (result->translation - (expected * published.translation +
                                    Vector3(1., .05, 0.))).norm() < 1.e-12,
        "new keyframe geometry in the active history was not propagated");
  Check(!RefitMetricNode(refresh, 999, published) &&
            !RefitMetricNode(refresh, 3001, published),
        "a window cannot modify poses beyond its temporal support");
  Check((RefitMetricNode(refresh, 3000, published)->translation -
         later.Transform(published.translation)).norm() < 1.e-12,
        "a time-aligned refit must be exact");
}

void TestKeyframeSpacing() {
  const CameraPose step{Eigen::AngleAxisd(.2, Vector3::UnitX()).toRotationMatrix(),
                        {.4, 0., 0.}};
  const auto one = MetricOdometryNoise(.5, step);
  const auto both = MetricOdometryNoise(1., Compose(step, step));
  Check(std::abs(both.first * both.first - 2 * one.first * one.first) < 1.e-12 &&
            std::abs(both.second * both.second - 2 * one.second * one.second) < 1.e-14,
        "changing keyframe stride changed accumulated odometry information");
  const auto stopped = MetricOdometryNoise(.5, {});
  Check(stopped.first > 0. && stopped.second > 0. &&
            stopped.first < one.first && stopped.second < one.second,
        "time and motion must both contribute to odometry uncertainty");
}
void TestCorrelatedVisits() {
  constexpr int64_t second = 1000000000LL;
  std::vector<StereoPoseGraphEdge> edges;
  std::vector<MetricVisit> visits;
  auto add = [&](int host, int query) {
    edges.push_back({0, 1, {}, .002, .0002, false});
    for (int i = 0; i < 2; ++i)
      edges.push_back({i, i + 2, {}, .04, .005, true});
    AddMetricVisit(edges, visits, host * second, query * second, 15.);
  };
  add(100, 200);
  const auto original = edges;
  add(100, 200);
  add(100, 200);
  for (const auto& e : edges) {
    if (e.loop) {
      Check(std::abs(e.translation_sigma_m - std::sqrt(3.) * .04) < 1.e-12 &&
                std::abs(e.rotation_sigma_rad - std::sqrt(3.) * .005) < 1.e-12,
            "repeating a visit tripled the same map information");
    } else {
      Check(e.translation_sigma_m == .002 && e.rotation_sigma_rad == .0002,
            "loop correlation changed the local VI factors");
    }
  }
  add(100, 500);
  Check(edges.back().translation_sigma_m == original.back().translation_sigma_m,
        "independent exposure intervals lost information");
  add(105, 510);
  Check(edges.back().translation_sigma_m > .04 &&
            edges.back().translation_sigma_m < std::sqrt(2.) * .04,
        "partial overlap should share part of the information");
}

void TestPublishedOriginOnRestart() {
  MetricLoopOrigin output;
  const Vector3 pivot(1., 2., 3.);
  const CameraPose first{
      Eigen::AngleAxisd(.018, Vector3::UnitZ()).toRotationMatrix(),
      Vector3(.1, .02, -.02)};
  output.SetTarget(first);
  for (int i = 0; i < 12; ++i) output.Advance(pivot, .05);
  const auto published = output.Applied();
  Check((published.translation - first.translation).norm() > .01 &&
            published.translation.norm() > .01, "expected a partial correction");
  output.Reset(true);
  output.Advance(pivot, .05);
  Check((output.Applied().Transform(pivot) - published.Transform(pivot)).norm() < 1.e-10,
        "a window restart lost the published correction or applied an old target");
  const CameraPose next{Matrix3::Identity(), Vector3(.05, .02, -.04)};
  output.SetTarget(next);
  output.SetTarget(next);  // A refit replaces its predecessor.
  const auto expected = Compose(published, next);
  Check((output.Target().Transform(pivot) - expected.Transform(pivot)).norm() < 1.e-10,
        "a new graph must correct the retained origin exactly once");
  output.Reset(false);
  output.SetTarget(next);
  Check(output.Applied().translation.norm() == 0. &&
            (output.Target().Transform(pivot) - next.Transform(pivot)).norm() < 1.e-10,
        "correction leaked across disconnected VI segments");
}
void TestCorrectionAtDistantPivot() {
  const Vector3 pivot(123., -86., 3.);
  const auto rotation = Eigen::AngleAxisd(.05, Vector3::UnitZ()).toRotationMatrix();
  const CameraPose target{rotation, pivot - rotation * pivot + Vector3(.04, -.02, .01)};
  CameraPose applied;
  for (size_t i = 0; i < 300; ++i) {
    const auto previous = applied.Transform(pivot);
    AdvanceMetricCorrection(target, pivot, .05, applied);
    Check((applied.Transform(pivot) - previous).norm() < .005,
          "origin lever arm leaked into the published trajectory");
    Check((applied.rotation.col(2) - Vector3::UnitZ()).norm() < 1.e-12, "tilt accumulated");
  }
  Check((target.Transform(pivot) - applied.Transform(pivot)).norm() < .0001 &&
            (applied.rotation - target.rotation).norm() < .0001,
        "bounded correction did not converge");
}
}  // namespace

int main() {
  try {
    TestDepthSource();
    TestVerification();
    TestGravityReconstructionAfterSE3();
    TestCorrelatedVisits();
    TestPublishedOriginOnRestart();
    TestCorrectionAtDistantPivot();
    TestDelayedMapRefit();
    TestKeyframeSpacing();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
