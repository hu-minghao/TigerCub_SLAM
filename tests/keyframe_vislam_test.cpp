#include <Eigen/QR>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "../src/optimization/vislam_reobservation.h"
#include "../src/pipeline/stereo_vi_seed.h"
#include "tiger_vslam/imu_playback.h"
#include "tiger_vslam/inertial_residuals.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/vislam_calibration.h"
#include "tiger_vslam/vislam_observability.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;
const ImuNoise noise{.002, .03, .00002, .003};
void Check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
// Two visits to a textured wall with disjoint tracks. A single bad
// exposure can match three good targets but must not count as three votes.
void RevisitTest() {
  cv::Mat left(480, 640, CV_8U);
  cv::RNG(582).fill(left, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(left, left, {5, 5}, 1.);
  StereoRigCalibration rig;
  rig.left = rig.right = {
      CameraProjection::kPinhole, 640, 480, {440, 440, 320, 240}, {}};
  rig.body_from_right(0, 3) = .11;
  // Deliberately repeat the very same texture. A single shifted exposure
  // seen from many hosts must never vote multiple times. A fast pass needs
  // new support on both sides, even within a single regular probe period.
  for (int scenario : {0, 1, 2}) {
    const bool short_visit = scenario != 0;
    const bool moving = scenario == 1;
    std::vector<int64_t> times;
    std::vector<cv::Mat> images(6);
    std::vector<int> shifts(6);
    for (int i = 0; i < 6; ++i) {
      times.push_back(1 + (i / 3) * 14000000000LL +
                      (i % 3) * (short_visit ? 200000000LL : 2000000000LL));
      shifts[i] = (i >= 3 ? 7 : 0) + (moving ? (i % 3) * 8 : 0);
      cv::warpAffine(left, images[i], cv::Matx23d(1, 0, shifts[i], 0, 1, 0),
                     left.size());
    }
    StereoSequence reader(rig, times, [&](int id) {
      return StereoImages{images[id], images[id]};
    });
    const auto& camera = reader.camera();
    for (int count : {0, 1, 2, 3}) {
      std::vector<StereoFrame> views(times.size());
      std::vector<Landmark> points;
      constexpr double depth = 4.;
      for (size_t j = 0; j < views.size(); ++j) {
        auto& view = views[j];
        view.id = static_cast<int>(j);
        view.timestamp = times[j];
        const int dx = shifts[j];
        const int error = view.id >= 6 - count ? 6 : 0;
        view.pose.translation.x() = (dx + error) * depth / camera.fx;
        for (int y = 55; y < 440; y += 45) {
          for (int x = j < 3 ? 60 : 80; x < 600; x += 45) {
            auto& o = view.observations.emplace_back();
            o.pixel = cv::Point2f(x + dx, y);
            o.point = static_cast<int>(points.size());
            points.emplace_back().position =
                depth * Vector3((x - camera.cx - error) / camera.fx,
                                (y - camera.cy) / camera.fy, 1.);
          }
        }
      }
      const auto before = views.front().observations.size();
      ReobservationStats stats;
      const bool recovered =
          RecoverRevisits(reader, views, points, 1., {}, stats);
      const bool expected = count == 3 && (!short_visit || moving);
      Check(recovered == expected, "Incorrect revisit decision in scenario " +
                                       std::to_string(scenario) + " with " +
                                       std::to_string(count) + " shifts");
      Check(stats.revisit_support <= static_cast<size_t>(count),
            "Reused the same exposure to confirm a revisit");
      Check(recovered ? stats.linked > 30
                      : stats.linked == 0 &&
                            views.front().observations.size() == before,
            "Unexpected change in the private observation graph");
    }
  }
}

void RecentProjectionTest() {
  // The fourth exposure is absent from the graph. Its image contains
  // the same plane, shifted by a known translation. No 3-D estimate or
  // pixel from that exposure is available when selecting the hosts.
  cv::Mat texture(480, 640, CV_8U);
  cv::RNG(628).fill(texture, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(texture, texture, {5, 5}, 1.);
  StereoRigCalibration rig;
  rig.left = rig.right = {
      CameraProjection::kPinhole, 640, 480, {440, 440, 320, 240}, {}};
  rig.body_from_right(0, 3) = .11;
  std::vector<int64_t> times = {1, 250000001, 500000001, 550000001, 600000001};
  StereoSequence reader(rig, times, [&](int id) {
    cv::Mat image;
    cv::warpAffine(texture, image, cv::Matx23d(1, 0, id * 8, 0, 1, 0),
                   texture.size());
    if (id == 4) image.setTo(0);
    return StereoImages{image, image};
  });
  const auto& camera = reader.camera();
  std::vector<Landmark> points;
  std::vector<int> ids;
  std::vector<size_t> support;
  std::vector<StereoFrame> views(3);
  for (int j = 0; j < 3; ++j) {
    views[j].id = j;
    views[j].timestamp = times[j];
    views[j].pose.translation.x() = j * 8. * 4. / camera.fx;
  }
  for (int y = 50; y < 440; y += 50) {
    for (int x = 50; x < 570; x += 50) {
      const int k = points.size();
      ids.push_back(1000 + 3 * k);
      points.emplace_back().position = 4. * Vector3(
          (x - camera.cx) / camera.fx, (y - camera.cy) / camera.fy, 1.);
      support.push_back(k % 4 == 0 ? 2 : 3);
      for (auto& view : views)
        view.observations.push_back({k, cv::Point2f(x + 8 * view.id, y)});
    }
  }
  HistoryPatches history(reader, StereoConfig{});
  history.RememberRecent(views, points, ids, support, 500);
  CameraPose predicted;
  predicted.translation.x() = 25. * 4. / camera.fx;
  const auto matched = history.TrackRecent(3, times[3], predicted);
  Check(matched.size() > 40, "Failed to recover mature history rays");
  for (const auto& o : matched) {
    const int k = (o.point - 1000) / 3;
    const auto& base = views.front().observations.at(k);
    Check(o.point == ids.at(k) && support.at(k) == 3 && !o.binding &&
              cv::norm(o.pixel - base.pixel - cv::Point2f(24, 0)) < .3,
          "Expected independently measured pixels at original map ids");
  }
  Check(history.TrackRecent(2, times[2], predicted).empty() &&
            history.TrackRecent(4, times[4], predicted).empty(),
        "Reused a previous exposure or hallucinated pixels on a blank image");
  history.ClearHosts();
  Check(history.TrackRecent(3, times[3], predicted).empty(),
        "Carried history tracks across a segment reset");

  // Retire the same plane after four monocular views. A revisit with a
  // larger baseline must include triangulation uncertainty in pixel space.
  rig.monocular = true;
  times.back() = 3200000001LL;
  StereoSequence mono(rig, times, [&](int id) {
    cv::Mat image;
    cv::warpAffine(texture, image, cv::Matx23d(1, 0, id * 8, 0, 1, 0),
                   texture.size());
    return StereoImages{image, {}};
  });
  views.push_back(views.back());
  views.back().id = 3;
  views.back().timestamp = times[3];
  views.back().pose.translation.x() = 24. * 4. / camera.fx;
  for (auto& o : views.back().observations) o.pixel.x += 8.f;
  HistoryPatches archive(mono, StereoConfig{});
  archive.Remember(views, points, ids);
  StereoFrame next;
  next.id = 4;
  next.timestamp = times.back();
  next.pose.translation.x() = 32. * 4. / camera.fx;
  const auto seen = archive.Revisit(next, {});
  Check(seen.size() >= 20, "No monocular archive matches on a textured plane");
  for (const auto& hit : seen) {
    const Eigen::Matrix2d reduction = .25 * Eigen::Matrix2d::Identity() -
                                      hit.whitening.transpose() * hit.whitening;
    Check(hit.whitening.determinant() > 0. && reduction(0, 0) > 0. &&
              reduction.determinant() > 0.,
          "Monocular archive ignored uncertainty of triangulated depth");
  }
}

void StereoPitchTest() {
  cv::Mat left(480, 640, CV_8U);
  cv::RNG(932).fill(left, cv::RNG::UNIFORM, 0, 255);
  cv::GaussianBlur(left, left, {5, 5}, 1.2);
  const auto shifted = [&](double pixels) {
    const cv::Matx23d affine(1, 0, -9, 0, 1, -pixels);
    cv::Mat right;
    cv::warpAffine(left, right, affine, left.size());
    return StereoImages{left, right};
  };
  StereoRigCalibration rig;
  rig.left = rig.right =
      {CameraProjection::kPinhole, 640, 480, {440, 440, 320, 240}, {}};
  rig.body_from_right(0, 3) = .11;
  const StereoSequence source(rig, {1, 2, 3}, [&](int) { return shifted(1.6); });
  const auto pitch = EstimateStereoPitch(source.camera(), source.Read(0));
  Check(pitch.accepted && pitch.radians < 0 && pitch.before_px > 1.2 &&
            pitch.after_px < .3,
        "Vertical stereo discrepancy not recovered");
  const auto corrected = source.WithRightPitch(pitch.radians);
  const auto check = EstimateStereoPitch(corrected.camera(), corrected.Read(0));
  Check(!check.accepted && check.check >= 30 && check.before_px < .3 &&
            corrected.physicalModel()->fingerprint() !=
                source.physicalModel()->fingerprint() &&
            corrected.body_from_camera() == source.body_from_camera() &&
            std::abs(corrected.camera().baseline - .11) < 1e-8,
        "Corrected rig failed its independent stereo check");
  Check(!EstimateStereoPitch(source.camera(), shifted(.1)).accepted,
        "Nominal stereo rig changed");
  const auto blank = cv::Mat::zeros(left.size(), CV_8U);
  Check(!EstimateStereoPitch(source.camera(), {blank, blank}).accepted,
        "Unobservable pitch accepted");
}
void RotatingSpecificForce() {
  // Constant body-x force under constant yaw has a closed-form world integral.
  std::vector<ImuSample> samples;
  for (int k = 0; k <= 100; ++k)
    samples.push_back({k * 5000000LL, {0, 0, 2}, {1, 0, 0}});
  const auto d = TangentPreintegrate(samples, noise);
  const Vector3 v(std::sin(1.) / 2, (1 - std::cos(1.)) / 2, 0);
  const Vector3 p((1 - std::cos(1.)) / 4, (1 - std::sin(1.)) / 4, 0);
  Check((d.velocity - v).norm() < 3e-6 && (d.position - p).norm() < 3e-6,
        "Rotating force integration is phase shifted");
}

void EmptyDeadline() {
  VislamWindow window;
  window.frames.resize(2);
  window.frames[0].id = 0;
  window.frames[1].id = 1;
  for (auto& f : window.frames) f.visual.root.diagonal().setConstant(1e4);
  auto& latest = window.frames.back();
  latest.state.SetPose(Matrix3::Identity(), {.2, 0., 0.});
  for (int i = 0; i <= 10; ++i)
    latest.from_previous.push_back(
        {i * 5000000LL, Vector3::Zero(), -window.Gravity()});
  Check(
      !window.Solve(noise, PreintegrationMethod::kTangent, nullptr, 4, 1e-9) &&
          window.stats.timed_out && !window.prior && !window.stats.steps,
      "Deadline before the first update committed a prediction");
}

void CachedEdge() {
  std::vector<ImuSample> samples;
  for (int k = 0; k <= 10; ++k)
    samples.push_back({k * 5000000LL, {.4, .3, -.2}, {1., .1, -9.7}});
  for (auto method :
       {PreintegrationMethod::kTangent, PreintegrationMethod::kMidpoint}) {
    ImuEdgeCache cache;
    bool hit = true;
    Bias b = Bias::Zero();
    const auto first = cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Cold cache must integrate");
    const auto axes =
        Eigen::AngleAxisd(.005, Vector3::UnitX()).toRotationMatrix();
    const auto rotated = cache.Get(samples, noise, method, b, &hit, axes);
    const auto expected = PreintegrateWithGyroResponse(samples, noise, b, method, axes);
    Check(!hit && rotated.rotation.angularDistance(expected.rotation) < 1.e-12 &&
              rotated.rotation.angularDistance(first.rotation) > 1.e-6,
          "A gyro calibration change must invalidate a cached integration");
    cache.Get(samples, noise, method, b, &hit, axes);
    Check(hit, "A fixed gyro response must still allow edge reuse");
    cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Switching back to factory axes must invalidate the edge");
    b[0] = .0003;
    b[4] = .003;
    const auto delta = cache.Get(samples, noise, method, b, &hit);
    Check(hit && delta.bias == first.bias, "Lost edge linearization");
    auto integrate = method == PreintegrationMethod::kTangent
                         ? TangentPreintegrate
                         : Preintegrate;
    State from;
    from.BiasValues() = b;
    auto to =
        Propagate(from, integrate(samples, noise, b), VislamWindow::Gravity());
    to.BiasValues() = b;
    Eigen::Matrix<double, 15, 1> residual;
    NavigationResidual{{delta, noise, true}}(from.pose.data(), to.pose.data(),
                                             VislamWindow::Gravity().data(),
                                             residual.data());
    Check(residual.norm() < .001, "Wrong cached bias correction");
    b[4] += .04;
    Check(cache.Get(samples, noise, method, b, &hit).bias == b && !hit,
          "Large accelerometer bias change reused stale integration");
    b[0] += .01;
    cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Large gyro change reused stale integration");
    samples[4].gyro.y() += .01;
    cache.Get(samples, noise, method, b, &hit);
    Check(!hit, "Changed IMU sample reused stale integration");
    auto changed = noise;
    changed.acceleration *= 2;
    cache.Get(samples, changed, method, b, &hit);
    Check(!hit, "Changed IMU noise reused stale information");
    cache.Get(samples, changed,
              method == PreintegrationMethod::kTangent
                  ? PreintegrationMethod::kMidpoint
                  : PreintegrationMethod::kTangent,
              b, &hit);
    Check(!hit, "Different integrator reused an old delta");
  }
}
void TangentBiasAndFisher() {
  std::vector<ImuSample> samples;
  for (int k = 0; k <= 40; ++k)
    samples.push_back({k * 5000000, {.1 * k, 1., -.7}, {.4, .03 * k, -9.7}});
  const auto base = TangentPreintegrate(samples, noise);
  for (int j = 0; j < 6; ++j) {
    Bias db = Bias::Zero();
    db[j] = 1e-6;
    const auto shifted = TangentPreintegrate(samples, noise, db);
    Eigen::AngleAxisd da(base.rotation.conjugate() * shifted.rotation);
    Eigen::Matrix<double, 9, 1> change;
    change << da.axis() * da.angle(), shifted.velocity - base.velocity,
        shifted.position - base.position;
    Check((change - base.bias_jacobian * db).norm() < 1e-11,
          "Tangent bias transport");
  }
  State start;
  auto end = Propagate(start, base, VislamWindow::Gravity());
  const Matrix3 e =
      Eigen::AngleAxisd(1.4, Vector3(1, 2, 3).normalized()).toRotationMatrix();
  end.SetPose(end.Rotation() * e, end.Position());
  Eigen::Matrix<double, 15, 1> r;
  NavigationResidual{{base, noise, true}}(start.pose.data(), end.pose.data(),
                                          VislamWindow::Gravity().data(),
                                          r.data());
  const Matrix3 l = base.information.topLeftCorner<3, 3>();
  const Matrix3 a = l.transpose() * l;
  const Matrix3 s = .5 * a.trace() * Matrix3::Identity() - a;
  const double expected = (s * (Matrix3::Identity() - e)).trace();
  Check(std::abs(.5 * r.head<3>().squaredNorm() / expected - 1) < 1e-10,
        "Matrix Fisher rotation likelihood");
  samples[2].timestamp += 30000000;
  bool rejected = false;
  try {
    TangentPreintegrate(samples, noise);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Check(rejected, "Must reject large IMU gaps");
}
void LongRotationEdge() {
  std::vector<ImuSample> samples;
  const Bias bias = (Bias() << .01, .02, -.03, .1, -.1, .05).finished();
  for (int i = 0; i <= 240; ++i)
    samples.push_back({i * 5000000, {.6, 1., 5.6}, {.2, .3, -9.6}});
  const auto edge = TangentPreintegrate(samples, noise, bias);
  const auto expected = Preintegrate(samples, noise, bias);
  Check(edge.rotation.angularDistance(expected.rotation) < 1.e-8 &&
            (edge.velocity - expected.velocity).norm() < 1.e-8 &&
            (edge.position - expected.position).norm() < 1.e-8 &&
            edge.bias_jacobian.isApprox(expected.bias_jacobian, 1.e-5) &&
            edge.information.isApprox(expected.information, 1.e-5),
        "Long rotation lost covariance or bias transport");
  samples[225].timestamp += 25000000;
  bool rejected = false;
  try {
    TangentPreintegrate(samples, noise, bias);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Check(rejected, "A half turn must not hide a subsequent IMU gap");
}

void TiltObservability() {
  std::vector<State> states(41);
  Check(WeakTiltProjector(states).isApprox(Eigen::Matrix2d::Identity()),
        "Stationary tilt and accelerometer bias are ambiguous");
  const Vector3 axis = Vector3(1, 2, 0).normalized();
  const Matrix3 initial =
      Eigen::AngleAxisd(.8, Vector3::UnitY()).toRotationMatrix();
  for (int i = 0; i < 41; ++i)
    states[i].SetPose(Eigen::AngleAxisd(.02 * (i - 20), axis) * initial,
                      Vector3::Zero());
  // Perturbations normal to the horizontal rotation axis produce a
  // specific force parallel to that axis, constant in body coordinates.
  const auto weak = WeakTiltProjector(states);
  Check((weak * axis.head<2>()).norm() < 1e-10 &&
            std::abs(weak.trace() - 1.) < 1e-10,
        "A single horizontal axis leaves exactly one weak tilt mode");
  for (int i = 0; i < 41; ++i)
    states[i].SetPose(
        Eigen::AngleAxisd(.02 * (i - 20), Vector3::UnitZ()) * initial,
        Vector3::Zero());
  Check(WeakTiltProjector(states).isZero(1e-10),
        "Yaw excitation distinguishes both horizontal gravity components");
}
void SquareRootPrior() {
  Eigen::MatrixXd system = Eigen::MatrixXd::Random(38, 31);
  system.col(4) = system.col(3);
  const auto prior = Eliminate(system, 15);
  const Eigen::MatrixXd a = system.leftCols(15);
  const Eigen::MatrixXd b = system.rightCols(16);
  const Eigen::MatrixXd projected = b - a * a.colPivHouseholderQr().solve(b);
  const Eigen::MatrixXd error =
      prior.transpose() * prior - projected.transpose() * projected;
  Check(error.topRows(15).norm() < 1e-10,
        "Prior must preserve curvature and gradient");
}

void StationaryGravityWindow() {
  VislamWindow window;
  const Matrix3 r = Eigen::AngleAxisd(
                        .8, Vector3(1, 2, 3).normalized()).toRotationMatrix();
  const Vector3 gravity =
      Vector3(1.2, -2.1, -3.3).normalized() * 9.81;
  const Vector3 specific = -r.transpose() * gravity;
  for (int i = 0; i < 8; ++i) {
    auto& f = window.frames.emplace_back();
    f.state.SetPose(r, Vector3(.4, -.2, .1));
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e3);
    f.state.Velocity() = Vector3(.3, -.1, .2);
    if (i)
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {(10 * (i - 1) + j) * 5000000, Vector3::Zero(), specific});
  }
  const auto transform =
      window.AlignGravity(noise, PreintegrationMethod::kTangent, gravity);
  Check(transform && (transform->rotation * gravity - window.Gravity()).norm() < 1e-9,
        "Stationary gravity must align the measured specific force");
  const auto& start = window.frames.front().state;
  Check(start.Position().isZero() && start.Velocity().isZero() &&
            (start.Rotation() * specific + window.Gravity()).norm() < 1e-9,
        "Stationary alignment must zero velocity and preserve the anchor");
}

void GravityWindow(PreintegrationMethod method, size_t recent = 0) {
  VislamWindow window;
  window.keyframe_capacity = 8;
  window.recent_full_states = recent;
  const Matrix3 r = Eigen::AngleAxisd(.8, Vector3::UnitX()).toRotationMatrix();
  const Vector3 g(0., 9.81, 0.);
  const Vector3 specific = -r.transpose() * g;
  const Vector3 origin(3, 2, -1);
  const Vector3 velocity(.3, -.2, .5);
  for (int i = 0; i < 8; ++i) {
    auto& f = window.frames.emplace_back();
    f.state.SetPose(r, origin + velocity * (.05 * i));
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e3);
    if (i)
      for (int j = 0; j <= 10; ++j)
        f.from_previous.push_back(
            {(10 * (i - 1) + j) * 5000000, Vector3::Zero(), specific});
  }
  const auto transform = window.AlignGravity(noise, method);
  Check(transform && (transform->rotation * g - window.Gravity()).norm() < 1e-9,
        "Positive Z must point down");
  const auto& start = window.frames.front().state;
  Check(start.Position().norm() < 1e-9 &&
            (start.Velocity() - transform->rotation * velocity).norm() < 1e-9,
        "Navigation frame must rotate velocity and translate origin");
  Check((start.Rotation() * specific + window.Gravity()).norm() < 1e-9,
        "At rest specific force cancels gravity");
  for (int i = 8; i < 28; ++i) {
    WindowFrame f;
    for (int j = 0; j <= 10; ++j)
      f.from_previous.push_back(
          {(10 * (i - 1) + j) * 5000000, Vector3::Zero(), specific});
    f.state.SetPose(transform->rotation * r,
                    transform->rotation * velocity * (.05 * i));
    f.state.Velocity() = transform->rotation * velocity;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e3);
    f.state.pose[3] += .002;
    window.frames.push_back(f);
    Check(window.Solve(noise, method) && window.prior &&
              window.frames.size() == 8,
          "Repeated marginalization failed");
    Check(
        (window.frames.back().state.Position() - f.visual.reference.Position())
                .norm() < 1e-5,
        "Marginal prior changed constant-velocity solution");
  }
}
void PlaybackTest(const std::filesystem::path& dir) {
  ImuData imu(dir);
  constexpr int64_t start = 1000000000, tick = 5000000;
  {
    // Pacing before the metric anchor is based on camera time and must
    // never fabricate an IMU publication, even with lookahead enabled.
    ImuPlayback warm(imu, {}, {}, {}, ImuPlayback::ClockPolicy::kImageSynchronized);
    const auto first = std::chrono::steady_clock::now();
    warm.WaitForImage(start, start + 20 * tick, true);
    warm.WaitForImage(start + 6 * tick, start + 24 * tick, true);
    Check(std::chrono::steady_clock::now() - first >= std::chrono::milliseconds(29) &&
              !warm.HasReached(start) && !warm.Latest(),
          "Rate-limited VI replay ran ahead during startup");
    warm.Stop();
  }
  State state;
  const Matrix3 r = Eigen::AngleAxisd(.4, Vector3::UnitZ()).toRotationMatrix();
  state.SetPose(r, {1, 0, 0});
  state.Velocity() = r * Vector3::UnitX();
  state.BiasValues().head<3>() = Vector3(.01, -.02, .04);
  std::vector<ImuOdometrySample> out;
  std::promise<std::thread::id> eighth;
  ImuPlayback clock(imu, [&](const auto& s) {
    out.push_back(s);
    if (out.size() == 8) eighth.set_value(std::this_thread::get_id());
  });
  const ImuDisplayAnchor display{12, {r.transpose(), {0, .3, 0}}, 2};
  clock.Correct(start, state, 1, start + 40 * tick, {}, display);
  auto sent = eighth.get_future();
  Check(sent.wait_for(std::chrono::seconds(2)) == std::future_status::ready &&
            sent.get() != std::this_thread::get_id(),
        "No independent IMU publication while the camera is idle");
  state.SetPose(r, {2, 0, 0});
  clock.Correct(start + 4 * tick, state, 1, start + 40 * tick, {}, display);
  clock.WaitForImage(start + 40 * tick);
  clock.Stop();
  Check(out.size() == 40 && out.back().published_steady_ns -
            out.front().published_steady_ns >= 150000000,
        "IMU publication was batched or lost packets");
  for (size_t i = 0; i < out.size(); ++i) {
    const auto& s = out[i];
    Check(s.timestamp_ns == start + int64_t(i + 1) * tick &&
              (s.BodyVelocity() - Vector3::UnitX()).norm() < 1e-8 &&
              s.reference_frame == 12 &&
              (s.reference_from_body.rotation - Matrix3::Identity()).norm() < 1e-8 &&
              (s.reference_from_body.translation -
               display.camera_from_gravity.Transform(
                   s.GravityFromBody().translation) / 2).norm() < 1e-8,
          "Incorrect IMU time, body velocity or relative display frame");
  }
  Check((out.back().GravityFromBody().translation - state.Position() -
         .18 * state.Velocity()).norm() < 1e-8,
        "Delayed correction did not replay packets");
  out.clear();
  ImuPlayback paused(imu, [&](const auto& s) { out.push_back(s); },
                     [] { return -1.; });
  paused.Correct(start, state, 1, start + 40 * tick);
  paused.WaitForImage(start + 3 * tick);
  paused.Stop();
  Check(out.size() == 3, "Paused IMU step crossed the requested boundary");

  // A positive playback multiplier must not turn a stalled image solver
  // into arbitrarily long open-loop prediction.
  out.clear();
  ImuPlayback synchronized(imu, [&](const auto& s) { out.push_back(s); },
                           [] { return 10.; }, {},
                           ImuPlayback::ClockPolicy::kImageSynchronized);
  synchronized.Correct(start, state, 1, start + 30 * tick);
  synchronized.WaitForImage(start + 10 * tick);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  Check(synchronized.PredictionAgeNs() == 10 * tick,
        "IMU ran past an uncommitted image");
  auto corrected = state;
  corrected.SetPose(r, {3, 0, 0});
  synchronized.Correct(start + 10 * tick, corrected, 1, start + 30 * tick);
  synchronized.WaitForImage(start + 20 * tick);
  synchronized.Stop();
  Check(out.size() == 20 && out[9].last_update_ns == start &&
            out[10].last_update_ns == start + 10 * tick &&
            (out[10].odom_from_body.translation - corrected.Position() -
             .005 * corrected.Velocity()).norm() < 1e-8,
        "Image barrier lost packets or missed the visual correction");

  out.clear();
  // With bounded look-ahead, visual processing overlaps the physical packet
  // clock. A delayed image cannot release arbitrary future IMU packets.
  ImuPlayback overlapping(imu, [&](const auto& s) { out.push_back(s); },
                          [] { return 10.; }, {},
                          ImuPlayback::ClockPolicy::kImageSynchronized);
  overlapping.Correct(start, state, 1, start + 40 * tick);
  overlapping.WaitForImage(start + 10 * tick, start + 20 * tick);
  for (int i = 0; i < 100 && !overlapping.HasReached(start + 20 * tick); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  Check(overlapping.PredictionAgeNs() == 20 * tick,
        "bounded image processing did not overlap IMU replay");
  overlapping.Correct(start + 10 * tick, corrected, 1, start + 40 * tick);
  overlapping.WaitForImage(start + 30 * tick);
  overlapping.Stop();
  Check(out.size() == 30 && out[19].last_update_ns == start &&
            out[20].last_update_ns == start + 10 * tick &&
            (out[20].odom_from_body.translation - corrected.Position() -
             .055 * corrected.Velocity()).norm() < 1e-8,
        "bounded replay skipped, duplicated or rewrote a packet");
  out.clear();
  ImuPlayback rebuilt(imu, [&](const auto& s) { out.push_back(s); },
                      [] { return -1.; });
  rebuilt.Correct(start, state, 1, start + 20 * tick);
  rebuilt.WaitForImage(start + 10 * tick);
  // The camera solution arrives behind the packet clock after a visual reset.
  State shifted_state = state;
  const Matrix3 turn = Eigen::AngleAxisd(-.3, Vector3::UnitZ()).toRotationMatrix();
  shifted_state.SetPose(turn * r, {1.15, -.03, .02});
  shifted_state.Velocity() = turn * state.Velocity();
  rebuilt.Correct(start + 7 * tick, shifted_state, 2, start + 20 * tick);
  Check(rebuilt.PredictionAgeNs() == 3 * tick, "Rebuild rewound the IMU clock");
  rebuilt.WaitForImage(start + 15 * tick);
  rebuilt.Stop();
  Check(out.size() == 15 && out[9].segment == 1 && out[10].segment == 2 &&
            out[10].last_update_ns == start + 7 * tick,
        "Window rebuild lost packets or reused the previous anchor");
  const auto& next = out[10];
  Check((next.odom_from_body.translation - out[9].odom_from_body.translation -
         .005 * state.Velocity()).norm() < 1e-8 &&
            next.odom_from_body.rotation.isApprox(r, 1e-8) &&
            next.velocity.isApprox(state.Velocity(), 1e-8) &&
            next.GravityFromBody().rotation.isApprox(turn * r, 1e-8) &&
            (next.GravityFromBody().translation - shifted_state.Position() -
             .020 * shifted_state.Velocity()).norm() < 1e-8,
        "Rebuild must preserve motion in odometry and the new gravity pose");
  for (size_t i = 0; i < out.size(); ++i)
    Check(out[i].timestamp_ns == start + int64_t(i + 1) * tick,
          "Non-contiguous packet stream across a visual rebuild");

  out.clear();
  ImuPlayback shifted(imu, [&](const auto& s) { out.push_back(s); },
                      [] { return -1.; });
  shifted.Correct(start, state, 1, start + 3 * tick - 1);
  shifted.WaitForImage(start + 3 * tick - 1);
  shifted.Correct(start + 3 * tick + 1, state, 1, start + 3 * tick + 1);
  shifted.Stop();
  Check(out.size() == 3 && out.back().timestamp_ns == start + 3 * tick &&
            out.back().last_update_ns == start,
        "Clock adjustment at the last image skipped a physical IMU packet");
}
void IndependentClock(const std::filesystem::path& dir) {
  ImuData imu(dir);
  constexpr int64_t start = 1000000000, tick = 5000000;
  State state;
  state.BiasValues().head<3>() = Vector3(.01, -.02, .04);
  // Hold the first callback for more than 500 ms of sensor time. The other
  // sink and the clock must make progress without any image request.
  for (bool slow_log : {false, true}) {
    std::promise<void> release, ready;
    auto gate = release.get_future();
    auto progress = ready.get_future();
    std::vector<ImuOdometrySample> slow, fast;
    ImuOdometryCallback blocked = [&](const auto& s) {
      if (slow.empty()) gate.wait_for(std::chrono::seconds(3));
      slow.push_back(s);
    };
    ImuOdometryCallback independent = [&](const auto& s) {
      fast.push_back(s);
      if (fast.size() == 120) ready.set_value();
    };
    ImuPlayback clock(imu, slow_log ? independent : blocked, {},
                      slow_log ? blocked : independent);
    clock.Correct(start, state, 1, start + 120 * tick);
    const auto result = progress.wait_for(std::chrono::seconds(2));
    const auto head = clock.Latest();
    release.set_value();
    clock.Stop();
    Check(result == std::future_status::ready && head && head->InertialOnly() &&
              head->timestamp_ns == start + 120 * tick && slow.size() == 120 &&
              fast.size() == 120 && !fast[99].InertialOnly() &&
              fast[100].InertialOnly(),
          "Slow sink, stale anchor or 400 ms barrier blocked propagation");
    for (size_t i = 0; i < fast.size(); ++i) {
      const auto& s = fast[i];
      Check(s.timestamp_ns == start + int64_t(i + 1) * tick &&
                s.timestamp_ns == slow[i].timestamp_ns &&
                s.published_steady_ns == slow[i].published_steady_ns &&
                s.scheduled_steady_ns <= s.received_steady_ns &&
                s.received_steady_ns <= s.published_steady_ns &&
                s.published_steady_ns <= s.dispatched_steady_ns,
            "Sink lost or reordered a packet or its timestamp");
    }
  }

  // Replay past the live history capacity using the original file. A
  // delayed correction must catch up without republishing the past.
  std::vector<ImuOdometrySample> received;
  ImuPlayback stepped(imu, [&](const auto& s) { received.push_back(s); },
                      [] { return -1.; });
  const auto end = start + 1300 * tick;
  stepped.Correct(start, state, 1, end);
  stepped.WaitForImage(start + 1200 * tick);
  state.Velocity().x() = 1.;
  stepped.Correct(start + 10 * tick, state, 1, end);
  stepped.WaitForImage(start + 1201 * tick);
  const auto delayed = stepped.Latest();
  state.Velocity().setZero();
  stepped.Correct(start + 1200 * tick, state, 1, end);
  stepped.WaitForImage(start + 1202 * tick);
  stepped.Stop();
  Check(delayed && delayed->InertialOnly() &&
            std::abs(delayed->odom_from_body.translation.x() - 5.955) < 1e-8 &&
            received.size() == 1202 && !received.back().InertialOnly() &&
            received.back().odom_from_body.translation.norm() < 1e-8,
        "Long delay lost history, duplicated publication or failed to recover");
}

void ShortVerticalBias(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir / "imu0");
  std::ofstream(dir / "imu0/sensor.yaml")
      << "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
      << "gyroscope_noise_density: .005\naccelerometer_noise_density: .01\n"
      << "gyroscope_random_walk: .000004\naccelerometer_random_walk: .0002\n";
  // One horizontal acceleration cycle with no body rotation. The fixed
  // gravity magnitude constrains only vertical accelerometer bias.
  Bias bias = Bias::Zero();
  bias[5] = .09;
  constexpr double scale = .08;
  std::ofstream csv(dir / "imu0/data.csv");
  csv << std::setprecision(16);
  for (int k = 0; k <= 180; ++k)
    csv << 1000000000LL + k * 5000000LL << ",0,0,0,"
        << .7 * std::sin(2 * CV_PI * k / 180.) << ",0," << -9.81 + bias[5] << '\n';
  csv.close();
  const ImuData imu(dir);
  std::vector<StereoFrame> poses(19);
  State state;
  for (size_t i = 0; i < poses.size(); ++i) {
    const int64_t stamp = 1000000000LL + i * 50000000LL;
    poses[i].timestamp = stamp;
    if (i)
      state = Propagate(state, TangentPreintegrate(
          imu.Between(stamp - 50000000, stamp), imu.noise(), bias),
          VislamWindow::Gravity());
    poses[i].pose.translation = -state.Position() / scale;
  }
  StereoConfig config;
  config.monocular = true;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.estimate_imu_extrinsics = false;
  config.estimate_time_offset = false;
  config.mono_scale_excitation_floor = .01;
  config.mono_scale_residual_factor = 2.;
  ScaleDiagnostics fit;
  const auto solution = Calibrate(poses, imu, config, CameraPose{},
                                  CalibrationMode::kMonocularShort, &fit);
  Check(solution && solution->scale_observable && fit.accel_rank == 1 &&
            std::abs(solution->scale / scale - 1) < .02 &&
            (solution->bias - bias).norm() < .01 && fit.residual_m < .001,
        "Short fit must separate vertical bias from horizontal motion");
  for (auto& pose : poses) pose.pose.translation.setZero();
  const auto degenerate = Calibrate(poses, imu, config, CameraPose{},
                                    CalibrationMode::kMonocularShort);
  Check(degenerate && !degenerate->scale_observable,
        "Vertical bias alone must not make scale observable");
}

void CalibrationTest(const std::filesystem::path& dir, bool dynamic) {
  std::filesystem::create_directories(dir / "imu0");
  std::ofstream(dir / "imu0/sensor.yaml")
      << "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
      << "gyroscope_noise_density: .002\naccelerometer_noise_density: .03\n"
      << "gyroscope_random_walk: .00002\naccelerometer_random_walk: .003\n";
  std::ofstream csv(dir / "imu0/data.csv");
  csv << std::setprecision(16);
  const Vector3 bg(.01, -.02, .04);
  const auto omega = [&](double t) -> Vector3 {
    if (!dynamic) return Vector3::Zero();
    return {2 * std::sin(t * 7), 1.7 * std::cos(t * 9), 2.3 * std::sin(t * 5)};
  };
  for (int k = -10; k <= 1610; ++k) {
    const auto w = (omega(.005 * k) + bg).eval();
    const double ax = dynamic ? 4 * std::cos(.031 * k) : 0.;
    csv << 1000000000LL + k * 5000000LL << ',' << w.x() << ',' << w.y() << ','
        << w.z() << "," << ax << ",0,-9.81\n";
  }
  csv.close();
  ImuData imu(dir);
  const CameraPose bc{
      Eigen::AngleAxisd(.56, Vector3::UnitY()).toRotationMatrix(),
      {.1, .05, .01}};
  Bias bias = Bias::Zero();
  bias.head<3>() = bg;
  if (dynamic) bias.tail<3>() = Vector3(.1, -.06, .08);
  std::vector<StereoFrame> poses(41);
  State state;
  for (int i = 0; i <= 40; ++i) {
    const auto stamp = 1000000000LL + i * 50000000LL;
    poses[i].timestamp = stamp - 4000000;
    if (i)
      state = Propagate(state,
                        TangentPreintegrate(
                            imu.Between(stamp - 50000000, stamp), noise, bias),
                        VislamWindow::Gravity());
    poses[i].pose = Inverse(Compose({state.Rotation(), state.Position()}, bc));
  }
  StereoConfig config;
  config.online_vislam = PreintegrationMethod::kTangent;
  config.estimate_imu_extrinsics = true;
  // Exercise the later tilt refinement separately from startup calibration.
  auto extended = poses;
  for (int i = 41; i <= 160; ++i) {
    const auto stamp = 1000000000LL + i * 50000000LL;
    state = Propagate(
        state,
        TangentPreintegrate(imu.Between(stamp - 50000000, stamp), noise, bias),
        VislamWindow::Gravity());
    auto& f = extended.emplace_back();
    f.timestamp = stamp - 4000000;
    f.pose = Inverse(Compose({state.Rotation(), state.Position()}, bc));
  }
  Calibration initial;
  initial.body_from_camera = bc;
  initial.offset_ns = 4000000;
  initial.bias.head<3>() = bg;
  if (dynamic) initial.bias.tail<3>() = Vector3(.03, .02, -.01);
  initial.scale = 1.004;
  const Matrix3 tilt =
      Eigen::AngleAxisd(.02, Vector3::UnitX()).toRotationMatrix();
  for (auto& f : extended) f.pose.rotation *= tilt.transpose();
  if (dynamic) {
    // The same motion encoded on a different gyro triad. Leave the bias
    // in instrument coordinates and the accelerometer readings unchanged.
    const Matrix3 rotation = Eigen::AngleAxisd(
        .012, Vector3(1., -2., .5).normalized()).toRotationMatrix();
    const auto tilted = dir / "rotated";
    std::filesystem::create_directories(tilted / "imu0");
    std::filesystem::copy_file(
        dir / "imu0/sensor.yaml", tilted / "imu0/sensor.yaml",
        std::filesystem::copy_options::overwrite_existing);
    std::ofstream raw(tilted / "imu0/data.csv");
    raw << std::setprecision(17);
    for (const auto& p : imu.packets()) {
      const Vector3 w = rotation.transpose() * (p.gyro - bg) + bg;
      raw << p.timestamp << ',' << w.x() << ',' << w.y() << ',' << w.z()
          << ',' << p.acceleration.x() << ',' << p.acceleration.y() << ','
          << p.acceleration.z() << '\n';
    }
    raw.close();
    const ImuData rotated(tilted);
    for (auto method : {PreintegrationMethod::kTangent,
                        PreintegrationMethod::kMidpoint}) {
      auto settings = config;
      settings.online_vislam = method;
      auto nominal = initial;
      auto corrected = initial;
      const auto g0 = RefineGravity(extended, imu, settings, nominal);
      const auto g1 = RefineGravity(extended, rotated, settings, corrected,
                                    rotation);
      Check(g0 && g1 && (*g0 - *g1).norm() < 1.e-9 &&
                (nominal.bias - corrected.bias).norm() < 1.e-9,
            "Refined tilt and accelerometer bias must use the locked gyro axes");
    }
  }
  const auto gravity = RefineGravity(extended, imu, config, initial);
  if (dynamic) {
    Check(gravity &&
              (*gravity - tilt * VislamWindow::Gravity()).norm() < .005 &&
              (initial.bias - bias).norm() < .005 && initial.scale == 1.004 &&
              initial.offset_ns == 4000000 &&
              initial.body_from_camera.rotation == bc.rotation,
          "Refinement failed to recover tilt and bias with a frozen rig");
    auto monocular_config = config;
    monocular_config.monocular = true;
    for (double ratio : {.92, 1., 1.08}) {
      auto drift = extended;
      for (auto& f : drift) f.pose.translation /= ratio;
      auto corrected = initial;
      corrected.bias.tail<3>() += Vector3(.10, -.07, .05);
      const auto corrected_g =
          RefineGravity(drift, imu, monocular_config, corrected);
      Check(corrected_g && std::abs(corrected.scale / initial.scale - ratio) < .01 &&
                (corrected.bias - bias).norm() < .01 &&
                corrected.body_from_camera.translation == bc.translation &&
                (*corrected_g - tilt * VislamWindow::Gravity()).norm() < .01,
            "Separate scale and bias corrections must preserve the lever arm");
      // A constant initial velocity changes the displacements, but adds
      // no metric excitation. All three fits must project it out.
      auto shifted = drift;
      for (auto& f : shifted) {
        const double t = (f.timestamp - shifted.front().timestamp) * 1e-9;
        f.pose.translation -= f.pose.rotation * (t * Vector3(.7, -.4, .2));
      }
      auto moving = initial;
      moving.bias.tail<3>() += Vector3(.10, -.07, .05);
      const auto moving_g = RefineGravity(shifted, imu, monocular_config, moving);
      Check(moving_g && std::abs(moving.scale - corrected.scale) < 1e-8 &&
                (moving.bias - corrected.bias).norm() < 1e-8 &&
                (*moving_g - *corrected_g).norm() < 1e-8,
            "Constant initial velocity contaminated the scale correction");
      drift.back().pose.translation.x() += .18;
      auto rejected = initial;
      Check(!RefineGravity(drift, imu, monocular_config, rejected) &&
                rejected.bias == initial.bias && rejected.scale == initial.scale,
            "Failed validation must leave both scale and bias unchanged");
    }
    auto occasional = extended;
    for (int i : {48, 71, 93, 114})
      occasional[i].pose.translation.x() += .07;
    auto robust = initial;
    robust.bias.tail<3>() = Vector3(.03, .02, -.01);
    auto robust_g = RefineGravity(occasional, imu, config, robust);
    Check(robust_g && (robust.bias - bias).norm() < .005 &&
              (*robust_g - tilt * VislamWindow::Gravity()).norm() < .005,
          "Sparse visual defects biased the gravity fit");
    // A transient map deformation must not be explained by a new tilt.
    auto tail = extended;
    tail.back().pose.translation.x() += .18;
    auto checked = initial;
    Check(!RefineGravity(tail, imu, config, checked) && checked.bias == initial.bias,
          "A held-out 18 cm endpoint innovation was diluted by the fit history");
    auto corrupt = extended;
    corrupt[84].pose.translation.x() += .5;
    const auto accepted = initial.bias;
    Check(!RefineGravity(corrupt, imu, config, initial) &&
              initial.bias == accepted,
          "Inconsistent visual history replaced the trusted gravity fit");
  } else {
    Check(!gravity && initial.bias == bias,
          "Unexcited refit changed calibration");
  }
  const auto fit = Calibrate(poses, imu, config, bc);
  Check(fit && (fit->bias.head<3>() - bg).norm() < .001, "Gyro bias recovery");
  Check(
      fit->offset_observable == dynamic && fit->rotation_observable == dynamic,
      "Calibration observability");
  const auto stereo =
      Calibrate(poses, imu, config, bc, CalibrationMode::kStereo);
  Check(stereo && (stereo->bias.head<3>() - bg).norm() < .001 &&
            stereo->scale == 1. && !stereo->scale_observable &&
            stereo->stationary == !dynamic,
        "Stereo calibration must keep the calibrated baseline scale");
  if (!dynamic)
    Check((stereo->gravity_local - VislamWindow::Gravity()).norm() < 1e-9 &&
              stereo->bias.tail<3>().isZero(),
          "Stationary startup must use the mean specific force for gravity");
  const std::vector<StereoFrame> shortPoses(
      poses.begin(), poses.begin() + kStereoStartupFrames);
  const auto shortStereo =
      Calibrate(shortPoses, imu, config, bc, CalibrationMode::kStereo);
  Check(shortStereo && (shortStereo->bias.head<3>() - bg).norm() < .001 &&
            shortStereo->scale == 1.,
        "Short stereo startup failed to initialize IMU");
  if (dynamic)
    Check(std::abs(fit->offset_ns - 4000000) < 200000, "Offset sign and units");
  else
    Check(!fit->translation_observable && !fit->acceleration_observable &&
              fit->offset_ns == 0,
          "Static calibration must freeze ambiguous parameters");
  config.estimate_imu_extrinsics = false;
  config.estimate_time_offset = false;
  config.camera_imu_offset_s = .004;
  const auto fixed = Calibrate(poses, imu, config, bc);
  Check(fixed && fixed->offset_ns == 4000000 &&
            fixed->body_from_camera.rotation == bc.rotation &&
            fixed->body_from_camera.translation == bc.translation,
        "Fixed calibration changed");
  auto monocular = config;
  monocular.monocular = true;
  for (double scale : {.24, 3.7}) {
    auto visual = poses;
    for (auto& f : visual) f.pose.translation /= scale;
    ScaleDiagnostics fit;
    const auto aligned = Calibrate(visual, imu, monocular, bc,
                                   CalibrationMode::kMonocular, &fit);
    Check(fit.required_m >= .04 && fit.residual_m >= 0. &&
              (fit.excitation_m > fit.required_m) == dynamic &&
              (!dynamic || (aligned && fit.candidate == aligned->scale)),
          "Scale excitation diagnostics disagree with the fitted motion");
    Check(aligned && aligned->scale_observable == dynamic,
          "Monocular VI must wait for scale excitation");
    auto moving = monocular;
    moving.mono_scale_window_s = 6.;
    ScaleDiagnostics long_fit;
    const auto moving_result = Calibrate(visual, imu, moving, bc,
                                         CalibrationMode::kMonocular, &long_fit);
    Check(moving_result && long_fit.required_m >= .12 &&
              (dynamic || !moving_result->scale_observable),
          "Moving-start calibration needs a minimum independent displacement");
    auto short_config = monocular;
    short_config.mono_scale_excitation_floor = .01;
    short_config.mono_scale_residual_factor = 2.;
    std::vector<StereoFrame> short_span(visual.begin(), visual.begin() + 19);
    const auto short_fit = Calibrate(short_span, imu, short_config, bc,
                                     CalibrationMode::kMonocularShort, &fit);
    Check(short_fit && short_fit->scale_observable == dynamic &&
              short_fit->offset_ns == 4000000 &&
              short_fit->body_from_camera.rotation == bc.rotation &&
              short_fit->body_from_camera.translation == bc.translation,
          "Short alignment must keep the supplied clock and rig and reject rest");
    if (dynamic)
      Check(std::abs(short_fit->scale / scale - 1.) < .06 &&
                std::abs(short_fit->gravity_local.norm() - 9.81) < .01,
            "Incorrect short-window metric scale or gravity");
    if (dynamic) {
      Check(std::abs(aligned->scale / scale - 1.) < .03 &&
                (aligned->gravity_local - VislamWindow::Gravity()).norm() < .1 &&
                (aligned->bias.head<3>() - bg).norm() < .001 &&
                aligned->body_from_camera.translation == bc.translation,
            "Metric recovery must preserve the IMU lever arm");
    } else {
      for (size_t i = 0; i < visual.size(); ++i)
        visual[i].pose.translation.x() += .02 * i;
      const auto uniform = Calibrate(visual, imu, monocular, bc,
                                     CalibrationMode::kMonocular, &fit);
      Check(fit.excitation_m < fit.required_m,
            "Constant velocity was counted as independent displacement");
      Check(uniform && !uniform->scale_observable,
            "Constant velocity cannot identify monocular scale");
      visual.resize(19);
      const auto short_uniform = Calibrate(visual, imu, short_config, bc,
                                            CalibrationMode::kMonocularShort, &fit);
      Check(short_uniform && !short_uniform->scale_observable,
            "A short constant-velocity interval cannot identify scale");
    }
  }
  if (dynamic) {
    Check(fixed->acceleration_observable &&
              (fixed->bias.tail<3>() - bias.tail<3>()).norm() < .05,
          "Acceleration bias with multi-axis excitation");
    auto scaled = poses;
    for (auto& pose : scaled) pose.pose.translation /= 1.01;
    const auto metric = Calibrate(scaled, imu, config, bc);
    Check(metric && metric->scale_observable && metric->scale > fixed->scale,
          "Visual-inertial scale correction has wrong sign");
    const auto stereoMetric = Calibrate(
        scaled, imu, config, bc, CalibrationMode::kStereo);
    Check(stereoMetric && stereoMetric->scale == 1. &&
              !stereoMetric->scale_observable,
          "Stereo calibration must not fit scale");
    config.estimate_imu_extrinsics = true;
    auto wrong = bc;
    wrong.translation.x() += .01;
    wrong.rotation = Eigen::AngleAxisd(.01, Vector3::UnitX()) * bc.rotation;
    const auto extrinsic = Calibrate(poses, imu, config, wrong);
    Check(
        extrinsic && extrinsic->rotation_observable &&
            extrinsic->translation_observable &&
            (extrinsic->body_from_camera.rotation - bc.rotation).norm() <
                (wrong.rotation - bc.rotation).norm() &&
            (extrinsic->body_from_camera.translation - bc.translation).norm() <
                .01,
        "Extrinsic calibration must improve an excited rig");
  }
}
void OdometryRebase() {
  OdometryFrame frame;
  const Vector3 pivot(4, -2, 1);
  const Vector3 v(1, .3, -.2);
  const Matrix3 r = Eigen::AngleAxisd(.02, Vector3::UnitY()).toRotationMatrix();
  const CameraPose correction{r, pivot - r * pivot};
  const CameraPose start{
      Eigen::AngleAxisd(.4, Vector3::UnitZ()).toRotationMatrix(), pivot};
  ImuOdometrySample raw{1000000000, start, v, 990000000, 1};
  const auto before = frame.Project(raw);
  frame.Rebase(correction, raw.timestamp_ns);
  raw.odom_from_body = Compose(correction, start);
  raw.velocity = r * v;
  const auto after = frame.Project(raw);
  Check(
      after.odom_from_body.rotation.isApprox(before.odom_from_body.rotation) &&
          after.odom_from_body.translation.isApprox(pivot) &&
          after.velocity.isApprox(v),
      "Gravity refit jumped in odometry");
  // A real angular increment on the next packet must not be low-pass filtered.
  raw.timestamp_ns += 5000000;
  const Matrix3 turn =
      Eigen::AngleAxisd(.01, Vector3::UnitX()).toRotationMatrix();
  raw.odom_from_body.rotation *= turn;
  raw.odom_from_body.translation += .005 * raw.velocity;
  const auto next = frame.Project(raw);
  const auto recovered = Compose(next.gravity_from_odom, next.odom_from_body);
  Check(
      (next.odom_from_body.rotation - start.rotation * turn).norm() < .0001 &&
          (next.odom_from_body.translation - pivot - .005 * v).norm() < 3e-7 &&
          recovered.rotation.isApprox(raw.odom_from_body.rotation) &&
          recovered.translation.isApprox(raw.odom_from_body.translation) &&
          (next.gravity_from_odom.rotation * next.velocity)
              .isApprox(raw.velocity),
      "Output frame distorted motion or lost the exact gravity transform");
  const Matrix3 r2 =
      Eigen::AngleAxisd(-.015, Vector3::UnitX()).toRotationMatrix();
  const CameraPose change{r2, pivot - r2 * pivot};
  frame.Rebase(change, raw.timestamp_ns);
  raw.odom_from_body = Compose(change, raw.odom_from_body);
  raw.velocity = (r2 * raw.velocity).eval();
  const auto again = frame.Project(raw);
  Check(again.odom_from_body.rotation.isApprox(next.odom_from_body.rotation) &&
            again.odom_from_body.translation.isApprox(
                next.odom_from_body.translation) &&
            again.velocity.isApprox(next.velocity),
        "Successive refits failed to compose");
  raw.velocity.setZero();
  raw.timestamp_ns += 60000000000LL;
  const auto settled = frame.Project(raw);
  Check(settled.gravity_from_odom.rotation.isApprox(
            again.gravity_from_odom.rotation) &&
            settled.odom_from_body.translation.isApprox(
                again.odom_from_body.translation),
        "Gravity refit changed the odometry axes while stationary");
  // An origin correction must never be mistaken for physical motion.
  OdometryFrame recovery;
  const CameraPose shift{Matrix3::Identity(), Vector3(.1, 0, 0)};
  recovery.Rebase(shift, 0);
  ImuOdometrySample test{0, shift, Vector3::Zero(), 0, 1};
  const auto stopped = recovery.Project(test);
  test.timestamp_ns = 1000000000;
  Check(recovery.Project(test).odom_from_body.translation.isApprox(
            stopped.odom_from_body.translation),
        "Rebase introduced motion at rest");
  test.velocity = Vector3::UnitX();
  test.timestamp_ns += 5000000;
  test.odom_from_body.translation.x() += .005;
  const auto moving = recovery.Project(test);
  Check(std::abs(moving.odom_from_body.translation.x() - .005) < 1e-10 &&
            (moving.gravity_from_odom.Transform(
                 moving.odom_from_body.translation) -
             test.odom_from_body.translation)
                    .norm() < 1e-10,
        "Rebase changed physical travel or lost its inverse");
}
void DelayedCorrection() {
  ImuOdometry odom;
  State state;
  const auto packet = [](int k) {
    return ImuSample{k * 5000000LL, Vector3::Zero(), -VislamWindow::Gravity()};
  };
  {
    ImuOdometry offline;
    OdometryFrame output;
    State before;
    before.Velocity().x() = 1;
    Check(offline.Correct(packet(0), before, 1) && offline.Push(packet(1)),
          "Offline rebuild setup");
    auto boundary = packet(1);
    boundary.timestamp += 2500000;
    boundary.interpolated = true;
    State after = before;
    after.SetPose(Matrix3::Identity(), {.21, 0, 0});
    Check(offline.Correct(boundary, after, 2, &output),
          "Rebuild at interpolated camera time");
    const auto raw = offline.Push(packet(2));
    Check(raw && std::abs(output.Project(*raw).odom_from_body.translation.x() -
                          .01) < 1e-10 &&
              std::abs(raw->odom_from_body.translation.x() - .2125) < 1e-10,
          "Offline rebase lost sub-packet motion or the corrected gravity pose");
  }
  {
    // Updating the gyro axes after three packets must replay pending raw
    // measurements, subtracting the bias in its original frame exactly once.
    const Matrix3 axes =
        Eigen::AngleAxisd(.007, Vector3::UnitZ()).toRotationMatrix();
    const Vector3 rate(1., -.45, .35);
    State nav;
    nav.BiasValues().head<3>() = Vector3(.04, -.06, .03);
    auto turning = [&](int i) {
      auto p = packet(i);
      p.gyro = rate + nav.BiasValues().head<3>();
      return p;
    };
    ImuOdometry online;
    Check(online.Correct(turning(0), nav, 1), "Rotation replay setup");
    for (int i = 1; i <= 3; ++i)
      Check(bool(online.Push(turning(i))), "Lost packet before gyro update");
    Check(online.Correct(turning(1), nav, 1, nullptr, axes),
          "Rejected calibrated replay");
    const auto out = online.Push(turning(4));
    const Matrix3 expected =
        Eigen::AngleAxisd(.015 * rate.norm(), axes * rate.normalized()).toRotationMatrix();
    Check(out && (out->odom_from_body.rotation - expected).norm() < 1.e-10,
          "A delayed anchor used stale gyro axes or rotated the bias twice");
  }
  Check(odom.Correct(packet(0), state, 1), "Initial odometry anchor");
  for (int k = 1; k <= 10; ++k)
    Check(bool(odom.Push(packet(k))), "Each sensor packet should publish once");
  state.Velocity().x() = 1;
  Check(odom.Correct(packet(6), state, 1) && !odom.Push(packet(10)),
        "Replay must not duplicate odometry");
  auto result = odom.Push(packet(11));
  Check(
      result && std::abs(result->odom_from_body.translation.x() - .025) < 1e-10,
      "Delayed correction must replay subsequent samples");
  Check(!odom.Push(packet(18)) && !odom.Push(packet(19)),
        "Block propagation across gaps");
  Check(!odom.Correct(packet(9), state, 1) &&
            !odom.Correct(packet(11), state, 2) &&
            odom.Correct(packet(19), state, 2) && odom.Push(packet(20)),
        "Late correction must not reopen the interval before a gap");
  Check(!odom.Correct(packet(21), state, 1) &&
            !odom.Correct(packet(19), state, 3),
        "Reject retired segments and overlapping restarts");
  for (int k = 21; k <= 1300; ++k)
    Check(bool(odom.Push(packet(k))), "Stale update or history eviction stopped IMU");
  Check(!odom.Correct(packet(30), state, 2) && odom.Push(packet(1301)) &&
            odom.Correct(packet(1299), state, 2),
        "Evicted correction corrupted live propagation");
  const auto fresh = odom.Push(packet(1302));
  Check(fresh && !fresh->InertialOnly() &&
            std::abs(fresh->odom_from_body.translation.x() - .015) < 1e-10,
        "Recent anchor did not recover from inertial-only mode");
  auto bad = packet(1303);
  bad.gyro[0] = std::numeric_limits<double>::quiet_NaN();
  Check(!odom.Push(bad) && !odom.Push(packet(1304)),
        "Nonfinite measurement did not invalidate propagation");
}
void ContinuousAccelBias(size_t recent = 0) {
  VislamWindow window;
  window.keyframe_capacity = 4;
  window.recent_full_states = recent;
  const ImuNoise sensor{.0002, .002, .00002, .01};
  const Vector3 gyro(.01, -.02, .04);
  window.bias_center.head<3>() = gyro;
  double early = 0;
  for (int i = 0; i <= 50; ++i) {
    auto& f = window.frames.emplace_back();
    f.id = i;
    f.stationary = true;
    f.state.BiasValues() =
        i ? window.frames[window.frames.size() - 2].state.BiasValues().eval()
          : window.bias_center;
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(1e5);
    if (!i) continue;
    for (int k = 0; k <= 10; ++k) {
      int tick = 10 * (i - 1) + k;
      const double bz = .06 + .0001 * tick;
      f.from_previous.push_back({tick * 5000000LL, gyro, {0, 0, -9.81 + bz}});
    }
    Check(window.Solve(sensor, PreintegrationMethod::kTangent),
          "Continuous accel bias solve failed");
    if (i == 10) early = window.frames.back().state.BiasValues()[5];
  }
  const auto latest = window.frames.back().state.BiasValues();
  Check(window.prior && std::abs(early - .07) < .01 &&
            latest[5] > early + .025 && std::abs(latest[5] - .11) < .01 &&
            (latest.head<3>() - gyro).norm() < 1e-5,
        "Accel bias stopped following drift after marginalization");
}
void ZeroVelocityTest() {
  VislamWindow w;
  for (int i = 0; i < 6; ++i) {
    auto& f = w.frames.emplace_back();
    f.state.SetPose(Matrix3::Identity(), {.002 * i, 0, 0});
    f.visual.reference = f.state;
    f.visual.root.diagonal().setConstant(50);
    if (i)
      for (int k = 0; k <= 10; ++k)
        f.from_previous.push_back(
            {(10 * i + k) * 5000000, Vector3::Zero(), -w.Gravity()});
  }
  auto constrained = w;
  for (auto& f : constrained.frames) f.stationary = true;
  Check(w.Solve(noise, PreintegrationMethod::kTangent) &&
            constrained.Solve(noise, PreintegrationMethod::kTangent) &&
            w.frames.back().state.Velocity().norm() > .03 &&
            constrained.frames.back().state.Velocity().norm() < .002,
        "ZUPT must suppress apparent drift only on stationary frames");
}
}  // namespace
void TestVislamWindow();
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "Expected test directory");
    StereoPitchTest();
    RevisitTest();
    RecentProjectionTest();
    ShortVerticalBias(std::filesystem::path(argv[1]) / "short_bias");
    CalibrationTest(argv[1], false);
    PlaybackTest(argv[1]);
    IndependentClock(argv[1]);
    CalibrationTest(argv[1], true);
    TestVislamWindow();
    ContinuousAccelBias();
    ContinuousAccelBias(2);
    ZeroVelocityTest();
    OdometryRebase();
    DelayedCorrection();
    RotatingSpecificForce();
    EmptyDeadline();
    CachedEdge();
    TangentBiasAndFisher();
    LongRotationEdge();
    TiltObservability();
    SquareRootPrior();
    GravityWindow(PreintegrationMethod::kTangent);
    GravityWindow(PreintegrationMethod::kMidpoint);
    GravityWindow(PreintegrationMethod::kTangent, 4);
    GravityWindow(PreintegrationMethod::kMidpoint, 4);
    StationaryGravityWindow();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
