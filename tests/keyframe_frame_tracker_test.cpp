#include <algorithm>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <type_traits>

#include "../src/frontend/vi_motion_support.h"
#include "../src/frontend/vi_stereo_tracks.h"
#include "keyframe_frontend_fixture.h"
#include "keyframe_seed_fixture.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/fisheye/camera_model.h"
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/pose_refinement_internal.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/stereo_camera_rig.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/temporal_orb_appearance.h"

namespace {
using namespace keyframe;
using keyframe_test::Check;
static_assert(std::is_constructible_v<
                  FrameTracker, Camera, const StereoConfig&, FeatureParallelExecutor*,
                  std::shared_ptr<const StereoModelContext>,
                  std::shared_ptr<const StereoFactorFactory>,
                  std::shared_ptr<const GyroRotation>>,
              "Tracking must accept the same read-only exposure clock as image correction");
void StereoSeedHost() {
  StereoFrame frame, host;
  frame.id = 10;
  frame.timestamp = 1000000000;
  host.id = 7;
  host.timestamp = 850000000;
  host.observations.push_back({2, {80, 80}});
  CameraPose prediction;
  prediction.translation.x() = .1;
  const auto valid = OlderSeedMotion(frame, &host, host.timestamp, prediction);
  Check(valid && std::abs(valid->translation.x() + .1) < 1e-9,
        "Seed projection must map the current camera into the host");
  Check(!OlderSeedMotion(frame, &host, host.timestamp - 1, prediction) &&
            !OlderSeedMotion(frame, nullptr, host.timestamp, prediction),
        "A missing or stale host cannot corroborate a measurement");
  for (auto status : {"imu_bridge", "imu_supported"}) {
    host.status = status;
    Check(!OlderSeedMotion(frame, &host, host.timestamp, prediction),
          "Inertial propagation is not a measured visual baseline");
  }
  host.status = "tracking";
  host.pose.rotation = Eigen::AngleAxisd(.4, Vector3::UnitX()).toRotationMatrix();
  Check(!OlderSeedMotion(frame, &host, host.timestamp, prediction),
        "Unwarped patches need a small view change");
  host.pose = {};
  host.pose.translation.x() = .5;
  Check(!OlderSeedMotion(frame, &host, host.timestamp, prediction),
        "Long translation selected for single-level verification");
  host.pose = {};
  host.observations.clear();
  Check(!OlderSeedMotion(frame, &host, host.timestamp, prediction),
        "An empty reference cannot validate a new depth");
  host.observations.push_back({2, {80, 80}});
  host.timestamp -= 50000000;
  Check(!OlderSeedMotion(frame, &host, host.timestamp, prediction),
        "Distant exposure selected for seed verification");
}

void LocalReseedBudget() {
  const cv::Size size(512, 512);
  std::vector<Observation> mapped{{11, {60, 35}}};
  std::vector<MonoCandidate> pending{{20, {20, 30}}};
  std::vector<cv::Point2f> points;
  for (int x = 10; x < 60; x += 5)
    for (int y = 10; y < 60; y += 5)
      points.emplace_back(x, y);
  const auto pixel = [](auto p) { return p; };
  LimitNewTracks(size, mapped, pending, points, pixel);
  Check(points.size() == 100, "Only textured area must survive when coverage is poor");
  for (int y = 1; y < 8; ++y)
    for (int x = 0; x < 8; ++x) points.emplace_back(64 * x + 22, 64 * y + 22);
  auto cropped = points;
  cv::Mat mask(size, CV_8UC1, cv::Scalar(0));
  mask.rowRange(0, size.height / 2).setTo(255);
  cropped.resize(100 + 24);
  for (int i = 1; i < 3; ++i)
    for (int y = 1; y < 4; ++y)
      for (int x = 0; x < 8; ++x)
        cropped.emplace_back(64 * x + 20 + 10 * i, 64 * y + 20);
  LimitNewTracks(size, mapped, pending, cropped, pixel, mask);
  Check(cropped.size() == 78,
        "Camera mask reduced both usable area and allowed feature density");
  LimitNewTracks(size, mapped, pending, points, pixel);
  Check(points.size() == 58 && points[0] == cv::Point2f(10, 10) &&
            points[2] == cv::Point2f(22, 86),
        "Concentrated new tracks displaced the distributed background");
}

void StereoMotionEvidence() {
  StereoConfig cfg;
  cfg.online_vislam = PreintegrationMethod::kTangent;
  cfg.rolling_shutter = false;
  cfg.track_outliers = true;
  Check(!UseViMotionChecks(cfg), "indoor rectified tracking changed");
  cfg.vehicle_motion = true;
  Check(UseViMotionChecks(cfg), "rectified vehicle could not verify motion");
  cfg.track_outliers = false;
  Check(!UseViMotionChecks(cfg), "vehicle cannot disable motion filtering");
  const Camera camera{200, 200, 160, 120, .1};
  StereoModelContext model(camera, 320, 240);
  cv::Mat image(240, 320, CV_8UC1), previous(image.size(), image.type());
  cv::RNG rng(130);
  rng.fill(image, cv::RNG::UNIFORM, 0, 255);
  rng.fill(previous, cv::RNG::UNIFORM, 0, 255);
  // The left half moves four pixels with the camera. The right half is
  // an unrelated surface whose stereo disparity alone still looks valid.
  image.colRange(0, 150).copyTo(previous.colRange(4, 154));
  const CameraPose previous_from_current{Matrix3::Identity(), {.05, 0., 0.}};
  std::vector<StereoSeed> seeds;
  for (int y = 20; y <= 220; y += 20)
    for (int x = 20; x <= 300; x += 20) {
      if (x == 160) continue;
      Observation obs{-1, {float(x), float(y)}, float(x - 8), float(y)};
      seeds.push_back({obs, {(x - 160) / 80., (y - 120) / 80., 2.5}});
    }
  auto copy = seeds;
  Check(VerifyStereoMotion(model.rig(), previous_from_current, previous, image, {},
                            40, copy) == 77 && copy.size() == 77 &&
            std::all_of(copy.begin(), copy.end(), [](const auto& s) {
              return s.measurement.pixel.x < 160;
            }), "Stereo disparity alone admitted a moving surface");
  copy = seeds;
  Check(!VerifyStereoMotion(model.rig(), previous_from_current, {}, image, {},
                             40, copy) && copy.size() == seeds.size(),
        "Missing temporal reference changed the original seed path");
  cv::Mat blocked(image.size(), CV_8UC1, cv::Scalar(0));
  Check(!VerifyStereoMotion(model.rig(), previous_from_current, previous, image,
                             blocked, 40, copy) && copy.size() == seeds.size(),
        "Masked pixels must not supply temporal evidence");
  copy.resize(28);
  Check(!VerifyStereoMotion(model.rig(), previous_from_current, previous, image,
                             {}, 0, copy) && copy.size() == 28,
        "Motion checks must not consume the last usable stereo support");
  copy.resize(14);
  Check(VerifyStereoMotion(model.rig(), previous_from_current, previous, image,
                            {}, 17, copy) == 7 && copy.size() == 7,
        "Surviving mapped tracks must count toward minimum stereo support");
}
void StableStereoEvidence() {
  const cv::Size size{640, 480};
  std::vector<Observation> obs;
  for (int i = 0; i < 40; ++i) {
    const auto x = 100.f + 130.f * (i % 4), y = 80.f + 100.f * (i / 4 % 4);
    obs.push_back({i, {x, y}, x - 10, y});
  }
  const auto good = [](const auto& o) { return o.point < 34; };
  Check(StableStereoSupport(obs, size, good),
        "A distributed inertially verified track set needs no descriptor retry");
  Check(StableStereoSupport({obs.begin(), obs.begin() + 30}, size, good) &&
            !StableStereoSupport({obs.begin(), obs.begin() + 29}, size, good) &&
            !StableStereoSupport(obs, size, [](const auto& o) { return o.point < 30; }),
        "A spatially verified sparse stereo set must still agree with motion");
  for (auto& o : obs) o.right = -1;
  Check(!StableStereoSupport(obs, size, good), "Left rays cannot prove stereo support");
  for (auto& o : obs) { o.pixel = {20.f + o.point, 24.f}; o.right = 10; }
  Check(!StableStereoSupport(obs, size, good),
        "A single region cannot skip recovery");
  obs.resize(22);
  Check(!StableStereoSupport(obs, size, good), "Sparse stereo lost its retry");
}

void IndependentMotionSupport() {
  // A spatially coherent object supplies two thirds of the features.
  std::vector<Observation> all;
  std::vector<cv::Point2f> predicted;
  for (int i = 0; i < 96; ++i) {
    cv::Point2f p(50.f + 75.f * (i % 8), 60.f + 110.f * ((i / 8) % 4));
    predicted.push_back(p);
    if (i >= 32) p.x += 15.f;
    all.push_back({i, p});
  }
  const auto project = [&](int i) { return std::optional<cv::Point2f>(predicted[i]); };
  auto tracked = all;
  bool support = false;
  Check(ScreenPredictedFlow(tracked, {640, 480}, project, &support) == 64 && support &&
            tracked.size() == 32 && tracked.front().point == 0 &&
            tracked.back().point == 31, "Moving majority hid distributed map support");
  tracked = all;
  for (auto& o : tracked) o.pixel.y += 18;
  Check(!ScreenPredictedFlow(tracked, {640, 480}, project, &support) && !support &&
            tracked.size() == 96,
        "A wrong inertial prediction must not erase optical flow");
  tracked = all;
  for (int i = 0; i < 32; ++i) tracked[i].pixel = predicted[i] = {40.f + i, 42.f};
  Check(!ScreenPredictedFlow(tracked, {640, 480}, project) && tracked.size() == 96,
        "One image cell cannot verify a motion prediction");

  CameraPose relative{Matrix3::Identity(), {-.1, 0., 0.}};
  const Vector3 ray = Vector3::UnitZ();
  Check(ViCandidateConsistent(relative, ray, Vector3(-.1, 0., 1.).normalized()) &&
            !ViCandidateConsistent(relative, ray, Vector3(-.1, .1, 1.).normalized()) &&
            !ViCandidateConsistent(relative, ray, Vector3(.1, 0., 1.).normalized()),
        "A depth-free candidate must be compatible with a positive depth ray");
  Check(!ConsistentRecoveryPixel(true, {15., 30.}, {26.f, 30.f}) &&
            ConsistentRecoveryPixel(true, {15., 30.}, {17.f, 31.f}) &&
            ConsistentRecoveryPixel(false, {15., 30.}, {26.f, 30.f}) &&
            !ConsistentRecoveryPixel(false, {15., 30.}, {56.f, 30.f}),
        "Metric motion failed to distinguish incompatible third-view measurements");
  relative.translation.setZero();
  Check(ViCandidateConsistent(relative, ray, Vector3(.1, 0., 1.).normalized()),
        "Pure rotation has no epipolar baseline");
  relative.translation = Vector3::UnitZ();
  Check(ViCandidateConsistent(relative, ray, Vector3(.1, 0., 1.).normalized()),
        "Translation along the observation ray leaves the epipole ambiguous");
}

void RejectWeakForegroundRotation() {
  StereoFrame frame;
  frame.observations.resize(20);
  const CameraPose predicted{Matrix3::Identity(), Vector3::Zero()};
  frame.pose = predicted;
  frame.pose.translation.x() = 2.;
  Check(!WeakRotationConflict(frame, predicted, 75),
        "A different visual scale cannot cause an angular conflict");
  frame.pose.rotation = Eigen::AngleAxisd(.09, Vector3::UnitY()).toRotationMatrix();
  Check(WeakRotationConflict(frame, predicted, 75),
        "Sparse foreground motion conflicts with the independently propagated rotation");
  frame.status = "relocalized";
  Check(!WeakRotationConflict(frame, predicted, 75), "Relocalization can change the map frame");
  frame.status = "tracking";
  frame.observations.resize(100);
  Check(!WeakRotationConflict(frame, predicted, 75),
        "A well supported solution remains subject to the joint visual gate");
}

void RetainOnlyVerifiedLeftRays() {
  const std::vector<Observation> before{
      {10, {40, 50}, 35, 50}, {11, {50, 60}, 44, 60}, {12, {60, 70}, 54, 70},
      {13, {80, 90}, 75, 90}, {11, {50, 60}, 44, 60}};
  auto anchor = before.front();
  Check(ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kReuse,
        "An unchanged, verified pixel needs no second stereo search");
  anchor.pixel.x += .5f;
  Check(ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kLocal,
        "A subpixel anchor update should keep its disparity seed");
  anchor.pixel.y += 2.f;
  Check(ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kFull &&
            ViAnchorSearch(before.front(), before[1]) == ViStereoSearch::kFull,
        "Do not transfer disparity across large changes or landmark IDs");
  anchor = before.front();
  anchor.right = -1.f;
  Check(ViAnchorSearch(anchor, anchor) == ViStereoSearch::kFull &&
            ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kFull,
        "A missing or invalidated disparity still needs stereo search");
  std::vector<Observation> tracked{before.front()};
  const auto project = [](int id) -> std::optional<cv::Point2f> {
    if (id == 11) return cv::Point2f(50.2f, 59.5f);
    if (id == 12) return cv::Point2f(60.f, 73.f);
    return {};
  };
  RetainViLeftRays(before, tracked, project);
  Check(tracked.size() == 2 && tracked.front().right == 35 &&
            tracked[1].point == 11 && tracked[1].pixel == before[1].pixel &&
            tracked[1].right < 0 && tracked[1].right_y < 0,
        "Lost verified left pixels, restored bad disparity or duplicated a landmark");
  RetainViLeftRays(before, tracked, project);
  Check(tracked.size() == 2, "Restored a left measurement twice");
}
void InertialSeedsForFastMotion() {
  cv::Mat image(480, 640, CV_8UC1),
      shifted = cv::Mat::zeros(image.size(), image.type());
  cv::RNG rng(381);
  rng.fill(image, cv::RNG::UNIFORM, 0, 256);
  const cv::Point2f delta(88, 32);
  image(cv::Rect(0, 0, 552, 448)).copyTo(shifted(cv::Rect(88, 32, 552, 448)));
  StereoFrontend frontend(Camera{});
  std::vector<Observation> features;
  std::vector<cv::Point2f> predictions;
  for (int y = 120; y <= 320; y += 40)
    for (int x = 120; x <= 400; x += 40) {
      const cv::Point2f p(x, y);
      features.push_back({static_cast<int>(features.size()), p});
      predictions.push_back(p + delta + cv::Point2f(.8f, -.5f));
    }
  const auto correct = [&](const std::vector<cv::Point2f>& seeds) {
    const auto tracks = frontend.Track(image, shifted, features, 1., seeds);
    return std::count_if(tracks.begin(), tracks.end(), [&](const auto& o) {
      return cv::norm(o.pixel - features.at(o.point).pixel - delta) < .5;
    });
  };
  const auto guided = correct(predictions);
  Check(guided >= 44 && guided > correct({}),
        "Predicted LK seeds must recover large displacements");
  std::fill(predictions.begin(), predictions.end(), cv::Point2f(-1, -1));
  Check(frontend.Track(image, image, features, 1., predictions).size() ==
            features.size(),
        "Out-of-view projections must fall back to the visual seed");
}
void BackgroundMotion(const StereoFactorFactory& factory, int64_t time) {
  Check(PreferGyroTranslation(90, 100, 80, .021, .009) &&
            !PreferGyroTranslation(100, 90, 79, .021, .009) &&
            !PreferGyroTranslation(90, 100, 79, .021, .009) &&
            !PreferGyroTranslation(40, 40, 34, .021, .009) &&
            !PreferGyroTranslation(90, 90, 90, .018, .013) &&
            !PreferGyroTranslation(90, 90, 90, .030, .015),
        "A gyro fit must retain visual support and reduce the metric discrepancy");
  Check(NearTracksDominate(50, 30) && !NearTracksDominate(50, 29) &&
            !NearTracksDominate(100, 70) && !NearTracksDominate(24, 26),
        "Only a close majority with scarce distant support needs a retry");
  Check(NearTracksDominate(53, 28, 7) && !NearTracksDominate(53, 28, 3) &&
            !NearTracksDominate(53, 26, 7) && !NearTracksDominate(52, 26, 7) &&
            NearTracksDominate(50, 25, 4),
        "Use ray rejects to request independent support for a close majority");
  const auto& model = *factory.geometry()->workingModel();
  const auto& rig = model.rig();
  std::vector<SnapshotPoint> points;
  StereoFrame measured;
  measured.id = 3;
  measured.timestamp = time;
  // 20 distant static landmarks, a stationary close point and a patch
  // moving by 4 cm. Map units are deliberately different from metres.
  for (int i = 0; i < 60; ++i) {
    const double x = (.24 + .13 * (i % 5)) * model.width() + i / 20;
    const double y = (.26 + .16 * ((i / 5) % 4)) * model.height() + i / 20;
    Vector3 ray;
    Check(rig.UnprojectLeft({x, y}, ray), "Background fixture ray");
    const auto position = (ray * (i < 20 ? 9. : 2.)).eval();
    points.push_back({i, position});
    Eigen::Vector2d pixel;
    Check(rig.ProjectLeft(position + Vector3(i > 20 ? .4 : 0., 0., 0.), pixel),
          "Background fixture projection");
    measured.observations.push_back(
        {i, cv::Point2f(static_cast<float>(pixel.x()), static_cast<float>(pixel.y()))});
  }
  ObservationPublisher publisher(factory.session(), factory.geometry(), factory.noise());
  publisher.Stamp(measured, .01, .01);
  auto map = LocalMapSnapshot::Create(
      {factory.session(), 0, 0, -1, 0, "camera", "noise"}, {}, points, {});
  auto frame = measured;
  frame.pose.translation.x() = .4;
  const CameraPose prediction;
  auto sparse = measured.observations;
  sparse.erase(sparse.begin(), sparse.begin() + 6);
  Check(!RetryBackgroundTranslation(frame, true, prediction, .1, sparse, factory, *map) &&
            frame.pose.translation.x() == .4 && frame.observations.size() == 60,
        "Insufficient independent depth support must leave PnP untouched");
  Check(RetryBackgroundTranslation(frame, true, prediction, .1,
                                   measured.observations, factory, *map) &&
            frame.pose.Center().norm() < 1.e-4 &&
            frame.observations.size() == 21 && frame.observations.back().point == 20,
        "Retry must reject moving pixels and keep static close points");
  Check(!RetryBackgroundTranslation(frame, true, prediction, .1,
                                    measured.observations, factory, *map),
        "Do not replace a pose already supported by the distant pixels");
}
void TemporalMeasurementsMustBeDistinct() {
  StereoFrame pose;
  pose.observations.resize(40);
  const CameraPose prediction;
  pose.pose.translation.x() = .3;
  Check(!WeakPoseConflict(pose, prediction, .1), "Translation alone requested a retry");
  pose.pose.rotation = Eigen::AngleAxisd(.02, Vector3::UnitY()).toRotationMatrix();
  Check(WeakPoseConflict(pose, prediction, .1) && !WeakPoseConflict(pose, prediction, .05) &&
            !WeakPoseConflict(pose, prediction, 0.),
        "Compare sparse motion in metres only after scale alignment");
  pose.observations.resize(50);
  Check(!WeakPoseConflict(pose, prediction, .1), "Ordinary PnP triggered extra searches");
  Check(TemporalSearchFor(false, 51, false, true) == TemporalSearch::kCombine &&
            TemporalSearchFor(false, 0, false, true) == TemporalSearch::kCombine,
        "Failed PnP must allow recovery even before VI alignment");
  Check(TemporalSearchFor(true, 15, false, true) == TemporalSearch::kAlternate &&
            TemporalSearchFor(true, 15, true, true) == TemporalSearch::kCombine,
        "Keep a sparse visual solution unless recovering from a bridge");
  Check(TemporalSearchFor(true, 18, true, true) == TemporalSearch::kSingle &&
            TemporalSearchFor(false, 51, false, false) == TemporalSearch::kAlternate,
        "Keep the ordinary and synchronous search budgets");
  const CrossKeyframeMatch a{8, {40, 30}, {75, 75}, 9, {55, 65}};
  CrossKeyframeMatch b{8, {90, 30}, {95, 75}, 9, {85, 65}};
  Check(!OverlapsTemporalMatch(a, b), "Separate temporal matches must survive");
  b.current_pixel = {78, 75};
  Check(OverlapsTemporalMatch(a, b), "Repeated current measurement counted twice");
  b.current_pixel = {95, 75};
  b.support_pixel = {56, 64};
  Check(OverlapsTemporalMatch(a, b), "Repeated middle measurement counted twice");
  b.support_pixel = {85, 65};
  b.host_pixel = {42, 31};
  Check(OverlapsTemporalMatch(a, b), "Repeated host measurement counted twice");
  b.host = 7;
  Check(!OverlapsTemporalMatch(a, b), "Pixel coordinates alone cannot identify a host");
}
void RecoverPendingPixels() {
  auto lens = std::make_shared<fisheye::KannalaBrandt4>(
      fisheye::KannalaBrandt4({260, 260, 320, 240, .01, -.002, 0, 0, 640, 480}));
  StereoCameraRig rig(lens, lens, Matrix3::Identity(), Vector3(-.05, 0., 0.));
  cv::Mat image(480, 640, CV_8U);
  cv::RNG(93).fill(image, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(image, image, {5, 5}, 1.);
  TemporalPyramids pair;
  pair.Prepare(image, image.clone());
  const std::vector<MonoCandidate> pending = {
      {15, {240, 220}}, {22, {320, 240}}, {39, {390, 225}}, {70, {460, 250}}};
  TemporalFlowResult flow;
  flow.forward = {{243, 221}, {}, {}, {}};
  flow.valid = {1, 0, 0, 0};
  cv::Mat mask(image.size(), CV_8U, cv::Scalar(255));
  mask.at<uchar>(225, 390) = 0;
  std::vector<Observation> dense = {{0, {455, 235}}, {1, {480, 251}}, {2, {499, 213}}};
  Check(RetryCandidateFlow(rig, pair, {}, .1, mask, dense, pending, flow) == 1 &&
            flow.forward[0] == cv::Point2f(243, 221) &&
            cv::norm(flow.forward[1] - pending[1].pixel) < .1 &&
            flow.valid == std::vector<unsigned char>({1, 1, 0, 0}),
        "Candidate retry changed existing flow, ignored the mask or overfilled a cell");

  // The texture now moves vertically. A local LK match is photometrically
  // valid, but incompatible with the independent horizontal camera motion.
  cv::Mat shifted;
  const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1., 0., 0., 0., 1., 3.);
  cv::warpAffine(image, shifted, shift, image.size());
  pair.Prepare(image, shifted);
  CameraPose motion;
  motion.translation.x() = .02;
  flow.valid[1] = 0;
  Check(!RetryCandidateFlow(rig, pair, motion, .1, mask, dense, pending, flow) &&
            !flow.valid[1], "An epipolar conflict must stay rejected");
}
void RotationCompensatedRemeasurement() {
  fisheye::KannalaBrandt4 lens({260, 260, 320, 240, .01, -.002, 0, 0, 640, 480});
  auto model = std::make_shared<fisheye::KannalaBrandt4>(lens);
  StereoCameraRig rig(model, model, Matrix3::Identity(), Vector3(-.05, 0., 0.));
  StereoImages before, after;
  before.left.create(480, 640, CV_8UC1);
  cv::RNG rng(88);
  rng.fill(before.left, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(before.left, before.left, {5, 5}, .9);
  constexpr double angle = .22;
  const auto rotation = Eigen::AngleAxisd(angle, Vector3::UnitZ()).toRotationMatrix();
  cv::warpAffine(before.left, after.left,
                 cv::getRotationMatrix2D({320, 240}, -angle * 180 / CV_PI, 1.),
                 before.left.size());
  after.left_mask = cv::Mat(before.left.size(), CV_8U, cv::Scalar(255));
  std::vector<Observation> source;
  std::vector<cv::Point2f> seeds, truth;
  for (int y = 100; y <= 340; y += 40)
    for (int x = 120; x <= 480; x += 40) {
      const cv::Point2f p(x, y);
      const Vector3 v = rotation * Vector3(x - 320, y - 240, 0);
      source.push_back({static_cast<int>(source.size()), p, p.x - 20, p.y});
      truth.emplace_back(320 + v.x(), 240 + v.y());
      seeds.push_back(truth.back() + cv::Point2f(1.4f, -.7f));
    }
  cv::circle(after.left_mask, truth[1], 6, 0, -1);
  seeds[2] = {-1, -1};
  std::vector<Observation> tracks{{0, truth[0]}};
  RecoverRotatedTracks(rig, before, after, rotation, source, seeds, tracks, nullptr);
  Check(tracks.size() >= 50 && tracks.front().pixel == truth[0],
        "Fast rotation recovery lost texture or replaced a good observation");
  for (size_t i = 1; i < tracks.size(); ++i) {
    const auto& o = tracks[i];
    Check(o.point >= 3 && cv::norm(o.pixel - truth.at(o.point)) < .55 &&
              o.right < 0 && o.right_y < 0,
          "Recovery copied a prediction, inherited disparity or ignored the mask");
  }
  after.left.setTo(0);
  tracks.clear();
  RecoverRotatedTracks(rig, before, after, rotation, source, seeds, tracks, nullptr);
  Check(tracks.empty(), "No predicted pixel on a blank image is a measurement");
}

void AppearanceRejectsDrift() {
  cv::Mat initial(120, 160, CV_8UC1), different(initial.size(), initial.type());
  cv::RNG random(17);
  random.fill(initial, cv::RNG::UNIFORM, 0, 256);
  random.fill(different, cv::RNG::UNIFORM, 0, 256);
  const cv::Point2f point(82, 61), border(4, 4);
  TemporalOrbAppearance appearance;
  OrbAppearanceChecks counts;
  const std::vector<TemporalAppearanceObservation> tracks{
      {4, point, point}, {8, border, border}};
  const auto same = appearance.Check(initial, initial, tracks, counts);
  Check(same[0] == OrbAppearance::kConsistent &&
            same[1] == OrbAppearance::kConsistent && counts.compared == 1,
        "consistent appearance and unmeasurable border tracks must pass");
  const auto changed = appearance.Check(different, different, tracks, counts, 112);
  Check(changed[0] == OrbAppearance::kChanged &&
            changed[1] == OrbAppearance::kConsistent,
        "an old appearance mismatch with a consistent recent view must remain trackable");
  const auto abrupt = appearance.Check(initial, different, tracks, counts, 112);
  Check(abrupt[0] == OrbAppearance::kAbruptChange,
        "disagreement with both views must flag an abrupt appearance change");
  const auto conservative = appearance.Check(initial, different, tracks, counts);
  Check(conservative[0] == OrbAppearance::kConsistent,
        "the default Hamming limit must allow borderline differences");
  appearance.Forget(tracks.front().track);
  const auto reacquired = appearance.Check(different, different, tracks, counts);
  Check(reacquired[0] == OrbAppearance::kConsistent,
        "a restarted track must seed its appearance from the new view");
  StereoFrontend frontend(Camera{});
  Check(frontend.RedetectDriftedCorners(different, {{-1, border}}, {point}, 4) == 1,
        "a rejected temporal match must trigger a new corner in the current image");
  const auto& replacement = frontend.monoCandidates().front();
  Check(replacement.track != tracks.front().track &&
            cv::norm(replacement.pixel - point) <= 25,
        "replacement must have a fresh ID near the rejected observation");
  const auto stereo = DetectStereoSeedCorners(different, {}, 4,
                                               frontend.monoCandidates());
  Check(stereo.size() > 1 && stereo.front() == replacement.pixel,
        "stereo seed matching must prioritize replacement corners and retain a fallback");
}
std::shared_ptr<const LocalMapSnapshot> Snapshot(
    const FrameTracker& tracker, const std::vector<StereoFrame>& history,
    const std::vector<Landmark>& points, const StereoFactorFactory& factory,
    const StereoConfig& config) {
  LocalMapToken token;
  token.session = factory.session();
  token.revision = history.size();
  token.geometry_generation = 3;
  token.calibration_version =
      factory.geometry()->left().workingCalibrationVersion();
  token.noise_version = factory.noise()->version();
  std::vector<int> keyframes;
  for (const auto& frame : history)
    if (frame.keyframe) keyframes.push_back(frame.id);
  if (!history.empty()) {
    token.reference_frame = history.back().id;
    token.reference_timestamp = history.back().timestamp;
  }
  return BuildLocalMapSnapshot({history, points, keyframes}, token,
                               tracker.Requirements(config.tracking_budget),
                               config.tracking_budget, factory);
}
void ParallelRelocalization(FrameTracker& tracker, const StereoConfig& config,
                            const StereoFactorFactory& factory, Camera camera,
                            const cv::Mat& image, ObservationPublisher& publisher,
                            FeatureParallelExecutor& pool) {
  std::vector<cv::KeyPoint> features;
  cv::Mat descriptors;
  cv::ORB::create(2000)->detectAndCompute(image, cv::noArray(), features, descriptors);
  Check(descriptors.rows >= 80, "recovery texture");
  std::vector<Landmark> points;
  std::vector<int> ids;
  StereoFrame host;
  host.keyframe = true;
  host.timestamp = 1;
  for (int i = 0; i < 80; ++i) {
    const auto uv = features[i].pt;
    const double depth = 2. + .25 * (i % 9);
    points.push_back({{depth * (uv.x - camera.cx) / camera.fx,
                       depth * (uv.y - camera.cy) / camera.fy, depth}});
    host.observations.push_back({i, uv});
    ids.push_back(i);
  }
  const auto stamp = [&](StereoFrame& frame) { publisher.Stamp(frame, .01, .01); };
  Relocalizer matcher;
  std::vector<StereoFrame> hosts;
  for (int id = 0; id < 5; ++id) {
    host.id = id;
    host.timestamp += 50000000;
    for (auto& pixel : host.observations) pixel.binding.reset();
    stamp(host);
    hosts.push_back(host);
    matcher.ImportEntry(id, host.pose, descriptors.rowRange(0, 80), ids);
  }
  const auto map = Snapshot(tracker, hosts, points, factory, config);
  auto predicted = hosts.back();
  // A fifth of the associations are wrong. Keep immutable pixel bindings,
  // swap only the associated map points, and check that IDs survive fitting.
  for (int i = 0; i < 16; ++i)
    predicted.observations[i].point = (i + 8) % 16;
  predicted.pose.translation.x() += .001;
  auto unsupported = predicted;
  unsupported.pose.translation.x() += 1;
  const auto original = unsupported;
  PoseDiagnostics diagnostics;
  Check(!TryRefineInertialPrediction(factory, unsupported, *map,
                                     config.tracking_budget, 1., diagnostics) &&
            unsupported.pose.translation == original.pose.translation &&
            unsupported.observations.size() == original.observations.size() &&
            unsupported.observations[0].point == original.observations[0].point,
        "A bad prediction must leave the full PnP fallback intact");
  Check(TryRefineInertialPrediction(factory, predicted, *map,
                                    config.tracking_budget, 1., diagnostics) &&
            diagnostics.inputs == 80 && diagnostics.ransac_inliers == 0 &&
            diagnostics.refined_inliers >= 64 &&
            predicted.pose.translation.norm() < .001 &&
            predicted.observations.back().point == 79,
        "A supported prediction must refine without PnP and preserve map IDs");
  auto cluster = hosts.back();
  auto clustered_points = points;
  for (auto& obs : cluster.observations) {
    const auto i = obs.point;
    obs.pixel = {float(camera.cx + 5 + i % 10), float(camera.cy + 5 + i / 10)};
    const double z = points[i].position.z();
    clustered_points[i].position =
        {z * (obs.pixel.x - camera.cx) / camera.fx,
         z * (obs.pixel.y - camera.cy) / camera.fy, z};
    obs.binding.reset();
  }
  stamp(cluster);
  const auto cluster_map = Snapshot(tracker, hosts, clustered_points, factory, config);
  Check(!TryRefineInertialPrediction(factory, cluster, *cluster_map,
                                     config.tracking_budget, 1., diagnostics),
        "Concentrated support cannot independently verify a predicted pose");
  StereoFrame serial, parallel;
  serial.id = parallel.id = 5;
  serial.timestamp = parallel.timestamp = host.timestamp + 50000000;
  Check(matcher.Recover(image, serial, *map, tracker.optimizer(), stamp, 5) &&
            matcher.Recover(image, parallel, *map, tracker.optimizer(), stamp, 5, &pool),
        "Multi-host recovery should match identical textured views");
  Check(serial.observations.size() == parallel.observations.size() &&
            serial.observations.size() >= 30,
        "Parallel recovery lost matches");
  for (size_t i = 0; i < serial.observations.size(); ++i)
    Check(serial.observations[i].point == parallel.observations[i].point &&
              serial.observations[i].pixel == parallel.observations[i].pixel,
          "Parallel relocalization reordered tied candidates");
}

void Sequence(const std::filesystem::path& root, StereoImageMode mode) {
  EurocReader reader(root, mode);
  StereoConfig config;
  config.image_mode = mode;
  config.stereo_temporal_cycle = true;
  config.temporal_orb_check = true;
  config.temporal_orb_max_hamming = 112;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  auto noise = std::make_shared<const ObservationNoise>(
      config.pixel_noise, mode == StereoImageMode::kRawModel
                              ? "raw_sensor_pixel"
                              : "rectified_pixel");
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 7, noise);
  ObservationPublisher publisher(7, geometry, noise);
  if (mode == StereoImageMode::kRawModel)
    BackgroundMotion(*factory, reader.timestamps().at(3));
  FrameTracker tracker(
      reader.camera(), config, nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  FrontendTelemetry telemetry(root, false);
  const auto images = reader.Read(0);
  std::vector<StereoFrame> history;
  std::vector<Landmark> points;
  const auto pending = tracker.Process(
      {0, reader.timestamps()[0], images, {}},
      Snapshot(tracker, history, points, *factory, config), {}, telemetry);
  Check(!pending.tracking.pose_valid &&
            pending.tracking.state == TrackingState::kInitializing &&
            pending.tracking.map_version == 0 &&
            pending.tracking.source_token &&
            pending.tracking.source_token->session == factory->session(),
        "first frame must wait for mapping support");
  auto initial = pending.tracking.frame;
  keyframe_test::InitializeFromSeeds(reader.camera(), factory,
                                     tracker.frontend(), images, initial,
                                     points, 600);
  initial.keyframe = true;
  publisher.Stamp(initial, .01, .01);
  Check(initial.observations.size() >= 30, "initial stereo fixture support");
  history.push_back(initial);
  tracker.RememberTrackingCaches(images, history.back(), telemetry);
  tracker.RememberRelocalizer(images, history.back(), telemetry);
  FeatureParallelExecutor pool(4);
  if (mode == StereoImageMode::kRectified)
    ParallelRelocalization(tracker, config, *factory, reader.camera(), images.left,
                           publisher, pool);
  FrameTracker parallel_tracker(
      reader.camera(), config, &pool,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  parallel_tracker.RememberMapPatches(images.left, history.back());
  const auto recovery_map = Snapshot(tracker, history, points, *factory, config);
  StereoFrame serial_recovery, parallel_recovery;
  TrackingWorkStatistics patches;
  tracker.RecoverMapObservations(serial_recovery, *recovery_map, images.left,
                                 0, 1., {}, false, &patches);
  parallel_tracker.RecoverMapObservations(parallel_recovery, *recovery_map,
                                          images.left);
  Check(serial_recovery.observations.size() >= 16 &&
            serial_recovery.observations.size() == parallel_recovery.observations.size(),
        "Parallel patch evaluation must retain the serial recovery cohort");
  Check(patches.map_patch_attempts >= serial_recovery.observations.size() &&
            patches.map_patch_matches == serial_recovery.observations.size(),
        "pre-pose patch attempts and admitted measurements must be counted");
  {
    // After a map merge a patch may still be keyed by the old landmark ID.
    // A temporal observation of the canonical landmark owns this exposure,
    // even if the patch would pass the pixel-distance duplicate check.
    StereoConfig mono;
    mono.image_mode = mode;
    mono.monocular = true;
    mono.online_vislam = PreintegrationMethod::kTangent;
    mono.mono_map_matching = true;
    FrameTracker active(reader.camera(), mono, nullptr,
                        mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
    active.RememberMapPatches(images.left, initial);
    auto selected = recovery_map->points();
    const auto& match = serial_recovery.observations.front();
    const int canonical = static_cast<int>(points.size());
    auto merged = *recovery_map->FindPoint(match.point);
    merged.id = merged.canonical_id = canonical;
    for (auto& p : selected)
      if (p.id == match.point) p.canonical_id = canonical;
    selected.push_back(merged);
    auto compact = LocalMapSnapshot::Create(recovery_map->token(), recovery_map->frames(),
                                             std::move(selected), {});
    StereoFrame temporal;
    temporal.observations.push_back({canonical, match.pixel + cv::Point2f(6, 0), -1, -1});
    active.RecoverMapObservations(temporal, *compact, images.left);
    Check(std::count_if(temporal.observations.begin(), temporal.observations.end(),
                        [&](const Observation& o) {
                          return compact->CanonicalPoint(o.point) == canonical;
                        }) == 1, "a merged landmark entered the pose fit twice");
    StereoFrame missing;
    active.RecoverMapObservations(missing, *compact, images.left);
    Check(std::count_if(missing.observations.begin(), missing.observations.end(),
                        [&](const Observation& o) {
                          return o.point == canonical && o.pixel == match.pixel;
                        }) == 1, "the cached pixel did not follow its merged landmark");
  }
  for (size_t i = 0; i < serial_recovery.observations.size(); ++i) {
    const auto& serial = serial_recovery.observations[i];
    const auto& parallel = parallel_recovery.observations[i];
    Check(serial.point == parallel.point && serial.pixel == parallel.pixel,
          "Parallel recovery changed a point, pixel, or acceptance order");
  }
  StereoFrame masked_recovery;
  const cv::Mat blocked(images.left.size(), CV_8UC1, cv::Scalar(0));
  parallel_tracker.RecoverMapObservations(masked_recovery, *recovery_map,
                                          images.left, 0, 1., blocked);
  Check(masked_recovery.observations.empty(),
        "Patch recovery reintroduced measurements inside the camera mask");
  if (mode == StereoImageMode::kRawModel) {
    // The best correlation can be a real corner on a moving object.
    // A narrow IMU-verified search must reject a distant maximum rather
    // than find an arbitrary second peak inside the smaller radius.
    cv::Mat displaced = cv::Mat::zeros(images.left.size(), images.left.type());
    images.left.colRange(0, images.left.cols - 6).copyTo(
        displaced.colRange(6, images.left.cols));
    StereoFrame ordinary, checked, aligned, serial;
    TrackingWorkStatistics counts, serial_counts;
    parallel_tracker.RecoverMapObservations(ordinary, *recovery_map, displaced);
    parallel_tracker.RecoverMapObservations(checked, *recovery_map, displaced,
                                            0, 1., {}, true, &counts);
    tracker.RecoverMapObservations(serial, *recovery_map, displaced,
                                   0, 1., {}, true, &serial_counts);
    Check(counts.map_patch_motion_rejected >= 16 &&
              counts.map_patch_motion_rejected == serial_counts.map_patch_motion_rejected &&
              serial.observations.size() == checked.observations.size(),
          "Parallel correlation changed the motion check or its counters");
    parallel_tracker.RecoverMapObservations(aligned, *recovery_map, images.left,
                                            0, 1., {}, true);
    Check(ordinary.observations.size() >= 16 &&
              checked.observations.size() * 2 < ordinary.observations.size() &&
              aligned.observations.size() >= 16,
          "Incompatible map patches consumed the VI recovery budget");

    StereoConfig dynamic = config;
    dynamic.rolling_shutter = true;
    dynamic.track_outliers = true;
    dynamic.online_vislam = PreintegrationMethod::kTangent;
    FrameTracker recent(reader.camera(), dynamic, nullptr, reader.model(), factory);
    StereoFrame stale;
    for (int i = 0; i < 4000; ++i)
      stale.observations.push_back(
          {1000 + i, initial.observations[i % initial.observations.size()].pixel});
    recent.RememberMapPatches(images.left, stale);
    auto fresh = initial;
    fresh.id = 1;
    recent.RememberMapPatches(images.left, fresh);
    StereoFrame recovered;
    recent.RecoverMapObservations(recovered, *recovery_map, images.left);
    Check(recovered.observations.size() >= 16,
          "Full patch bank evicted current landmarks before stale ones");
  }
  auto snapshot = history;
  auto point_snapshot = points;
  FrameTrackingCallbacks callbacks;
  callbacks.capture_candidates = true;
  callbacks.prepare = [&](StereoFrame& frame) {
    publisher.Stamp(frame, .01, .01);
  };
  auto result =
      tracker.Process({1, reader.timestamps()[1], images, images},
                      Snapshot(tracker, history, points, *factory, config),
                      callbacks, telemetry);
  Check(result.failure == FrameTrackingFailure::kNone &&
            result.tracking.pose_valid && result.tracking.map_version == 1 &&
            result.tracking.source_token &&
            result.tracking.source_token->session == factory->session() &&
            result.tracking.source_token->revision == 1 &&
            result.tracking.source_token->geometry_generation == 3 &&
            result.tracking.source_token->reference_frame == 0 &&
            result.tracking.source_token->reference_timestamp ==
                initial.timestamp &&
            !result.tracking.frame.keyframe,
        "actual tracking failed or leaked mapping state");
  Check(result.tracking.quality.input_observations >= 30 &&
            result.tracking.quality.retained_input_observations > 0 &&
            result.tracking.quality.inlier_ratio &&
            *result.tracking.quality.inlier_ratio <= 1 &&
            result.cycle_statistics.right_tracks_attempted > 0,
        "cohort or temporal-cycle evidence missing");
  Check(!result.diagnostics.candidates.empty() &&
            result.diagnostics.accepted.size() ==
                result.tracking.frame.observations.size(),
        "tracking diagnostics lost");
  Check(result.tracking.work.orb_appearance_compared > 0 &&
            result.tracking.work.orb_appearance_rejected == 0,
        "temporal ORB must verify repeat observations in both image models");
  Check(history.size() == snapshot.size() &&
            points.size() == point_snapshot.size(),
        "tracking changed map sizes");
  for (size_t i = 0; i < points.size(); ++i)
    Check(points[i].position == point_snapshot[i].position,
          "tracking changed map points");
  for (size_t i = 0; i < initial.observations.size(); ++i)
    Check(
        history[0].observations[i].pixel == snapshot[0].observations[i].pixel &&
            history[0].observations[i].binding ==
                snapshot[0].observations[i].binding,
        "tracking changed historical observations");
  auto copy = result.tracking;
  const auto lookup = [&](int point) { return points.at(point).position; };
  auto warm = copy.frame;
  PoseDiagnostics warm_diagnostics;
  Check(tracker.optimizer().RefineTrackedWithPointLookup(warm, lookup,
                                                         &warm_diagnostics) &&
            warm_diagnostics.ransac_inliers == 0 &&
            warm.observations.size() >= 15,
        "A well-supported prior must take the warm refinement path");
  auto fallback = copy.frame;
  fallback.pose.translation.x() += 1.0;
  auto cold = fallback;
  PoseDiagnostics fallback_diagnostics, cold_diagnostics;
  cv::setRNGSeed(7);
  Check(tracker.optimizer().RefineTrackedWithPointLookup(fallback, lookup,
                                                         &fallback_diagnostics),
        "A weak prior must fall back to cold pose tracking");
  cv::setRNGSeed(7);
  Check(tracker.optimizer().TrackWithPointLookup(cold, lookup,
                                                 &cold_diagnostics) &&
            fallback_diagnostics.ransac_inliers > 0 &&
            fallback_diagnostics.ransac_inliers ==
                cold_diagnostics.ransac_inliers &&
            fallback.pose.translation == cold.pose.translation &&
            fallback.pose.rotation == cold.pose.rotation &&
            fallback.observations.size() == cold.observations.size(),
        "Cold fallback must match the usual robust tracker");
  result.tracking.frame.observations.clear();
  Check(copy.frame.observations.size() >= 30 &&
            history[0].observations.size() == initial.observations.size(),
        "tracking result aliases mutable frame storage");
  StereoImages changed = images;
  changed.left = images.left.clone();
  changed.right = images.right.clone();
  for (auto* image : {&changed.left, &changed.right}) {
    auto region = (*image)(cv::Rect(0, 0, image->cols / 2, image->rows));
    cv::bitwise_not(region, region);
  }
  auto changed_history = history;
  changed_history.push_back(copy.frame);
  const auto appearance_checked = tracker.Process(
      {2, copy.frame.timestamp + 50000000, changed, changed},
      Snapshot(tracker, changed_history, points, *factory, config), callbacks,
      telemetry);
  Check(appearance_checked.tracking.pose_valid &&
            appearance_checked.tracking.work.orb_anchor_changes > 0 &&
            appearance_checked.tracking.work.orb_geometry_retained > 0,
        "geometrically consistent observations must survive an appearance change");
  const StereoImages blank{cv::Mat::zeros(images.left.size(), CV_8U),
                           cv::Mat::zeros(images.right.size(), CV_8U)};
  const auto recovered = tracker.Process(
      {1, reader.timestamps()[1], images, blank},
      Snapshot(tracker, history, points, *factory, config), callbacks, telemetry);
  Check(recovered.tracking.pose_valid && !recovered.tracking.relocalized &&
            recovered.tracking.frame.observations.size() >= 30,
        "stereo must recover mapped observations when temporal flow has no image support");
  auto failed =
      tracker.Process({1, reader.timestamps()[1], blank, images},
                      Snapshot(tracker, history, points, *factory, config),
                      callbacks, telemetry);
  Check(failed.failure == FrameTrackingFailure::kTrackingAndRecovery &&
            failed.tracking.state == TrackingState::kLost &&
            failed.tracking.map_version == 1 && failed.tracking.source_token &&
            failed.tracking.source_token->reference_frame == 0 &&
            !failed.tracking.pose_valid &&
            failed.error == "Tracking and relocalization failed at frame 1",
        "failed tracking must return typed Lost result");
  bool rejected = false;
  try {
    tracker.Process({1, reader.timestamps()[1], images, images},
                    Snapshot(tracker, history, points, *factory, config), {},
                    telemetry);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected, "noninitial tracking requires prepare callback");
  rejected = false;
  try {
    FrameTracker invalid(
        reader.camera(), config, nullptr,
        mode == StereoImageMode::kRawModel ? nullptr : reader.model(), factory);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected, "tracker accepted inconsistent mode/context");
}
// Cache the full pre-BA frame, then prune observations as BA does. The index
// must see the pruned frame, while anchor matching retains the earlier patches.
void PhaseBehavior(const std::filesystem::path& root) {
  EurocReader reader(root);
  StereoConfig config;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  auto noise = std::make_shared<const ObservationNoise>(config.pixel_noise,
                                                        "rectified_pixel");
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 9, noise);
  ObservationPublisher publisher(9, geometry, noise);
  FrameTracker before(reader.camera(), config, nullptr, nullptr, factory);
  FrameTracker after(reader.camera(), config, nullptr, nullptr, factory);
  FrontendTelemetry telemetry(root, false);
  const auto images = reader.Read(0);
  StereoFrame full;
  full.timestamp = reader.timestamps()[0];
  full.keyframe = true;
  std::vector<Landmark> points;
  keyframe_test::InitializeFromSeeds(
      reader.camera(), factory, before.frontend(), images, full, points, 600);
  publisher.Stamp(full, .01, .01);
  Check(full.observations.size() > 120, "phase fixture support");
  before.RememberTrackingCaches(images, full, telemetry);
  Check(before.relocalizer().ExportEntries().empty(),
        "pre-BA cache phase must not index observations");
  auto pruned = full;
  pruned.observations.resize(80);
  before.RememberRelocalizer(images, pruned, telemetry);
  const auto indexed = before.relocalizer().ExportEntries();
  Check(
      indexed.size() == 1 && indexed[0].point_ids.size() >= 30 &&
          std::all_of(indexed[0].point_ids.begin(), indexed[0].point_ids.end(),
                      [](int id) { return id < 80; }),
      "post-BA index retained pruned observations");
  after.RememberTrackingCaches(images, pruned, telemetry);
  std::vector<StereoFrame> history{pruned, full};
  history[1].id = 1;
  history[1].timestamp += 50000000;
  publisher.Stamp(history[1], .01, .01);
  FrameTrackingCallbacks callbacks;
  callbacks.prepare = [&](StereoFrame& frame) {
    publisher.Stamp(frame, .01, .01);
  };
  cv::setRNGSeed(7);
  auto early =
      before.Process({2, full.timestamp + 100000000, images, images},
                     Snapshot(before, history, points, *factory, config),
                     callbacks, telemetry);
  cv::setRNGSeed(7);
  auto late = after.Process({2, full.timestamp + 100000000, images, images},
                            Snapshot(after, history, points, *factory, config),
                            callbacks, telemetry);
  Check(early.tracking.pose_valid && late.tracking.pose_valid,
        "phase comparison failed to track");
  int cached_after_pruning = 0;
  for (const auto& o : early.tracking.frame.observations) {
    if (o.point < 80) continue;
    const auto it = std::find_if(
        late.tracking.frame.observations.begin(),
        late.tracking.frame.observations.end(),
        [&](const Observation& other) { return other.point == o.point; });
    if (it != late.tracking.frame.observations.end() && o.weight != it->weight)
      ++cached_after_pruning;
  }
  Check(cached_after_pruning >= 10,
        "post-BA index phase overwrote pre-BA anchor cache");

  // Local-map additions get fresh groups after the last outer pose cohort.
  config.anchor_tracking = false;
  config.local_map_tracking = true;
  FrameTracker local(reader.camera(), config, nullptr, nullptr, factory);
  local.RememberTrackingCaches(images, full, telemetry);
  history[0] = full;
  history[1].observations.resize(80);
  publisher.Stamp(history[1], .01, .01);
  auto merged = local.Process(
      {2, full.timestamp + 500000000, images, images},
      Snapshot(local, history, points, *factory, config), callbacks, telemetry);
  Check(merged.tracking.pose_valid && merged.local_map_observations >= 10 &&
            merged.tracking.quality.final_observations >
                merged.tracking.quality.input_observations &&
            merged.tracking.quality.retained_input_observations <=
                merged.tracking.quality.input_observations &&
            merged.tracking.quality.inlier_ratio &&
            *merged.tracking.quality.inlier_ratio <= 1,
        "new local-map groups contaminated main pose cohort");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "root required");
    keyframe_test::Fixture(argv[1]);
    cv::setNumThreads(1);
    StereoSeedHost();
    LocalReseedBudget();
    StereoMotionEvidence();
    StableStereoEvidence();
    IndependentMotionSupport();
    RejectWeakForegroundRotation();
    RetainOnlyVerifiedLeftRays();
    InertialSeedsForFastMotion();
    TemporalMeasurementsMustBeDistinct();
    RecoverPendingPixels();
    RotationCompensatedRemeasurement();
    AppearanceRejectsDrift();
    for (auto mode :
         {StereoImageMode::kRawModel, StereoImageMode::kRectified}) {
      cv::setRNGSeed(7);
      Sequence(argv[1], mode);
    }
    PhaseBehavior(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
