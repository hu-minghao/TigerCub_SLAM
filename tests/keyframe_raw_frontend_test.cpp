#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <vector>

#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/stereo_keyframe.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_patch_geometry.h"
#include "tiger_vslam/stereo_photometric.h"
#include "tiger_vslam/stereo_triangulation.h"

namespace {
using keyframe::Camera;
using keyframe::Landmark;
using keyframe::Observation;
using keyframe::StereoFrame;
using keyframe::StereoFrontend;
using keyframe::StereoImages;
using keyframe::StereoKeyframeInserter;
using keyframe::Vector3;

void Check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void ModelGeometry() {
  using namespace keyframe;
  for (auto type : {CameraProjection::kPinhole, CameraProjection::kRadTan,
                    CameraProjection::kKannalaBrandt4}) {
    CameraCalibration calibration{
        type,
        640,
        480,
        {350, 350, 320, 240},
        type == CameraProjection::kPinhole
            ? std::vector<double>{}
            : std::vector<double>{.01, -.001, .0002, -.0001}};
    Eigen::Matrix4d left = Eigen::Matrix4d::Identity(), right = left;
    right(0, 3) = .1;
    right(1, 3) = .05;
    auto context = std::make_shared<StereoModelContext>(
        calibration, calibration, left, right);
    Vector3 truth(.2, .1, 2.0);
    Eigen::Vector2d l, r;
    Check(context->rig().ProjectLeft(truth, l) &&
              context->rig().ProjectRight(truth, r),
          "fixture projection failed");
    Observation obs{0,
                    {static_cast<float>(l.x()), static_cast<float>(l.y())},
                    static_cast<float>(r.x()),
                    static_cast<float>(r.y())};
    Check(std::abs(l.y() - r.y()) > 1, "fixture needs vertical disparity");
    Check(StereoKeyframeInserter(context->nominalCamera(), context)
                  .CountNear({obs}) == 1,
          "model physical range must count as near");
    cv::Mat image(480, 640, CV_8U), target;
    cv::RNG rng(128);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(image, image, {3, 3}, .7);
    const cv::Mat warp =
        (cv::Mat_<double>(2, 3) << 1, 0, r.x() - l.x(), 0, 1, r.y() - l.y());
    cv::warpAffine(image, target, warp, image.size());
    cv::Point2f refined(static_cast<float>(r.x() + .25),
                        static_cast<float>(r.y() - .25));
    Check(StereoPhotometricRefiner().Refine({image, target}, obs.pixel, refined,
                                            true) &&
              cv::norm(refined - cv::Point2f(r.x(), r.y())) < .3,
          "nonhorizontal photometric refinement failed");
    std::vector<Observation> matches{obs};
    StereoFrontend(Camera{}, false, nullptr, context)
        .MatchStereo({image, target}, matches);
    Check(matches[0].right >= 0 && std::abs(matches[0].right_y - r.y()) < .5,
          "nonhorizontal model matching failed");
    Vector3 recovered;
    Check(context->rig().Triangulate({matches[0].pixel.x, matches[0].pixel.y},
                                     {matches[0].right, matches[0].right_y}, .3,
                                     65, recovered) &&
              (recovered - truth).norm() < .1,
          "metric triangulation failed");
  }
}

void ModelFeatureAddition() {
  using namespace keyframe;
  for (auto type : {CameraProjection::kPinhole, CameraProjection::kRadTan,
                    CameraProjection::kKannalaBrandt4}) {
    CameraCalibration calibration{
        type,
        640,
        480,
        {350, 350, 320, 240},
        type == CameraProjection::kPinhole
            ? std::vector<double>{}
            : std::vector<double>{.01, -.001, .0002, -.0001}};
    Eigen::Matrix4d left_pose = Eigen::Matrix4d::Identity(),
                    right_pose = left_pose;
    right_pose(0, 3) = .1;
    right_pose(1, 3) = .05;
    auto context = std::make_shared<StereoModelContext>(
        calibration, calibration, left_pose, right_pose);
    StereoImages images{cv::Mat::zeros(480, 640, CV_8U),
                        cv::Mat::zeros(480, 640, CV_8U)};
    cv::RNG rng(713);
    for (int y = -2; y <= 2; ++y)
      for (int x = -3; x <= 3; ++x) {
        Vector3 point(.35 * x, .35 * y, 2.5);
        Eigen::Vector2d left, right;
        Check(context->rig().ProjectLeft(point, left) &&
                  context->rig().ProjectRight(point, right),
              "patch projection failed");
        cv::Mat patch(17, 17, CV_8U);
        rng.fill(patch, cv::RNG::UNIFORM, 25, 230);
        cv::GaussianBlur(patch, patch, {3, 3}, .6);
        const cv::Point lp(cvRound(left.x()), cvRound(left.y()));
        const cv::Point rp(cvRound(right.x()), cvRound(right.y()));
        patch.copyTo(images.left(cv::Rect(lp.x - 8, lp.y - 8, 17, 17)));
        patch.copyTo(images.right(cv::Rect(rp.x - 8, rp.y - 8, 17, 17)));
      }
    StereoFrame frame;
    const auto seeds =
        StereoFrontend(Camera{}, type == CameraProjection::kPinhole, nullptr,
                       context)
            .PrepareSeeds(images, frame, 150);
    Check(
        seeds.size() >= 15 && frame.observations.empty(),
        "raw stereo seed preparation lost synthetic patches or changed frame");
    size_t correct = 0;
    for (const auto& seed : seeds) {
      const auto& observation = seed.measurement;
      Check(observation.point == -1 && !observation.binding &&
                std::abs(observation.pixel.y - observation.right_y) > 1,
            "seed must remain local and retain nonhorizontal correspondence");
      if (std::abs(seed.position.z() - 2.5) < .6) ++correct;
    }
    Check(correct * 5 >= seeds.size() * 4,
          "prepared seeds must recover metric scene scale");
  }
}

void ContextOverridesInvalidNominal() {
  using namespace keyframe;
  CameraCalibration c{
      CameraProjection::kPinhole, 640, 480, {350, 350, 320, 240}, {}};
  Eigen::Matrix4d a = Eigen::Matrix4d::Identity(), b = a;
  b(0, 3) = .1;
  b(1, 3) = .05;
  auto context = std::make_shared<StereoModelContext>(c, c, a, b);
  Eigen::Vector2d l, r;
  Check(context->rig().ProjectLeft(Vector3(.1, .1, 2), l) &&
            context->rig().ProjectRight(Vector3(.1, .1, 2), r),
        "fixture projection failed");
  Observation o{0,
                {static_cast<float>(l.x()), static_cast<float>(l.y())},
                static_cast<float>(r.x()),
                static_cast<float>(r.y())};
  Check(StereoKeyframeInserter(Camera{}, context).CountNear({o}) == 1,
        "valid rig must override invalid nominal camera");
}
void WeakFrameFindsStereoSeedsOutsideBrightRegion() {
  using namespace keyframe;
  const Camera camera{300, 300, 160, 120, .1};
  const auto model = std::make_shared<StereoModelContext>(camera, 320, 240);
  cv::Mat left(240, 320, CV_8U, cv::Scalar(87));
  cv::RNG random(114);
  for (int y = 42; y <= 194; y += 25)
    for (int x = 120; x <= 278; x += 25) {
      cv::Mat patch(15, 15, CV_8U);
      random.fill(patch, cv::RNG::UNIFORM, 82, 94);
      patch.copyTo(left(cv::Rect(x - 7, y - 7, 15, 15)));
    }
  cv::Mat bright(35, 35, CV_8U);
  random.fill(bright, cv::RNG::UNIFORM, 20, 240);
  bright.copyTo(left(cv::Rect(42, 96, 35, 35)));
  cv::Mat right;
  const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, -12, 0, 1, 0);
  cv::warpAffine(left, right, warp, left.size());
  StereoFrame weak;
  weak.id = 1;
  const auto seeds = StereoFrontend(camera, false, nullptr, model)
                         .PrepareSeeds({left, right}, weak, 150);
  // Compare the returned prefix with eager weak-area detection and matching.
  FeatureParallelExecutor pool(4);
  for (int target : {2, 150}) {
    auto corners = DetectStereoSeedCorners(left, weak, target, {});
    AppendContrastCorners(left, weak, 2 * target, corners);
    cv::cornerSubPix(left, corners, {4, 4}, {-1, -1},
                     {cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                      40, .001});
    std::vector<Observation> eager;
    for (const auto& corner : corners) eager.push_back({-1, corner});
    const StereoFrontend frontend(camera, false, &pool, model);
    frontend.MatchStereo({left, right}, eager);
    eager.erase(std::remove_if(eager.begin(), eager.end(),
                               [](const Observation& o) { return o.right < 0; }),
                eager.end());
    eager.resize(std::min(eager.size(), static_cast<size_t>(target)));
    const auto batched = frontend.PrepareSeeds({left, right}, weak, target);
    Check(batched.size() == eager.size(), "raw seed batching changed support");
    for (size_t i = 0; i < eager.size(); ++i)
      Check(batched[i].measurement.pixel == eager[i].pixel &&
                batched[i].measurement.right == eager[i].right &&
                batched[i].measurement.right_y == eager[i].right_y,
            "raw seed batching changed the eager acceptance prefix");
  }
  size_t dark_support = 0;
  for (const auto& seed : seeds)
    if (seed.measurement.pixel.x > 110 &&
        std::abs(seed.position.z() - 2.5) < .2)
      ++dark_support;
  Check(dark_support >= 12,
        "weak stereo frames need geometrically verified seeds in dark areas");

  StereoFrontend monocular(camera, false, nullptr, model);
  monocular.RefillMonoCandidates(left, {}, 150);
  const auto& tracked = monocular.monoCandidates();
  Check(std::count_if(tracked.begin(), tracked.end(), [](const auto& candidate) {
          return candidate.pixel.x > 110;
        }) >= 20,
        "weak monocular frames need temporal corner candidates in dark areas");
}
void InvalidLeftPixelsAreExcluded() {
  using namespace keyframe;
  CameraCalibration c{CameraProjection::kRadTan,
                      640,
                      480,
                      {100, 100, 320, 240},
                      {-.1, 0, 0, 0}};
  Eigen::Matrix4d a = Eigen::Matrix4d::Identity(), b = a;
  b(0, 3) = .1;
  b(1, 3) = .05;
  auto context = std::make_shared<StereoModelContext>(c, c, a, b);
  Vector3 invalid_ray;
  Check(!context->rig().UnprojectLeft({20, 20}, invalid_ray),
        "fixture must contain a model-invalid left pixel");
  cv::Mat left(480, 640, CV_8U), right;
  cv::RNG rng(71);
  rng.fill(left, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(left, left, {3, 3}, .7);
  const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, -5, 0, 1, -2.5);
  cv::warpAffine(left, right, warp, left.size());
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<Observation> observations{{10, {nan, 240}, 315, 237.5},
                                        {11, {20, 20}, 15, 17.5},
                                        {12, {320, 240}, 315, 237.5}};
  StereoFrontend(context->nominalCamera(), false, nullptr, context)
      .MatchStereo({left, right}, observations);
  Check(observations.size() == 3 && observations[0].point == 10 &&
            observations[1].point == 11 && observations[2].point == 12,
        "invalid pixels must retain IDs");
  Check(observations[0].right < 0 && observations[0].right_y < 0 &&
            observations[1].right < 0 && observations[1].right_y < 0 &&
            observations[2].right >= 0,
        "invalid left pixels must be excluded without losing valid matches");
}

void RearBearingGeometry() {
  using namespace keyframe;
  CameraCalibration c{CameraProjection::kKannalaBrandt4,
                      640,
                      480,
                      {100, 100, 320, 240},
                      {0, 0, 0, 0}};
  Eigen::Matrix4d a = Eigen::Matrix4d::Identity(), b = a;
  b.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(.01, Vector3::UnitY()).toRotationMatrix();
  b(0, 3) = .1;
  b(1, 3) = .04;
  auto context = std::make_shared<StereoModelContext>(c, c, a, b);
  const Vector3 point(2, .1, -.2);
  Eigen::Vector2d left, right, warped;
  Check(context->rig().ProjectLeft(point, left) &&
            context->rig().ProjectRight(point, right),
        "rear pixel projection");
  Check(WarpHostPixel(*context, CameraPose{}, point, left, warped) &&
            (warped - left).norm() < 1e-8,
        "raw anchor tangent plane must accept rear bearings");
  cv::Mat image(480, 640, CV_8U), target;
  cv::RNG rng(840);
  rng.fill(image, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(image, image, {3, 3}, .7);
  cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, right.x() - left.x(), 0, 1,
                  right.y() - left.y());
  cv::warpAffine(image, target, warp, image.size());
  std::vector<Observation> obs{
      {0,
       {static_cast<float>(left.x()), static_cast<float>(left.y())},
       static_cast<float>(right.x()),
       static_cast<float>(right.y())}};
  StereoFrontend(Camera{}, false, nullptr, context)
      .MatchStereo({image, target}, obs);
  Check(obs[0].right >= 0 &&
            StereoKeyframeInserter(Camera{}, context).CountNear(obs) == 1,
        "rear ray raw matching/range must not use positive z gate");
}

void MaskFiltersTrackedAndSeedPixels() {
  using namespace keyframe;
  CameraCalibration calibration{CameraProjection::kPinhole,
                                640,
                                480,
                                {350, 350, 320, 240},
                                {}};
  Eigen::Matrix4d left = Eigen::Matrix4d::Identity(), right = left;
  right(0, 3) = .1;
  auto context = std::make_shared<StereoModelContext>(
      calibration, calibration, left, right);
  cv::Mat image(480, 640, CV_8U), target;
  for (int y = 0; y < image.rows; ++y)
    for (int x = 0; x < image.cols; ++x)
      image.at<unsigned char>(y, x) = cv::saturate_cast<unsigned char>(
          128 + 70 * std::sin(x * .35) + 60 * std::cos(y * .27));
  target = image.clone();
  std::vector<Observation> features;
  for (int i = 0; i < 40; ++i)
    features.push_back(
        {i, {static_cast<float>(70 + 14 * (i % 25)),
             static_cast<float>(100 + 12 * (i / 25))}});
  const auto frontend = RawStereoFrontend(context, false, nullptr);
  const auto all =
      frontend.Track(image, target, features, 1., {}, nullptr);
  Check(all.size() == features.size(),
        "unmasked raw tracking must keep valid tracks");
  cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
  cv::rectangle(mask, cv::Rect(60, 80, 200, 100), cv::Scalar(255),
                cv::FILLED);
  const auto masked =
      frontend.Track(image, target, features, 1., {}, nullptr, mask);
  Check(!masked.empty() && masked.size() < all.size(),
        "mask must drop tracks leaving the valid area");
  for (const auto& observation : masked)
    Check(mask.at<unsigned char>(cvRound(observation.pixel.y),
                                 cvRound(observation.pixel.x)) != 0,
          "tracked pixel outside the camera mask");
  StereoFrame frame;
  const cv::Mat zero_mask = cv::Mat::zeros(image.size(), CV_8UC1);
  Check(DetectStereoSeedCorners(image, frame, 60, {}, &zero_mask).empty(),
        "seed detection must respect an all-zero camera mask");
  const cv::Mat open_mask(image.size(), CV_8UC1, cv::Scalar(255));
  Check(!DetectStereoSeedCorners(image, frame, 60, {}, &open_mask).empty(),
        "seed detection must work with an all-valid mask");
}

}  // namespace
int main() {
  try {
    RearBearingGeometry();
    ModelGeometry();
    ModelFeatureAddition();
    WeakFrameFindsStereoSeedsOutsideBrightRegion();
    ContextOverridesInvalidNominal();
    InvalidLeftPixelsAreExcluded();
    MaskFiltersTrackedAndSeedPixels();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
