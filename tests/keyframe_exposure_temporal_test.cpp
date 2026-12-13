#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/stereo_model_context.h"
#include "tiger_vslam/stereo_temporal_cycle.h"

namespace {
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
cv::Mat Texture() {
  cv::Mat image = cv::Mat::zeros(240, 320, CV_8UC1);
  cv::RNG random(42);
  for (int i = 0; i < 400; ++i) {
    const int x = random.uniform(10, 310), y = random.uniform(10, 230);
    cv::circle(image, {x, y}, random.uniform(1, 5),
               cv::Scalar(random.uniform(50, 120)), -1);
  }
  cv::GaussianBlur(image, image, {5, 5}, .8);
  return image;
}
std::vector<keyframe::Observation> Features(const cv::Mat& image) {
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(image, corners, 150, .01, 10);
  std::vector<keyframe::Observation> result;
  for (size_t i = 0; i < corners.size(); ++i)
    if (corners[i].x >= 15 && corners[i].x < image.cols - 15 &&
        corners[i].y >= 15 && corners[i].y < image.rows - 15)
      result.push_back(
          {static_cast<int>(i), corners[i], corners[i].x, corners[i].y});
  return result;
}
void Gain(double gain) {
  const cv::Mat old = Texture();
  cv::Mat shifted, changed;
  const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, 2.25, 0, 1, -.25);
  cv::warpAffine(old, shifted, warp, old.size());
  shifted.convertTo(changed, CV_8U, gain);
  const auto before = Features(old);
  const keyframe::StereoFrontend frontend(
      keyframe::Camera{}, false, nullptr,
      std::make_shared<keyframe::StereoModelContext>(
          keyframe::Camera{300, 300, 160, 120, .1}, 320, 240));
  const auto after = frontend.Track(old, changed, before);
  int correct = 0;
  for (const auto& obs : after) {
    const auto& previous = *std::find_if(
        before.begin(), before.end(),
        [&](const auto& item) { return item.point == obs.point; });
    if (cv::norm(obs.pixel - previous.pixel - cv::Point2f(2.25f, -.25f)) < .6)
      ++correct;
  }
  std::cerr << "gain=" << gain << " inputs=" << before.size()
            << " tracks=" << after.size() << " correct=" << correct << '\n';
  Check(correct >= static_cast<int>(before.size() * .90),
        "Temporal frontend must retain accurate tracks across exposure gain");
  keyframe::StereoTemporalCycle cycle(old, changed, before, true);
  std::vector<keyframe::Observation> matched;
  for (const auto& obs : before) {
    auto current = obs;
    current.pixel += cv::Point2f(2.25f, -.25f);
    current.right += 2.25f;
    current.right_y -= .25f;
    matched.push_back(current);
  }
  cycle.Filter(matched);
  Check(matched.size() >= before.size() * .85,
        "Right temporal gate must retain consistent exposure-changed tracks");
}
void StableAndInvalidInputs() {
  const auto old = Texture();
  cv::Mat current;
  const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, 2.25, 0, 1, -.25);
  cv::warpAffine(old, current, warp, old.size());
  const auto features = Features(old);
  std::vector<cv::Point2f> before, forward, reverse;
  for (const auto& feature : features) before.push_back(feature.pixel);
  std::vector<unsigned char> status, backward;
  std::vector<float> errors;
  const cv::TermCriteria criteria(
      cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 40, .001);
  cv::calcOpticalFlowPyrLK(old, current, before, forward, status, errors,
                           {21, 21}, 3, criteria);
  cv::calcOpticalFlowPyrLK(current, old, forward, reverse, backward, errors,
                           {21, 21}, 3, criteria);
  const auto result =
      keyframe::ExposureTemporalFlow(old, current, before, false);
  for (size_t i = 0; i < before.size(); ++i) {
    const auto& p = forward[i];
    const bool valid = status[i] && backward[i] && std::isfinite(p.x) &&
                       std::isfinite(p.y) && p.x >= 10 && p.y >= 10 &&
                       p.x < old.cols - 10 && p.y < old.rows - 10 &&
                       cv::norm(before[i] - reverse[i]) < .6;
    Check(result.valid[i] == valid && result.forward[i] == forward[i],
          "Unchanged brightness must retain exact raw flow");
  }
  bool threw = false;
  try {
    keyframe::ExposureTemporalFlow(old, cv::Mat(), before, false);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "Invalid images must be rejected");
  for (double gain : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                      std::numeric_limits<double>::quiet_NaN()}) {
    threw = false;
    try {
      keyframe::ExposureTemporalFlow(old, current, before, false, gain);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Check(threw, "Malformed exposure ratio must be rejected");
  }
  auto invalid = before;
  invalid.front().x = std::numeric_limits<float>::quiet_NaN();
  threw = false;
  try {
    keyframe::ExposureTemporalFlow(old, current, invalid, false);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "Nonfinite points must be rejected");
}
void OcclusionDoesNotCreateMatches() {
  const auto old = Texture();
  cv::Mat current;
  old.convertTo(current, CV_8U, .5);
  cv::rectangle(current, cv::Rect(55, 55, 120, 120), cv::Scalar(0), -1);
  const auto before = Features(old);
  const keyframe::StereoFrontend frontend(
      keyframe::Camera{}, false, nullptr,
      std::make_shared<keyframe::StereoModelContext>(
          keyframe::Camera{300, 300, 160, 120, .1}, 320, 240));
  const auto after = frontend.Track(old, current, before, 2.0);
  for (const auto& observation : after) {
    const auto it = std::find_if(
        before.begin(), before.end(),
        [&](const auto& item) { return item.point == observation.point; });
    Check(!(it->pixel.x >= 80 && it->pixel.x < 150 && it->pixel.y >= 80 &&
            it->pixel.y < 150),
          "Occluded features must not become matches under gain compensation");
  }
}
void PredictedPatchUsesLocalBrightness() {
  const auto before = Texture();
  cv::Mat moved, current;
  const cv::Point2f shift(5.25f, -2.25f);
  const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, shift.x, 0, 1, shift.y);
  cv::warpAffine(before, moved, warp, before.size());
  moved.convertTo(current, CV_8U, .6, 38);
  int recovered = 0;
  for (const auto& feature : Features(before)) {
    auto predicted = feature.pixel + shift + cv::Point2f(1, -1);
    if (keyframe::RefinePhotometricPatch(before, current, feature.pixel,
                                        predicted, 3) &&
        cv::norm(predicted - feature.pixel - shift) < .5)
      ++recovered;
  }
  Check(recovered > 50, "Projected patches must recover subpixel motion with local gain and bias");
  const cv::Mat flat(before.size(), CV_8U, cv::Scalar(50));
  cv::Point2f prediction(100, 100);
  Check(!keyframe::RefinePhotometricPatch(flat, current, prediction, prediction, 3),
        "An untextured reference patch must not become a new observation");
}
void RecoveredRightTrackFailureIsMonocular() {
  const auto previous = Texture();
  const auto current = cv::Mat::zeros(previous.size(), CV_8UC1);
  const std::vector<keyframe::Observation> before{{3, {100, 100}, 95, 98}};
  keyframe::StereoTemporalCycle cycle(previous, current, before, true);
  auto recovered = before;
  cycle.FilterRecovered(recovered);
  Check(recovered.size() == 1 && recovered[0].right == -1 &&
            recovered[0].right_y == -1,
        "recovered old point must survive invalid right flow as mono");
  auto normal = before;
  cycle.Filter(normal);
  Check(normal.empty(), "ordinary raw cycle still rejects invalid right flow");
}

}  // namespace
int main() {
  try {
    RecoveredRightTrackFailureIsMonocular();
    Gain(.5);
    Gain(2.0);
    StableAndInvalidInputs();
    OcclusionDoesNotCreateMatches();
    PredictedPatchUsesLocalBrightness();
    std::cout << "Exposure temporal checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
