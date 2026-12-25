#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>

#include "../src/frontend/seeded_flow.h"
#include "../src/frontend/temporal_corners.h"
#include "../src/frontend/vi_stereo_tracks.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/exposure_temporal_flow.h"
#include "tiger_vslam/feature_parallel.h"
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
void LargeMotionUsesRoundTripVerification(keyframe::FlowPass pass) {
  const auto a = Texture();
  cv::Mat b;
  const cv::Matx23d shift(1, 0, 54, 0, 1, 12);
  cv::warpAffine(a, b, shift, a.size());
  std::vector<cv::Point2f> before, seeds;
  for (const auto& obs : Features(a)) {
    const auto p = obs.pixel;
    if (p.x < 30 || p.x > 230 || p.y < 30 || p.y > 195) continue;
    before.push_back(p);
    seeds.push_back(p + cv::Point2f(53, 13));
  }
  const auto tracked = keyframe::MotionSeededFlow(
      a, b, before, seeds, .6, nullptr, nullptr, pass);
  size_t accurate = 0;
  for (size_t i = 0; i < before.size(); ++i) {
    if (tracked.valid[i] &&
        cv::norm(tracked.forward[i] - before[i] - cv::Point2f(54, 12)) < .6)
      ++accurate;
  }
  Check(accurate >= 30, "large motion must retain verified tracks");
  keyframe::TemporalPyramids pair;
  pair.Prepare(a, b);
  keyframe::TemporalFlowResult missed;
  missed.forward = before;
  missed.valid.resize(before.size());
  missed.valid[0] = 1;
  auto masked_seeds = seeds;
  masked_seeds[1] = {-1, -1};
  cv::Mat mask(b.size(), CV_8UC1, cv::Scalar(255));
  cv::circle(mask, seeds[2], 4, cv::Scalar(0), -1);
  keyframe::RetryProjectedFlow(pair, before, masked_seeds, mask, missed);
  Check(missed.valid[0] && missed.forward[0] == before[0] &&
            !missed.valid[1] && !missed.valid[2],
        "Local retry preserves accepted tracks and skips invalid or masked seeds");
  size_t restored = 0;
  for (size_t i = 3; i < before.size(); ++i)
    if (missed.valid[i] &&
        cv::norm(missed.forward[i] - before[i] - cv::Point2f(54, 12)) < .5)
      ++restored;
  Check(restored >= 20, "Local retry must measure the image residual at the seed");
  b.setTo(cv::Scalar(0));
  const auto occluded = keyframe::MotionSeededFlow(
      a, b, before, seeds, .6, nullptr, nullptr, pass);
  Check(std::count(occluded.valid.begin(), occluded.valid.end(), 1) == 0,
        "a motion prediction alone must never create a correspondence");
  keyframe::TemporalPyramids blank;
  blank.Prepare(a, b);
  auto failed = occluded;
  keyframe::RetryProjectedFlow(blank, before, seeds, mask, failed);
  Check(std::count(failed.valid.begin(), failed.valid.end(), 1) == 0,
        "Local retry cannot create a correspondence through occlusion");
}

void ReusePyramidsAcrossFrames() {
  using namespace keyframe;
  const auto a = Texture();
  const auto b = a.clone();
  const auto c = a.clone();
  TemporalPyramids pyramids;
  pyramids.Prepare(a, b);
  const auto retained = pyramids.current.front();
  pyramids.Prepare(b, c);
  Check(pyramids.previous.front().data == retained.data,
        "repeatedly rebuilding the same source image");
  const auto source = pyramids.previous.front();
  pyramids.Prepare(b, a);
  Check(pyramids.previous.front().data == source.data && pyramids.Matches(a),
        "recovery should reuse the middle image when trying another host");
  cv::Mat alternate = a.clone();
  alternate.setTo(cv::Scalar(12));
  pyramids.Prepare(alternate, c);
  Check(cv::norm(pyramids.previous.front(), alternate) == 0.,
        "bridge must use its own source image");
  const auto before = Features(a);
  FeatureParallelExecutor pool(4);
  StereoFrontend camera(Camera{}, false, &pool);
  auto expected = StereoFrontend(Camera{}).Track(a, b, before);
  auto actual = camera.Track(a, b, before, 1., {}, nullptr, &pyramids);
  Check(!expected.empty() && actual.size() == expected.size(), "track count changed");
  for (size_t k = 0; k < expected.size(); ++k)
    Check(actual[k].pixel == expected[k].pixel && actual[k].point == expected[k].point,
          "parallel flow changed feature order or subpixel measurement");
  StereoTemporalCycle old_cycle(a, b, before);
  StereoTemporalCycle reused(a, b, before, false, 1., &pyramids);
  Check(old_cycle.statistics().right_tracks_valid == reused.statistics().right_tracks_valid,
        "sharing right-image pyramids changed cycle validation");
}
void DeferredCornerMask() {
  const auto texture = Texture();
  cv::Mat grid = cv::Mat::zeros(texture.size(), CV_8U);
  for (int i = 6; i + 6 < grid.rows; i += 12)
    for (int j = 6; j + 6 < grid.cols; j += 12)
      cv::rectangle(grid, {j, i, 5, 5}, 255, -1);
  cv::Mat low = texture / 12;
  texture.colRange(0, 80).copyTo(low.colRange(0, 80));
  cv::Mat flat(texture.size(), CV_8U, cv::Scalar(100));
  for (const auto& image : {texture, grid, low, flat}) {
    const keyframe::TemporalCorners response(image);
    for (int x : {0, 90, 200, texture.cols}) {
      cv::Mat mask(image.size(), CV_8U, cv::Scalar(255));
      if (x) mask.colRange(0, x).setTo(0);
      cv::circle(mask, {173, 120}, 17, 0, -1);
      for (const double quality : {.01, .0025, .0008}) {
        for (int limit : {7, 320, 2304}) {
          std::vector<cv::Point2f> reference;
          cv::goodFeaturesToTrack(image, reference, limit, quality, 8, mask);
          Check(reference == response.Select(mask, limit, quality),
                "late exclusion mask changed candidate order or quality cutoff");
        }
      }
    }
  }
}

void SharedCandidatePyramids(int threads, bool raw = false) {
  using namespace keyframe;
  const cv::Mat old = Texture();
  cv::Mat current;
  const cv::Mat warp = (cv::Mat_<double>(2, 3) << 1, 0, 2.25, 0, 1, -.25);
  cv::warpAffine(old, current, warp, old.size());
  auto before = Features(old);
  if (raw) current.convertTo(current, CV_8U, 1.4);
  before.resize(raw ? 90 : 20);
  FeatureParallelExecutor executor(threads);
  const auto model = raw ? std::make_shared<StereoModelContext>(
      Camera{300, 300, 160, 120, .1}, 320, 240) : nullptr;
  StereoFrontend reference(Camera{}, false, nullptr, model);
  StereoFrontend shared(Camera{}, false, &executor, model);
  reference.RefillTemporalCandidates(old, before, raw ? 200 : 80);
  const TemporalCorners prepared(old);
  shared.RefillTemporalCandidates(old, before, raw ? 200 : 80, &prepared);
  std::vector<cv::Point2f> predictions;
  for (const auto& obs : before)
    predictions.push_back(obs.pixel + cv::Point2f(2, 0));
  TemporalFlowResult flow;
  TemporalPyramids pair;
  const auto mapped = reference.Track(old, current, before, 1., predictions);
  const auto actual = shared.Track(old, current, before, 1., predictions, &flow, &pair);
  if (raw) {
    const auto deferred = RawCandidateFlow(old, current, shared.monoCandidates(),
                                           pair, &executor);
    Check(deferred.valid == flow.valid && deferred.forward == flow.forward,
          "Deferred candidate LK must preserve the exposure vote and all pixels");
  }
  Check(!flow.valid.empty() && !mapped.empty() && actual.size() == mapped.size(),
        "Missing candidate or mapped flow");
  for (size_t i = 0; i < actual.size(); ++i)
    Check(mapped[i].point == actual[i].point && mapped[i].pixel == actual[i].pixel,
          "Shared LK changed mapped pixels");
  reference.TrackMonoCandidates({old, {}}, {current, {}}, mapped);
  shared.TrackMonoCandidates({old, {}}, {current, {}}, actual, nullptr, nullptr,
                             kDefaultTemporalOrbHamming, &flow);
  const auto& expected = reference.monoCandidates();
  const auto& kept = shared.monoCandidates();
  Check(!expected.empty() && expected.size() == kept.size(),
        "Shared LK changed candidate count");
  for (size_t i = 0; i < kept.size(); ++i)
    Check(expected[i].track == kept[i].track && expected[i].pixel == kept[i].pixel,
          "Shared LK changed candidate ids or pixels");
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
void SeededFlowKeepsPointOrder() {
  const auto first = Texture();
  cv::Mat second;
  const cv::Mat shift = (cv::Mat_<double>(2, 3) << 1., 0., 3.5, 0., 1., -2.);
  cv::warpAffine(first, second, shift, first.size());
  std::vector<cv::Mat> a, b;
  cv::buildOpticalFlowPyramid(first, a, {21, 21}, 3);
  cv::buildOpticalFlowPyramid(second, b, {21, 21}, 3);
  std::vector<cv::Point2f> before, seed;
  for (const auto& f : Features(first)) {
    before.push_back(f.pixel);
    seed.push_back(f.pixel + cv::Point2f(3.f, -2.f));
  }
  before.emplace_back(-80, -70);
  seed.emplace_back(-75, -70);
  Check(before.size() > 80, "Insufficient parallel flow test data");
  auto expected = seed;
  std::vector<unsigned char> valid;
  const cv::TermCriteria criteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
                                  40, .001);
  cv::calcOpticalFlowPyrLK(a, b, before, expected, valid, cv::noArray(), {21, 21},
                           3, criteria, cv::OPTFLOW_USE_INITIAL_FLOW);
  keyframe::FeatureParallelExecutor workers(3);
  for (auto* pool : std::vector<keyframe::FeatureParallelExecutor*>{nullptr, &workers}) {
    auto result = seed;
    const auto status = keyframe::SeededFlow(a, b, before, result, pool);
    Check(status == valid && result.size() == expected.size(),
          "Parallel seeded flow changed the status mask");
    for (size_t i = 0; i < valid.size(); ++i)
      if (valid[i]) Check(cv::norm(result[i] - expected[i]) < 1.e-5,
                          "Parallel seeded flow reordered tracks or ignored predictions");
  }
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
    SeededFlowKeepsPointOrder();
    LargeMotionUsesRoundTripVerification(keyframe::FlowPass::kTracking);
    LargeMotionUsesRoundTripVerification(keyframe::FlowPass::kRecovery);
    ReusePyramidsAcrossFrames();
    DeferredCornerMask();
    SharedCandidatePyramids(1);
    SharedCandidatePyramids(3);
    SharedCandidatePyramids(4, true);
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
