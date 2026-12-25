#include "stereo_vi_seed.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <set>

namespace keyframe {
namespace {
double Median(std::vector<double>& values) {
  auto mid = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), mid, values.end());
  return *mid;
}
}  // namespace

StereoPitch EstimateStereoPitch(const Camera& camera, const StereoImages& images) {
  StereoPitch result;
  const auto& left = images.left;
  const auto& right = images.right;
  std::vector<cv::Point2f> p, q;
  cv::goodFeaturesToTrack(left, p, 700, .003, 8, cv::noArray(), 5);
  if (p.size() < 60) return result;
  std::vector<uchar> forward, reverse;
  std::vector<float> error;
  const cv::TermCriteria term(cv::TermCriteria::EPS | cv::TermCriteria::COUNT,
                              30, .01);
  // No epipolar gate in this diagnostic search. A large common vertical
  // error can leave the normal stereo initializer with no matches at all.
  cv::calcOpticalFlowPyrLK(left, right, p, q, forward, error, {19, 19}, 3, term);
  auto back = p;
  cv::calcOpticalFlowPyrLK(right, left, q, back, reverse, cv::noArray(),
                           {15, 15}, 2, term, cv::OPTFLOW_USE_INITIAL_FLOW);
  std::vector<double> angles;
  std::vector<std::pair<double, double>> check;
  std::set<int> cells[2];
  for (size_t i = 0; i < p.size(); ++i) {
    const auto d = p[i] - q[i];
    if (!forward[i] || !reverse[i] || error[i] > 18 ||
        cv::norm(back[i] - p[i]) > .5 || d.x < 1 || d.x > 130 ||
        std::abs(d.y) > 5 || q[i].x < 10 || q[i].y < 10 ||
        q[i].x >= right.cols - 10 || q[i].y >= right.rows - 10)
      continue;
    // Split by spatial tile. Neighbouring corners on one moving object
    // cannot certify a global change in calibration.
    const int x = int(6 * p[i].x / left.cols);
    const int y = int(4 * p[i].y / left.rows);
    const int test = (x + y) % 2;
    cells[test].insert(y * 6 + x);
    const double a = (p[i].y - camera.cy) / camera.fy;
    const double b = (q[i].y - camera.cy) / camera.fy;
    if (test)
      check.emplace_back(a, b);
    else
      angles.push_back(std::atan(b) - std::atan(a));
  }
  result.fit = angles.size();
  result.check = check.size();
  if (angles.size() < 30 || check.size() < 30 || cells[0].size() < 4 ||
      cells[1].size() < 4)
    return result;
  result.radians = Median(angles);
  std::vector<double> before, after;
  size_t supported = 0;
  for (const auto& [a, b] : check) {
    const double corrected = std::tan(std::atan(b) - result.radians);
    before.push_back(camera.fy * std::abs(a - b));
    after.push_back(camera.fy * std::abs(a - corrected));
    if (after.back() < .8) ++supported;
  }
  result.before_px = Median(before);
  result.after_px = Median(after);
  result.accepted = std::abs(result.radians) <= .02 &&
                    result.before_px >= .65 && result.after_px < .35 &&
                    result.after_px < .4 * result.before_px &&
                    supported >= .75 * check.size();
  return result;
}
}  // namespace keyframe
