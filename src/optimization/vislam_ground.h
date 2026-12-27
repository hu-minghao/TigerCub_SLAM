#ifndef TIGER_VSLAM_VISLAM_GROUND_H_
#define TIGER_VSLAM_VISLAM_GROUND_H_

#include <algorithm>
#include <cmath>
#include <deque>
#include <optional>
#include <utility>
#include <vector>
#include <ceres/rotation.h>

#include "tiger_vslam/inertial_batch.h"

namespace keyframe::inertial {
inline constexpr double kRoadAgreement = .045;

// The road normal is expressed in IMU coordinates. Heights and distances
// are relative to the optical centre, independent of the world origin.
struct RoadObservation {
  Vector3 down;
  double height = 0., scatter = 0.;
  std::vector<size_t> support;
};

// Learn the physical camera height only from views already retired from
// this solve. A local map rescale changes coordinates, never this length.
class RoadCalibration {
 public:
  void Retire(int64_t time, double height) {
    if (!std::isfinite(height) || height <= 0.) return;
    if (!samples_.empty()) {
      if (time < samples_.back().first) samples_.clear();
      else if (time - samples_.back().first < 250000000) return;
    }
    samples_.emplace_back(time, height);
    if (samples_.size() > 512) samples_.pop_front();
  }
  std::optional<double> Height(double* sigma = nullptr, double spacing_s = 1.) const {
    if (samples_.size() < 12 || samples_.back().first - samples_.front().first < 6000000000LL)
      return {};
    std::vector<double> values;
    for (const auto& sample : samples_) values.push_back(sample.second);
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    const double height = *mid;
    for (auto& h : values) h = std::abs(h - height);
    std::nth_element(values.begin(), mid, values.end());
    if (*mid > .08 * height) return {};
    // Consecutive fits of a sliding IMU interval share most of their
    // samples. Count only newly covered time. A packet outage adds at
    // most one independent interval, however long it was.
    double n = 1.;
    for (size_t i = 1; i < samples_.size(); ++i)
      n += std::min(1., (samples_[i].first - samples_[i-1].first) * 1.e-9 / spacing_s);
    // Standard error of a Gaussian median (1.253 * 1.483 times MAD)
    // with a suspension error floor. Only replace a local calibration
    // if several independent motion estimates agree at three sigma.
    const double error = std::hypot(.006 * height, 1.858 * *mid / std::sqrt(n));
    if (spacing_s > 1. && (n < 6. || 3. * error > kRoadAgreement * height))
      return std::nullopt;
    if (sigma) *sigma = error;
    return height;
  }
 private:
  std::deque<std::pair<int64_t, double>> samples_;
};

// Only compare recent, mutually consistent patches in the current local
// scale with a physical length learned outside the active history.
class RoadScaleCheck {
 public:
  void Clear() { samples_.clear(); refit_.reset(); }
  void Rebase(double ratio) {
    // Old heights may still contribute to a long inertial baseline, but
    // cannot immediately trigger another short-window correction.
    if (!samples_.empty()) refit_ = samples_.back().first;
    for (auto& sample : samples_) sample.second *= ratio;
  }
  void Observe(int64_t time, double height) {
    if (!(height > 0.) || !std::isfinite(height)) return;
    if (!samples_.empty() && time < samples_.back().first) Clear();
    if (!samples_.empty() && time - samples_.back().first < 200000000) return;
    samples_.emplace_back(time, height);
    // The longest supported IMU baseline is 1.5 times a 12 s window.
    while (time - samples_.front().first > 18000000000LL) samples_.pop_front();
  }
  std::optional<double> MotionHeight(int64_t begin, int64_t end, double scale) const {
    if (!(scale > .7 && scale < 1.3) || end - begin < 2000000000LL) return std::nullopt;
    std::vector<double> heights;
    int64_t first = end, last = begin;
    for (const auto& [time, height] : samples_) {
      if (time < begin || time > end) continue;
      if (heights.empty()) first = time;
      last = time;
      heights.push_back(height);
    }
    if (heights.size() < 6 || 2 * (last - first) < end - begin) return std::nullopt;
    const auto mid = heights.begin() + heights.size() / 2;
    std::nth_element(heights.begin(), mid, heights.end());
    const double h = *mid;
    for (auto& x : heights) x = std::abs(x - h);
    std::nth_element(heights.begin(), mid, heights.end());
    if (*mid > .08 * h) return std::nullopt;
    return h * scale;
  }
  std::optional<double> Ratio(int64_t time, std::optional<double> reference,
                              std::optional<double> history = {}) const {
    if (!reference || samples_.empty() || time < samples_.back().first ||
        time - samples_.back().first > 700000000) return std::nullopt;
    std::vector<double> values;
    const auto recent = [&](int64_t t) {
      return time - t <= kWindow && (!refit_ || t > *refit_);
    };
    for (const auto& [t, h] : samples_)
      if (recent(t)) values.push_back(h);
    if (values.size() < 4) return std::nullopt;
    std::sort(values.begin(), values.end());
    const double median = values[values.size() / 2];
    const auto supported = [&](double expected, double tolerance) {
      size_t votes = 0;
      int64_t first = time, last = time;
      for (const auto& [t, h] : samples_) {
        if (!recent(t) || std::abs(h / expected - 1.) > tolerance) continue;
        if (!votes) first = t;
        ++votes;
        last = t;
      }
      return votes >= 4 && votes * 4 >= values.size() * 3 && last - first >= 750000000;
    };
    if (!supported(median, kRoadAgreement)) {
      // A grade change or suspension motion can spread the patches too
      // much for the road alone. Only confirm an already large, stable
      // discrepancy in multi-view depth. This is a relinearization
      // decision, never a second factor for the same landmark pixels.
      if (!history || !(*history > .7 && *history < 1.3) ||
          std::abs(std::log(*history)) < .08 ||
          !supported(*reference / *history, .075)) return std::nullopt;
      return history;
    }
    const double ratio = *reference / median;
    if (!(ratio > .7 && ratio < 1.3)) return std::nullopt;
    return ratio;
  }
 private:
  static constexpr int64_t kWindow = 2400000000LL;
  std::optional<int64_t> refit_;
  std::deque<std::pair<int64_t, double>> samples_;
};

// A physical surface constraint on a landmark and its observing body.
// The lever arm stays in metres. Height is shared by all supported views.
struct GroundDistance {
  Vector3 down, lever;
  double sigma;
  template <class T>
  bool operator()(const T* body, const T* point, const T* height, T* residual) const {
    const T inverse[3] = {-body[0], -body[1], -body[2]};
    const T world[3] = {point[0] - body[3], point[1] - body[4], point[2] - body[5]};
    T local[3];
    ceres::AngleAxisRotatePoint(inverse, world, local);
    T distance = -height[0];
    for (int i = 0; i < 3; ++i)
      distance += T(down[i]) * (local[i] - T(lever[i]));
    residual[0] = distance / T(sigma);
    return true;
  }
};

inline std::optional<RoadObservation> MeasureRoad(
    const State& state, const Matrix3& body_from_camera,
    const std::vector<Landmark>& camera_points) {
  if (state.Velocity().norm() < 1.5) return {};
  const auto w = state.Rotation().transpose().eval();
  const Vector3 forward = w * state.Velocity().normalized();
  Vector3 down = w.col(2);
  // A road on a slope is tangent to travel. Projecting gravity onto
  // its normal plane avoids interpreting a long climb as a scale change.
  down -= forward * down.dot(forward);
  if (down.norm() < .9) return {};
  down.normalize();
  const Vector3 side = down.cross(forward);
  struct Candidate { size_t i; double x, y, z; };
  std::vector<Candidate> points;
  std::vector<double> heights;
  for (size_t i = 0; i < camera_points.size(); ++i) {
    const Vector3 p = body_from_camera * camera_points[i].position;
    const double x = forward.dot(p), y = side.dot(p), z = down.dot(p);
    if (!(z > .45 && z < 4.5 && x > 2. * z && x < 12. * z && std::abs(y) < 1.5 * z))
      continue;
    heights.push_back(z);
    points.push_back({i, x, y, z});
  }
  if (points.size() < 6) return {};
  const auto median = [&] {
    auto mid = heights.begin() + heights.size() / 2;
    std::nth_element(heights.begin(), mid, heights.end());
    return *mid;
  };
  RoadObservation result;
  result.down = down;
  result.height = median();
  for (auto& h : heights) h = std::abs(h - result.height);
  result.scatter = median();
  if (result.scatter > .08 * result.height) return {};
  double near = 1.e9, far = 0., left = 1.e9, right = -1.e9;
  for (const auto& p : points) {
    if (std::abs(p.z - result.height) > .10 * result.height) continue;
    near = std::min(near, p.x);
    far = std::max(far, p.x);
    left = std::min(left, p.y);
    right = std::max(right, p.y);
    result.support.push_back(p.i);
  }
  if (result.support.size() < 6 || far - near < result.height ||
      right - left < .7 * result.height) return {};
  return result;
}
}  // namespace keyframe::inertial
#endif
