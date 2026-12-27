#include "vislam_ground_flow.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace keyframe::inertial {
namespace {
using XY = Eigen::Vector2d;
double Median(std::vector<double> values) {
  auto mid = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), mid, values.end());
  return *mid;
}

// Compensate rotation at the exposure boundaries. Rays intersect a plane
// one unit below the camera. Their difference is camera translation divided
// by height, expressed in the first IMU frame. A wall or moving foreground
// usually disagrees across rows, across columns or in the reverse LK pass.
std::optional<XY> Track(const CameraModel& camera, const Matrix3& bc,
                        const Matrix3& rotation, double dt, const StereoFrame& last,
                        const cv::Mat& previous, const cv::Mat& current,
                        int& support, double& scatter) {
  const int width = previous.cols, height = previous.rows, top = height / 2;
  if (width < 200 || height < 160 || current.size() != previous.size() ||
      current.type() != CV_8UC1 || previous.type() != CV_8UC1)
    return {};
  const auto a = previous.rowRange(top, height), b = current.rowRange(top, height);
  cv::Mat mask = cv::Mat::zeros(a.size(), CV_8U);
  mask(cv::Rect(width / 16, height * 14 / 100, width * 7 / 8, height * 31 / 100)).setTo(255);
  // Avoid reusing the tracked landmark pixels as an independent measurement.
  for (const auto& o : last.observations)
    cv::circle(mask, o.pixel - cv::Point2f(0, top), 10, 0, -1);
  std::vector<cv::Point2f> x, y, reverse;
  // A textured foreground can occupy all the high-scoring slots. Select
  // independently at two depths on each side before the spatial check.
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 2; ++col) {
      const cv::Rect roi(col * width / 2, (14 + 15 * row) * height / 100,
                         width / 2, 15 * height / 100);
      std::vector<cv::Point2f> local;
      cv::goodFeaturesToTrack(a(roi), local, 32, .001, 12, mask(roi), 5);
      for (auto p : local) x.push_back(p + cv::Point2f(roi.tl()));
    }
  }
  if (x.size() < 28) return {};
  std::vector<uchar> ok, back;
  std::vector<float> error, unused;
  cv::calcOpticalFlowPyrLK(a, b, x, y, ok, error, {21, 21}, 2);
  cv::calcOpticalFlowPyrLK(b, a, y, reverse, back, unused, {21, 21}, 2);
  std::vector<XY> shift;
  std::vector<cv::Point2f> pixels;
  std::vector<double> vx, vy;
  for (size_t i = 0; i < x.size(); ++i) {
    if (!ok[i] || !back[i] || cv::norm(x[i] - reverse[i]) > .8 || error[i] > 14 ||
        y[i].x < 8 || y[i].x >= width - 8 || y[i].y < 8 || y[i].y >= a.rows - 8)
      continue;
    Vector3 p, q;
    if (!camera.unproject({x[i].x, x[i].y + top}, p) ||
        !camera.unproject({y[i].x, y[i].y + top}, q)) continue;
    p = bc * p;
    q = rotation * bc * q;
    if (p.z() > -.13 || q.z() > -.13) continue;
    const XY motion = (q.head<2>() / q.z() - p.head<2>() / p.z()) / dt;
    if (!motion.allFinite()) continue;
    pixels.push_back(x[i]);
    shift.push_back(motion);
    vx.push_back(motion.x());
    vy.push_back(motion.y());
  }
  if (shift.size() < 24 || shift.size() * 3 < x.size()) return {};
  const XY center(Median(vx), Median(vy));
  std::vector<double> residual;
  for (const auto& d : shift) residual.push_back((d - center).norm());
  scatter = Median(residual);
  if (scatter > .06 + .24 * center.norm()) return {};
  vx.clear();
  vy.clear();
  int left = 0, right = 0, near = 0, far = 0;
  for (size_t i = 0; i < shift.size(); ++i) {
    if (residual[i] > std::max(.06, 2.5 * scatter)) continue;
    vx.push_back(shift[i].x());
    vy.push_back(shift[i].y());
    left += pixels[i].x < .4 * width;
    right += pixels[i].x > .6 * width;
    near += pixels[i].y > .32 * height;
    far += pixels[i].y < .25 * height;
  }
  support = static_cast<int>(vx.size());
  if (support < 20 || std::min({left, right, near, far}) < 4) return {};
  return XY(Median(vx), Median(vy));
}
}  // namespace

std::optional<double> GroundScale(const std::unordered_map<int, StereoFrame>& frames,
                                  int begin, int end, const CameraPose& bc) {
  const auto latest = frames.find(end);
  if (latest == frames.end() || end - begin < 10) return {};
  const auto finish = latest->second.timestamp;
  // Retired frames or a map change can leave a sparse history. Only use
  // contiguous exposures, even when older frame IDs remain in the map.
  int first = end;
  while (first > begin) {
    const auto prior = frames.find(first - 1);
    if (prior == frames.end() || finish - prior->second.timestamp > 1500000000) break;
    --first;
  }
  begin = first;
  const int64_t duration = finish - frames.at(begin).timestamp;
  if (duration < 800000000 || end - begin < 10) return {};
  struct Baseline {
    double along = 0., across = 0., observed = 0., expected = 0., seconds = 0.;
    int count = 0;
  } halves[2];
  for (int i = begin + 1; i <= end; ++i) {
    const auto& f = frames.at(i);
    const auto& p = frames.at(i - 1);
    const double dt = (f.timestamp - p.timestamp) * 1.e-9;
    if (f.status != "tracking" || !(dt > 0. && dt < .16)) return {};
    if (!f.ground_velocity || f.ground_velocity->sigma > .18) continue;
    const auto& v = f.ground_velocity->metres_per_second;
    if (v.norm() < .25) continue;
    const Matrix3 current_from_world = bc.rotation * f.pose.rotation;
    const Matrix3 delta = current_from_world * p.pose.rotation.transpose() * bc.rotation.transpose();
    const Vector3 arm = bc.translation - delta * bc.translation;
    const XY predicted = v * dt + arm.head<2>();
    const XY motion = (current_from_world * (f.pose.Center() - p.pose.Center())).head<2>();
    auto& h = halves[finish - f.timestamp < duration / 2];
    const auto unit = v.normalized();
    h.along += unit.dot(motion);
    h.across += unit.x() * motion.y() - unit.y() * motion.x();
    h.observed += unit.dot(predicted);
    h.expected += unit.x() * predicted.y() - unit.y() * predicted.x();
    h.seconds += dt;
    ++h.count;
  }
  for (const auto& h : halves) {
    if (h.count < 4 || h.seconds < duration * 3.e-10 || h.observed < .15 ||
        h.along < .05 || std::abs(h.across / h.along - h.expected / h.observed) > .22)
      return {};
  }
  const double a = halves[0].observed / halves[0].along;
  const double b = halves[1].observed / halves[1].along;
  if (!(a > .45 && b > .45 && a < 2.2 && b < 2.2) || std::abs(std::log(a / b)) > .14)
    return {};
  return std::sqrt(a * b);
}

GroundFlow::GroundFlow(const MonoRestStart& rest, const CameraPose& bc,
                       const StereoConfig& config)
    : rest_(rest), bc_(bc), method_(*config.online_vislam),
      gravity_(-config.gravity_magnitude * rest.acceleration.normalized()),
      propagated_(rest.end_ns) {
  bias_.head<3>() = rest.gyro;
  bias_.tail<3>() = rest.acceleration + gravity_;
}

bool GroundFlow::CanExtend(int64_t time) const {
  // A constant gyro error produces a growing tilt and a quadratic
  // horizontal velocity error. Stop before it reaches half the optical
  // speed noise floor (0.03 m/s). No variance estimate means no extension.
  const double seconds = (time - rest_.end_ns) * 1.e-9;
  const double drift = .5 * rest_.acceleration.norm() * seconds * seconds *
                       std::sqrt(rest_.gyro_mean_variance);
  return rest_.gyro_mean_variance > 0. && drift < .015 && seconds < 8. &&
         time - heights_.front().first < 3000000000LL;
}

void GroundFlow::LearnHeight(int64_t time, double dt, const XY& visual, const XY& inertial) {
  if (inertial.norm() < .25 || visual.norm() < .10 ||
      inertial.dot(visual) < .94 * inertial.norm() * visual.norm()) return;
  const double candidate = inertial.dot(visual) / visual.squaredNorm();
  if (!(candidate >= .15 && candidate <= 4.)) return;
  heights_.emplace_back(time, candidate);
  optical_travel_ += dt * visual.norm();
  if (heights_.size() < 12 || time - heights_.front().first < 1200000000) return;
  if (refining_ && optical_travel_ < 1.) return;
  refining_ = false;
  std::vector<double> values;
  for (const auto& sample : heights_) values.push_back(sample.second);
  const double h = Median(values);
  for (double& v : values) v = std::abs(v - h);
  if (Median(values) < .08 * h &&
      std::count_if(values.begin(), values.end(), [h](double d) {
        return d < .16 * h;
      }) * 4 >= static_cast<int>(3 * values.size())) {
    // Publish the initial estimate immediately. For a slow departure,
    // confirm it once after travelling one camera height. Already published
    // velocities and the physical camera lever arm must never be rescaled.
    if (!height_) {
      height_ = h;
      refining_ = optical_travel_ < 1. && CanExtend(time);
    } else if (std::abs(h - height_) < .08 * height_) {
      target_height_ = h;
    }
  }
}

std::optional<GroundVelocity> GroundFlow::Observe(
    const ImuData& imu, const CameraModel& camera, const StereoFrame& last,
    const cv::Mat& previous, const cv::Mat& current, int64_t stamp) {
  support_ = 0;
  scatter_ = 0.;
  const auto t0 = last.timestamp + rest_.offset_ns, t1 = stamp + rest_.offset_ns;
  if (refining_ && (t0 != propagated_ || !CanExtend(t1))) refining_ = false;
  if (t0 < rest_.end_ns || t1 <= t0 || t1 - t0 > 150000000 ||
      rest_.acceleration.normalized().z() < .96 || bc_.rotation(2, 1) > -.8 ||
      !imu.CoversInterval(t0, t1))
    return {};
  const auto integrate = method_ == PreintegrationMethod::kTangent
                             ? TangentPreintegrate : Preintegrate;
  const auto advance = [&](const Preintegration& edge) {
    const auto inverse = edge.rotation.conjugate();
    velocity_ = inverse * (velocity_ + gravity_ * edge.dt + edge.velocity);
    gravity_ = inverse * gravity_;
  };
  if (!height_) {
    // Avoid using a long, drifting inertial extrapolation to learn a length.
    if (t1 - rest_.end_ns > 10000000000LL || t0 < propagated_) return {};
    if (t0 > propagated_) {
      if (!imu.CoversInterval(propagated_, t0)) return {};
      advance(integrate(imu.Between(propagated_, t0), imu.noise(), bias_));
    }
  }
  const auto d = integrate(imu.Between(t0, t1), imu.noise(), bias_);
  const Matrix3 rotation = d.rotation.toRotationMatrix();
  const Vector3 arm = (rotation * bc_.translation - bc_.translation) / d.dt;
  const double rate = Eigen::AngleAxisd(d.rotation).angle() / d.dt;
  if (rate > 1.) {
    propagated_ = t0;
    return {};
  }
  auto visual = Track(camera, bc_.rotation, rotation, d.dt, last, previous, current,
                      support_, scatter_);
  if (!height_ || refining_) {
    const bool starting = !height_;
    if (visual && rate < .18) {
      const Vector3 expected = velocity_ + .5 * d.dt * gravity_ + d.position / d.dt + arm;
      LearnHeight(t1, d.dt, *visual, expected.head<2>());
    }
    advance(d);
    propagated_ = t1;
    if (starting) return {};
  }
  if (target_height_ > 0. && visual) {
    // Limit changes in the optical velocity scale to 4% per second.
    const double step = .04 * height_ * d.dt;
    height_ += std::clamp(target_height_ - height_, -step, step);
  }
  calibration_.Observe(t0, t1, d, arm, visual, height_);
  if (!visual) return {};
  const Vector3 flow(visual->x(), visual->y(), 0.);
  const Vector3 speed = height() * flow - arm;
  const Vector3 local = rotation.transpose() * speed;
  // A frame-pair average is an approximate endpoint velocity. Account for
  // the common calibration error and tilt variation instead of treating
  // all the tracked corners as independent metric observations.
  const double sigma = std::hypot(.03 + .12 * rate, .04 * local.norm(), .3 * height() * scatter_);
  path_.Add(t0, t1, rotation, speed, sigma, flow, height());
  return GroundVelocity{local.head<2>(), sigma, std::make_shared<const GroundPath>(path_)};
}
}  // namespace keyframe::inertial
