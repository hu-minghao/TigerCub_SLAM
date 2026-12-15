#include "tiger_vslam/rolling_shutter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace keyframe {
namespace {
// Row displacement is smooth in image space; sampling the inverse map on a
// coarse grid and bilinearly interpolating it is sub-0.01 px accurate on the
// KB4 fisheye grid (the displacement field is near-linear over a cell).
constexpr int kMapGridStep = 24;

Eigen::Vector3d Rotate(const Eigen::Vector3d& theta, const Eigen::Vector3d& v) {
  const double angle = theta.norm();
  if (angle < 1e-12) return v + theta.cross(v);
  const Eigen::Vector3d axis = theta / angle;
  return v * std::cos(angle) + axis.cross(v) * std::sin(angle) +
         axis * (axis.dot(v)) * (1 - std::cos(angle));
}

bool ValidRigid(const Eigen::Matrix4d& t) {
  if (!t.allFinite()) return false;
  const Eigen::Matrix3d r = t.topLeftCorner<3, 3>();
  return (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() < 1e-6 &&
         std::abs(r.determinant() - 1) < 1e-6 &&
         (t.bottomRows<1>() - Eigen::RowVector4d(0, 0, 0, 1)).norm() < 1e-9;
}

std::vector<std::array<double, 7>> ReadImuCsv(const std::filesystem::path& p) {
  std::ifstream stream(p);
  if (!stream)
    throw std::runtime_error("Cannot read IMU series: " + p.string());
  std::vector<std::array<double, 7>> rows;
  std::string line;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    std::array<double, 7> values{};
    double timestamp;
    if (!(row >> timestamp >> values[1] >> values[2] >> values[3])) continue;
    values[0] = timestamp;
    for (int i = 4; i < 7; ++i) row >> values[i];
    if (!std::isfinite(timestamp) || !std::isfinite(values[1]) ||
        !std::isfinite(values[2]) || !std::isfinite(values[3]))
      throw std::runtime_error("Invalid IMU sample in " + p.string());
    if (!rows.empty() && values[0] <= rows.back()[0])
      throw std::runtime_error("IMU timestamps are not increasing in " +
                               p.string());
    rows.push_back(values);
  }
  if (rows.size() < 2)
    throw std::runtime_error("Insufficient IMU samples in " + p.string());
  return rows;
}
}  // namespace

RollingShutterModel::RollingShutterModel(const RollingShutterSpec& spec,
                                         const CameraModel& left,
                                         const CameraModel* right,
                                         const Eigen::Matrix4d& body_from_left,
                                         const Eigen::Matrix4d& body_from_right)
    : left_(&left), right_(right) {
  if (!spec.valid())
    throw std::invalid_argument("Invalid rolling shutter spec");
  if (!ValidRigid(body_from_left) || (right_ && !ValidRigid(body_from_right)) ||
      !ValidRigid(spec.body_from_imu))
    throw std::invalid_argument("Invalid rolling shutter extrinsic");
  if (right_ && spec.right_row_delay_s <= 0)
    throw std::invalid_argument("Missing right rolling shutter row delay");
  row_delay_[0] = spec.left_row_delay_s;
  row_delay_[1] = right_ ? spec.right_row_delay_s : spec.left_row_delay_s;
  time_offset_[0] = spec.left_time_offset_s;
  time_offset_[1] = right_ ? spec.right_time_offset_s : spec.left_time_offset_s;
  const auto left_cal = left.calibration();
  cy_[0] = left_cal.intrinsics[3];
  cy_[1] = right_ ? right_->calibration().intrinsics[3] : cy_[0];

  const auto rows = ReadImuCsv(spec.imu_csv);
  t0_ns_ = static_cast<int64_t>(std::llround(rows.front()[0]));
  first_ns_ = t0_ns_;
  last_ns_ = static_cast<int64_t>(std::llround(rows.back()[0]));
  times_.resize(rows.size());
  omega_[0].resize(rows.size());
  omega_[1].resize(rows.size());
  const Eigen::Matrix3d body_rot_left = body_from_left.topLeftCorner<3, 3>();
  const Eigen::Matrix3d rot_imu = spec.body_from_imu.topLeftCorner<3, 3>();
  const Eigen::Matrix3d left_from_imu = body_rot_left.transpose() * rot_imu;
  Eigen::Matrix3d right_from_imu = left_from_imu;
  if (right_) {
    const Eigen::Matrix3d body_rot_right =
        body_from_right.topLeftCorner<3, 3>();
    right_from_imu = body_rot_right.transpose() * rot_imu;
  }
  for (size_t i = 0; i < rows.size(); ++i) {
    times_[i] = (rows[i][0] - static_cast<double>(t0_ns_)) * 1e-9;
    const Eigen::Vector3d gyro(rows[i][1], rows[i][2], rows[i][3]);
    const Eigen::Vector3d corrected = gyro - spec.gyro_bias;
    omega_[0][i] = left_from_imu * corrected;
    omega_[1][i] = right_from_imu * corrected;
  }
  for (int side = 0; side < 2; ++side) {
    cumulative_[side].resize(times_.size());
    cumulative_[side][0] = Eigen::Vector3d::Zero();
    for (size_t i = 1; i < times_.size(); ++i) {
      const double dt = times_[i] - times_[i - 1];
      cumulative_[side][i] = cumulative_[side][i - 1] +
                             0.5 * (omega_[side][i - 1] + omega_[side][i]) * dt;
    }
  }
}

double RollingShutterModel::CenterTime(int side, int64_t timestamp_ns) const {
  return (static_cast<double>(timestamp_ns - t0_ns_)) * 1e-9 +
         time_offset_[side];
}

Eigen::Vector3d RollingShutterModel::OmegaAt(int side, double t) const {
  if (times_.empty()) return Eigen::Vector3d::Zero();
  if (t <= times_.front()) return omega_[side].front();
  if (t >= times_.back()) return omega_[side].back();
  const auto it = std::upper_bound(times_.begin(), times_.end(), t);
  const size_t index = static_cast<size_t>(it - times_.begin());
  const double t0 = times_[index - 1], t1 = times_[index];
  const double f = (t1 > t0) ? (t - t0) / (t1 - t0) : 0.0;
  return omega_[side][index - 1] +
         (omega_[side][index] - omega_[side][index - 1]) * f;
}

Eigen::Vector3d RollingShutterModel::Cumulative(int side, double t) const {
  if (times_.empty()) return Eigen::Vector3d::Zero();
  if (t <= times_.front()) return cumulative_[side].front();
  if (t >= times_.back()) return cumulative_[side].back();
  const auto it = std::upper_bound(times_.begin(), times_.end(), t);
  const size_t index = static_cast<size_t>(it - times_.begin());
  const double t0 = times_[index - 1], t1 = times_[index];
  const double f = (t1 > t0) ? (t - t0) / (t1 - t0) : 0.0;
  return cumulative_[side][index - 1] +
         (cumulative_[side][index] - cumulative_[side][index - 1]) * f;
}

Eigen::Vector3d RollingShutterModel::Omega(int side,
                                           int64_t timestamp_ns) const {
  if (side < 0 || side > 1 || (side == 1 && !right_))
    return Eigen::Vector3d::Zero();
  return OmegaAt(side, CenterTime(side, timestamp_ns));
}

double RollingShutterModel::MaxPixelShift(int side,
                                          int64_t timestamp_ns) const {
  if (side < 0 || side > 1 || (side == 1 && !right_)) return 0.0;
  const CameraModel* model = side ? right_ : left_;
  const double t_center = CenterTime(side, timestamp_ns);
  const Eigen::Vector3d c0 = Cumulative(side, t_center);
  const int height = model->height();
  const double tau = row_delay_[side];
  const Eigen::Vector3d top =
      Cumulative(side, t_center + tau * (0.0 - cy_[side])) - c0;
  const Eigen::Vector3d bottom =
      Cumulative(side, t_center + tau * ((height - 1) - cy_[side])) - c0;
  const auto cal = model->calibration();
  const double focal = std::max(cal.intrinsics[0], cal.intrinsics[1]);
  return std::max(top.norm(), bottom.norm()) * focal;
}

bool RollingShutterModel::CorrectImage(int side, int64_t timestamp_ns,
                                       const cv::Mat& raw, cv::Mat& out) const {
  if (side < 0 || side > 1 || (side == 1 && !right_)) return false;
  const CameraModel* model = side ? right_ : left_;
  if (!model || raw.empty() || raw.type() != CV_8UC1) return false;
  const int w = raw.cols, h = raw.rows;
  if (w < 8 || h < 8) return false;
  const double tau = row_delay_[side];
  if (!(tau > 0)) return false;
  const double t_center = CenterTime(side, timestamp_ns);
  const Eigen::Vector3d c0 = Cumulative(side, t_center);
  const double cy = cy_[side];

  const Eigen::Vector3d d_top =
      Cumulative(side, t_center + tau * (0.0 - cy)) - c0;
  const Eigen::Vector3d d_bottom =
      Cumulative(side, t_center + tau * ((h - 1) - cy)) - c0;
  const auto cal = model->calibration();
  const double focal = std::max(cal.intrinsics[0], cal.intrinsics[1]);
  if (std::max(d_top.norm(), d_bottom.norm()) * focal < 0.01) return false;

  // Coarse grid of node positions covering the image.
  const int nx =
      (static_cast<int>(w) - 1 + kMapGridStep - 1) / kMapGridStep + 1;
  const int ny =
      (static_cast<int>(h) - 1 + kMapGridStep - 1) / kMapGridStep + 1;
  std::vector<double> xs(nx), ys(ny);
  for (int i = 0; i < nx; ++i)
    xs[i] = std::min<double>(i * kMapGridStep, w - 1);
  for (int j = 0; j < ny; ++j)
    ys[j] = std::min<double>(j * kMapGridStep, h - 1);

  // Inverse map: for a destination (reference) pixel p_ref, find the source
  // pixel p_obs whose rotated ray lands on p_ref:
  //   b_ref = unproject(p_ref)
  //   b_obs = exp(-theta(v_obs)) b_ref   (fixed point on the source row v)
  std::vector<float> gx(static_cast<size_t>(nx) * ny);
  std::vector<float> gy(static_cast<size_t>(nx) * ny);
  constexpr int kFixedPointIterations = 4;
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const Eigen::Vector2d ref(xs[i], ys[j]);
      Eigen::Vector2d source = ref;
      Eigen::Vector3d bearing_ref;
      if (model->unproject(ref, bearing_ref)) {
        double row = ref.y();
        bool ok = true;
        for (int it = 0; it < kFixedPointIterations; ++it) {
          const double t_row = t_center + tau * (row - cy);
          const Eigen::Vector3d theta = Cumulative(side, t_row) - c0;
          const Eigen::Vector3d bearing_obs = Rotate(-theta, bearing_ref);
          Eigen::Vector2d pixel;
          if (!model->project(bearing_obs, pixel)) {
            ok = false;
            break;
          }
          if ((pixel - ref).norm() > 0.25 * std::max(w, h)) {
            ok = false;
            break;
          }
          source = pixel;
          row = pixel.y();
        }
        if (!ok) source = ref;
      }
      const size_t index = static_cast<size_t>(j) * nx + i;
      gx[index] = static_cast<float>(source.x());
      gy[index] = static_cast<float>(source.y());
    }
  }

  // Separable bilinear interpolation of the coarse coordinate fields.
  std::vector<double> x0(w), x1(w), fx(w);
  for (int x = 0; x < w; ++x) {
    int i = std::min(x / kMapGridStep, nx - 2);
    if (i < 0) i = 0;
    x0[x] = xs[i];
    x1[x] = xs[i + 1];
    fx[x] = (x1[x] > x0[x]) ? (x - x0[x]) / (x1[x] - x0[x]) : 0.0;
  }
  std::vector<double> y0(h), y1(h), fy(h);
  for (int y = 0; y < h; ++y) {
    int j = std::min(y / kMapGridStep, ny - 2);
    if (j < 0) j = 0;
    y0[y] = ys[j];
    y1[y] = ys[j + 1];
    fy[y] = (y1[y] > y0[y]) ? (y - y0[y]) / (y1[y] - y0[y]) : 0.0;
  }
  std::vector<float> row_x(static_cast<size_t>(ny) * w);
  std::vector<float> row_y(static_cast<size_t>(ny) * w);
  for (int j = 0; j < ny; ++j) {
    const float* cxs = &gx[static_cast<size_t>(j) * nx];
    const float* cys = &gy[static_cast<size_t>(j) * nx];
    float* rx = &row_x[static_cast<size_t>(j) * w];
    float* ry = &row_y[static_cast<size_t>(j) * w];
    for (int x = 0; x < w; ++x) {
      int i = std::min(x / kMapGridStep, nx - 2);
      if (i < 0) i = 0;
      const double t = fx[x];
      rx[x] = static_cast<float>((1 - t) * cxs[i] + t * cxs[i + 1]);
      ry[x] = static_cast<float>((1 - t) * cys[i] + t * cys[i + 1]);
    }
  }
  cv::Mat map_x(h, w, CV_32F), map_y(h, w, CV_32F);
  for (int y = 0; y < h; ++y) {
    int j = std::min(y / kMapGridStep, ny - 2);
    if (j < 0) j = 0;
    const double t = fy[y];
    const float* rx0 = &row_x[static_cast<size_t>(j) * w];
    const float* rx1 = &row_x[static_cast<size_t>(j + 1) * w];
    const float* ry0 = &row_y[static_cast<size_t>(j) * w];
    const float* ry1 = &row_y[static_cast<size_t>(j + 1) * w];
    float* mx = map_x.ptr<float>(y);
    float* my = map_y.ptr<float>(y);
    for (int x = 0; x < w; ++x) {
      mx[x] = static_cast<float>((1 - t) * rx0[x] + t * rx1[x]);
      my[x] = static_cast<float>((1 - t) * ry0[x] + t * ry1[x]);
    }
  }
  cv::remap(raw, out, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  return true;
}
}  // namespace keyframe
