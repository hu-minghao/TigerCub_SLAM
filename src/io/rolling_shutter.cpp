#include "tiger_vslam/rolling_shutter.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>

#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
// Folder-mode visual runs may only supply the gyro columns of an IMU CSV.
std::vector<ImuSample> ReadGyro(const std::filesystem::path& csv) {
  std::ifstream input(csv);
  if (!input) throw std::runtime_error("Cannot open gyro CSV " + csv.string());
  std::vector<ImuSample> samples;
  for (std::string line; std::getline(input, line);) {
    if (line.empty() || line.front() == '#') continue;
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    ImuSample sample;
    if (!(row >> sample.timestamp >> sample.gyro.x() >> sample.gyro.y() >>
          sample.gyro.z()))
      throw std::runtime_error("Invalid gyro record in " + csv.string());
    samples.push_back(sample);
  }
  return samples;
}

}  // namespace

// Reject incomplete or stale pairing metadata. Never infer right timing by
// row index after timestamp subsampling or after a missing camera frame.
void ReadCaptureTimes(const std::filesystem::path& path,
                      const std::vector<int64_t>& pairs, RollingShutterSpec& spec) {
  if (!std::filesystem::exists(path)) return;
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open " + path.string());
  int64_t previous = -1, previous_right = -1;
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line.front() == '#') continue;
    std::istringstream row(line);
    int64_t left, right;
    char comma, extra;
    if (!(row >> left >> comma >> right) || comma != ',' || row >> extra ||
        left <= previous || right <= previous_right || std::abs(right - left) > 10000000)
      throw std::invalid_argument("Invalid stereo capture times in " + path.string());
    spec.right_capture_ns.emplace(left, right);
    previous = left;
    previous_right = right;
  }
  for (const auto stamp : pairs)
    if (!spec.right_capture_ns.count(stamp))
      throw std::invalid_argument("Missing camera pair in " + path.string());
}

RollingShutterSpec ReadRollingShutterSpec(const StereoSequence& source,
                                          const std::filesystem::path& dataset,
                                          const StereoConfig& config) {
  RollingShutterSpec spec;
  if (source.rollingShutterSpec()) {
    spec = *source.rollingShutterSpec();
  } else if (!dataset.empty() &&
             std::filesystem::exists(dataset / "cam0/sensor.yaml")) {
    const auto left = YAML::LoadFile((dataset / "cam0/sensor.yaml").string());
    spec.left_row_delay_s = left["row_delay"].as<double>(0.);
    spec.left_time_offset_s =
        left["time_offset"].as<double>(config.camera_imu_offset_s);
    if (!source.monocular() &&
        std::filesystem::exists(dataset / "cam1/sensor.yaml")) {
      const auto right =
          YAML::LoadFile((dataset / "cam1/sensor.yaml").string());
      spec.right_row_delay_s =
          right["row_delay"].as<double>(spec.left_row_delay_s);
      spec.right_time_offset_s =
          right["time_offset"].as<double>(spec.left_time_offset_s);
    } else {
      spec.right_row_delay_s = spec.left_row_delay_s;
      spec.right_time_offset_s = spec.left_time_offset_s;
    }
  }
  if (!source.monocular()) {
    const auto root = !dataset.empty() ? dataset : spec.imu_csv.parent_path().parent_path();
    if (!root.empty())
      ReadCaptureTimes(root / "cam1/capture.csv", source.timestamps(), spec);
  }
  if (config.rolling_shutter_row_delay_s)
    spec.left_row_delay_s = spec.right_row_delay_s =
        *config.rolling_shutter_row_delay_s;
  if (config.rolling_shutter_time_offset_s)
    spec.left_time_offset_s = spec.right_time_offset_s =
        *config.rolling_shutter_time_offset_s;
  if (!(std::abs(spec.left_time_offset_s) <= 1. &&
        std::abs(spec.right_time_offset_s) <= 1.))
    throw std::invalid_argument("Invalid rolling shutter time_offset");
  return spec;
}

std::shared_ptr<GyroRotation> LoadFrontendGyro(
    const StereoSequence& source, const std::filesystem::path& dataset,
    const RollingShutterSpec& spec) {
  const Matrix3 camera_from_body =
      source.model()->bodyFromLeft().topLeftCorner<3, 3>().transpose();
  const auto integrate = [&](const auto& samples,
                             const Matrix3& camera_from_imu) {
    // Pixel correction must be repeatable for a sensor prefix. An explicit
    // prior (zero by default) is independent of future stationary samples.
    // VI estimates the live gyro bias separately in its own state.
    auto rotation =
        std::make_shared<GyroRotation>(samples, camera_from_imu, spec.gyro_bias);
    rotation->setTimeOffsetSeconds(spec.left_time_offset_s);
    return rotation;
  };
  // In VISLAM mode use the same IMU root, axes and IMU-origin body as VI.
  if (!dataset.empty() && std::filesystem::exists(dataset / "imu0/data.csv"))
    return integrate(ImuData(dataset).packets(), camera_from_body);
  if (!spec.imu_csv.empty())
    return integrate(
        ReadGyro(spec.imu_csv),
        camera_from_body * spec.body_from_imu.topLeftCorner<3, 3>());
  return {};
}

RollingShutterModel::RollingShutterModel(
    const RollingShutterSpec& spec, const StereoModelContext& physical,
    const StereoModelContext& working, std::shared_ptr<const GyroRotation> gyro)
    : rig_(physical.rigPtr()), gyro_(std::move(gyro)),
      right_capture_ns_(spec.right_capture_ns) {
  if (!gyro_) throw std::invalid_argument("Rolling shutter requires IMU data");
  const Matrix3 working_from_body =
      working.bodyFromLeft().topLeftCorner<3, 3>().transpose();
  for (int side = 0; side < (physical.monocular() ? 1 : 2); ++side) {
    const double delay = side ? spec.right_row_delay_s : spec.left_row_delay_s;
    const double offset =
        side ? spec.right_time_offset_s : spec.left_time_offset_s;
    if (!(delay > 0 && delay <= .01 && std::abs(offset) <= 1.))
      throw std::invalid_argument(
          "Rolling shutter requires valid row_delay metadata or "
          "--rs-row-delay-us");
    const auto& body =
        side ? physical.bodyFromRight() : physical.bodyFromLeft();
    sensors_.push_back({CameraAt(side).calibration().intrinsics[3], delay,
                        offset,
                        working_from_body * body.topLeftCorner<3, 3>()});
  }
}

const CameraModel& RollingShutterModel::CameraAt(int side) const {
  return side ? rig_->right() : rig_->left();
}

int64_t RollingShutterModel::Sensor::Time(int64_t stamp, double row) const {
  return stamp + std::llround(1e9 * (offset + delay * (row - cy)));
}

int64_t RollingShutterModel::CaptureTime(int side, int64_t stamp) const {
  return side && !right_capture_ns_.empty() ? right_capture_ns_.at(stamp) : stamp;
}

int64_t RollingShutterModel::ReferenceTime(int64_t stamp) const {
  return sensors_.front().Time(stamp, sensors_.front().cy);
}

bool RollingShutterModel::Covered(int64_t stamp) const {
  const int64_t reference = ReferenceTime(stamp);
  for (size_t side = 0; side < sensors_.size(); ++side) {
    const auto& s = sensors_[side];
    const auto capture = CaptureTime(side, stamp);
    if (!gyro_->coversInterval(
            std::min(reference, s.Time(capture, 0.)),
            std::max(reference, s.Time(capture, CameraAt(side).height() - 1.))))
      return false;
  }
  return true;
}

double RollingShutterModel::PixelShift(int side, int64_t stamp) const {
  const auto& s = sensors_.at(side);
  const auto& model = CameraAt(side);
  const auto& k = model.calibration().intrinsics;
  Matrix3 center, row;
  if (!gyro_->rotationAtImuTime(ReferenceTime(stamp), center)) return 0;
  double angle = 0;
  for (int y : {0, model.height() - 1}) {
    if (!gyro_->rotationAtImuTime(s.Time(CaptureTime(side, stamp), y), row)) return 0;
    angle =
        std::max(angle, Eigen::AngleAxisd(row.transpose() * center).angle());
  }
  return angle * std::max(k[0], k[1]);
}

void RollingShutterModel::Correct(int side, int64_t stamp, cv::Mat& image,
                                  cv::Mat& mask) const {
  const auto& s = sensors_.at(side);
  const auto& model = CameraAt(side);
  const int w = image.cols, h = image.rows;
  if (w < 2 || h < 2 || PixelShift(side, stamp) < .01) return;
  Matrix3 center;
  if (!gyro_->rotationAtImuTime(ReferenceTime(stamp), center)) return;
  const Matrix3 world_from_sensor = center * s.working_from_sensor;
  // Project reference bearings into the source camera. Its exposure time
  // depends on the unknown source row, so iterate the inverse map.
  constexpr int step = 24;
  const int nx = (w - 2) / step + 2, ny = (h - 2) / step + 2;
  cv::Mat_<cv::Vec2f> grid(ny, nx);
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const Eigen::Vector2d ref(std::min(i * step, w - 1),
                                std::min(j * step, h - 1));
      Eigen::Vector2d src = ref;
      Vector3 ray;
      if (model.unproject(ref, ray)) {
        const Vector3 world = world_from_sensor * ray;
        for (int iter = 0; iter < 4; ++iter) {
          Matrix3 row;
          const double y = std::clamp(src.y(), 0., h - 1.);
          if (!gyro_->rotationAtImuTime(s.Time(CaptureTime(side, stamp), y), row) ||
              !model.project(
                  s.working_from_sensor.transpose() * (row.transpose() * world),
                  src) ||
              !src.allFinite() || (src - ref).norm() > .25 * std::max(w, h)) {
            src = ref;
            break;
          }
          if (std::abs(src.y() - y) < .001) break;
        }
      }
      grid(j, i) = cv::Vec2f(src.x(), src.y());
    }
  }
  // Interpolate the last (possibly shorter) cell at the true image edge.
  cv::Mat_<cv::Vec2f> map(h, w);
  for (int y = 0; y < h; ++y) {
    const int j = std::min(y / step, ny - 2);
    const float fy = float(y - j * step) / std::min(step, h - 1 - j * step);
    auto* dst = map[y];
    const auto column = [&](int i) {
      return grid(j, i) * (1 - fy) + grid(j + 1, i) * fy;
    };
    auto a = column(0);
    for (int i = 1; i < nx; ++i) {
      const auto b = column(i);
      const int start = (i - 1) * step;
      const int end = std::min(i * step, w - 1);
      const auto delta = (b - a) / float(end - start);
      for (int x = start; x < end; ++x) dst[x] = a + delta * float(x - start);
      a = b;
    }
    dst[w - 1] = a;
  }
  cv::Mat corrected;
  cv::remap(image, corrected, map, {}, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  image = std::move(corrected);
  if (!mask.empty()) {
    cv::Mat warped;
    cv::remap(mask, warped, map, {}, cv::INTER_NEAREST, cv::BORDER_CONSTANT);
    mask = std::move(warped);
  }
}

void RollingShutterModel::WriteSummary(
    const std::filesystem::path& output,
    const std::vector<int64_t>& timestamps) const {
  std::vector<double> shifts;
  size_t covered = 0;
  for (auto stamp : timestamps) {
    if (!Covered(stamp)) continue;
    ++covered;
    for (size_t i = 0; i < sensors_.size(); ++i)
      shifts.push_back(PixelShift(i, stamp));
  }
  std::sort(shifts.begin(), shifts.end());
  const auto percentile = [&](double p) {
    return shifts.empty() ? 0. : shifts[size_t(p * (shifts.size() - 1))];
  };
  std::ofstream report(output / "rs_summary.json");
  report << std::setprecision(10) << "{\"enabled\":true,\"row_delay_s\":["
         << sensors_[0].delay;
  if (sensors_.size() == 2) report << "," << sensors_[1].delay;
  report << "],\"time_offset_s\":[" << sensors_[0].offset;
  if (sensors_.size() == 2) report << "," << sensors_[1].offset;
  report << "],\"imu_samples\":" << gyro_->samples()
         << ",\"frames\":" << timestamps.size()
         << ",\"imu_coverage_frames\":" << covered
         << ",\"max_pixel_shift\":{\"median\":" << percentile(.5)
         << ",\"p90\":" << percentile(.9) << ",\"max\":" << percentile(1)
         << "}}\n";
  report.close();
  if (!report) throw std::runtime_error("Cannot write rs_summary.json");
  if (!covered)
    throw std::runtime_error("IMU does not cover any rolling shutter frame");
}
}  // namespace keyframe
