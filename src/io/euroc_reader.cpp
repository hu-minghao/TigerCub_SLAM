#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <locale>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "auxiliary_input.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/image_geometry.h"
#include "tiger_vslam/raw_stereo_input.h"
#include "tiger_vslam/stereo_input.h"
#include "tiger_vslam/rolling_shutter.h"
#include "tiger_vslam/stereo_model_context.h"

namespace keyframe {
namespace {
std::vector<double> Array(const std::string& text, const std::string& name) {
  const auto key = text.find(name + ":");
  if (key == std::string::npos)
    throw std::runtime_error("Missing calibration: " + name);
  const auto first = text.find('[', key), last = text.find(']', first);
  if (first == std::string::npos || last == std::string::npos)
    throw std::runtime_error("Bad calibration array: " + name);
  std::string array = text.substr(first + 1, last - first - 1);
  std::replace(array.begin(), array.end(), ',', ' ');
  std::istringstream stream(array);
  std::vector<double> values;
  for (double value; stream >> value;) values.push_back(value);
  return values;
}
struct Calibration {
  cv::Mat matrix, distortion;
  Eigen::Matrix4d body_from_camera;
  cv::Size size;
  bool equidistant = false;
};
Calibration ReadCalibration(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot read " + path.string());
  const std::string text((std::istreambuf_iterator<char>(stream)), {});
  const auto intrinsics = Array(text, "intrinsics"),
             distortion = Array(text, "distortion_coefficients"),
             extrinsic = Array(text, "T_BS"),
             resolution = Array(text, "resolution");
  if (intrinsics.size() != 4 || distortion.size() != 4 ||
      extrinsic.size() != 16 || resolution.size() != 2)
    throw std::runtime_error("Invalid camera calibration dimensions");
  Calibration result;
  const auto model_key = text.find("distortion_model:");
  if (model_key != std::string::npos) {
    std::istringstream model(text.substr(model_key + 17));
    std::string name;
    model >> name;
    if (name != "radial-tangential" && name != "equidistant" && name != "kb4")
      throw std::runtime_error("Unsupported camera distortion model: " + name);
    result.equidistant = name == "equidistant" || name == "kb4";
  }
  result.matrix = (cv::Mat_<double>(3, 3) << intrinsics[0], 0, intrinsics[2], 0,
                   intrinsics[1], intrinsics[3], 0, 0, 1);
  result.distortion = cv::Mat(distortion).clone().reshape(1, 1);
  result.size = {static_cast<int>(resolution[0]),
                 static_cast<int>(resolution[1])};
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      result.body_from_camera(row, col) = extrinsic[4 * row + col];
  return result;
}
CameraCalibration PhysicalCalibration(const Calibration& c) {
  return {
      c.equidistant ? CameraProjection::kKannalaBrandt4
                    : CameraProjection::kRadTan,
      c.size.width,
      c.size.height,
      {c.matrix.at<double>(0, 0), c.matrix.at<double>(1, 1),
       c.matrix.at<double>(0, 2), c.matrix.at<double>(1, 2)},
      std::vector<double>(c.distortion.ptr<double>(),
                          c.distortion.ptr<double>() + c.distortion.total())};
}
CameraCalibration VirtualCalibration(const cv::Mat& projection, cv::Size size) {
  return {CameraProjection::kPinhole,
          size.width,
          size.height,
          {projection.at<double>(0, 0), projection.at<double>(1, 1),
           projection.at<double>(0, 2), projection.at<double>(1, 2)},
          {}};
}
Eigen::Matrix4d SourceFromVirtual(const cv::Mat& rectification) {
  Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 3; ++col)
      pose(row, col) = rectification.at<double>(col, row);
  return pose;
}
std::vector<std::pair<int64_t, std::string>> ImageList(
    const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot read " + path.string());
  std::vector<std::pair<int64_t, std::string>> result;
  for (std::string line; std::getline(stream, line);) {
    if (line.empty() || line[0] == '#') continue;
    const auto comma = line.find(',');
    if (comma == std::string::npos)
      throw std::runtime_error("Invalid camera list");
    auto filename = line.substr(comma + 1);
    if (!filename.empty() && filename.back() == '\r') filename.pop_back();
    const int64_t timestamp = std::stoll(line.substr(0, comma));
    if (!result.empty() && timestamp <= result.back().first)
      throw std::runtime_error("Camera timestamps are not increasing");
    result.emplace_back(timestamp, filename);
  }
  return result;
}

// An uncompressed ROS bag can serve as the backing file for packed mono8
// frames. The adapter validates the ROS records; playback only needs byte
// ranges. Keep independent cursors for the front end and place recognition.
constexpr std::string_view kMono8 = "mono8:";
std::vector<std::streamoff> Mono8Offsets(
    const std::filesystem::path& path, cv::Size size,
    const std::vector<std::string>& names) {
  const auto bytes = std::filesystem::file_size(path);
  const auto pixels = uint64_t(size.width) * size.height;
  std::vector<std::streamoff> offsets;
  offsets.reserve(names.size());
  for (const auto& name : names) {
    if (name.compare(0, kMono8.size(), kMono8) != 0)
      throw std::runtime_error("Mixed mono8 offsets and image filenames");
    uint64_t offset = 0;
    const auto end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data() + kMono8.size(), end, offset);
    if (parsed.ec != std::errc{} || parsed.ptr != end || pixels > bytes ||
        offset > bytes - pixels ||
        offset > uint64_t(std::numeric_limits<std::streamoff>::max()))
      throw std::runtime_error("Invalid mono8 byte range: " + name);
    offsets.push_back(static_cast<std::streamoff>(offset));
  }
  return offsets;
}
}  // namespace
AuxiliaryInput ReadAuxiliaryInput(const std::filesystem::path& root, int id,
                                  const StereoConfig& config) {
  const auto dir = root / ("cam" + std::to_string(id));
  const auto sensor = dir / "sensor.yaml";
  const auto cal = ReadCalibration(sensor);
  AuxiliaryInput input;
  input.camera = PhysicalCalibration(cal);
  input.body_from_camera = cal.body_from_camera;
  std::vector<int64_t> stamps;
  for (const auto& [stamp, file] : ImageList(dir / "data.csv")) {
    stamps.push_back(stamp);
    input.images.emplace(stamp, dir / "data" / file);
  }
  if (stamps.empty()) throw std::invalid_argument("Empty auxiliary input " + dir.string());
  auto& timing = input.timing;
  ReadCaptureTimes(dir / "capture.csv", stamps, timing);
  if (timing.right_capture_ns.size() != stamps.size())
    throw std::invalid_argument("Need one capture time per auxiliary frame in " + dir.string());
  const auto ref = YAML::LoadFile((root / "cam0/sensor.yaml").string());
  const auto aux = YAML::LoadFile(sensor.string());
  timing.left_row_delay_s = config.rolling_shutter_row_delay_s.value_or(ref["row_delay"].as<double>(0.));
  timing.right_row_delay_s = config.rolling_shutter_row_delay_s.value_or(aux["row_delay"].as<double>(0.));
  timing.left_time_offset_s = config.rolling_shutter_time_offset_s.value_or(ref["time_offset"].as<double>(config.camera_imu_offset_s));
  timing.right_time_offset_s = config.rolling_shutter_time_offset_s.value_or(aux["time_offset"].as<double>(config.camera_imu_offset_s));
  const auto mask = root / ("mask" + std::to_string(id) + ".png");
  if (std::filesystem::exists(mask)) {
    input.mask = cv::imread(mask.string(), cv::IMREAD_GRAYSCALE);
    if (input.mask.size() != cal.size) throw std::invalid_argument("Invalid mask " + mask.string());
    cv::threshold(input.mask, input.mask, 127, 255, cv::THRESH_BINARY);
  }
  return input;
}

StereoImageMode DetectEurocImageMode(const std::filesystem::path& directory,
                                     bool monocular) {
  const bool fisheye =
      ReadCalibration(directory / "cam0/sensor.yaml").equidistant ||
      (!monocular &&
       ReadCalibration(directory / "cam1/sensor.yaml").equidistant);
  return fisheye ? StereoImageMode::kRawModel : StereoImageMode::kRectified;
}

cv::Mat Camera::Matrix() const {
  return (cv::Mat_<double>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
}

StereoSequence::StereoSequence(const std::filesystem::path& directory,
                               StereoImageMode mode, bool monocular)
    : image_mode_(mode) {
  const auto left = ImageList(directory / "cam0/data.csv");
  if (monocular) {
    if (left.empty()) throw std::runtime_error("Monocular image list is empty");
    const auto calibration = ReadCalibration(directory / "cam0/sensor.yaml");
    StereoRigCalibration rig{PhysicalCalibration(calibration), {},
                             calibration.body_from_camera,
                             Eigen::Matrix4d::Identity(), mode, true};
    rig.mask_left = directory / "mask0.png";
    Configure(rig);
    const bool raw = mode == StereoImageMode::kRawModel;
    std::vector<std::string> names;
    for (const auto& [timestamp, name] : left) {
      timestamps_.push_back(timestamp);
      names.push_back(name);
    }
    auto exposures = raw ? ReadRawExposures(directory / "cam0/exposure.csv",
                                            timestamps_)
                         : std::vector<double>{};
    if (names.front().compare(0, kMono8.size(), kMono8) == 0) {
      const auto file = directory / "cam0/data.mono8";
      loader_ = [file, size = calibration.size,
                 offsets = Mono8Offsets(file, calibration.size, names),
                 exposures = std::move(exposures)](int index) {
        std::ifstream input(file, std::ios::binary);
        cv::Mat pixels(size, CV_8UC1);
        if (!input.seekg(offsets.at(index)).read(
                reinterpret_cast<char*>(pixels.data), pixels.total()))
          throw std::runtime_error("Cannot read mono8 frame from " + file.string());
        return StereoImages{std::move(pixels), {},
                            exposures.empty() ? 0 : exposures.at(index), 0};
      };
      return;
    }
    loader_ = [directory, raw, size = calibration.size, names = std::move(names),
               exposures = std::move(exposures)](int index) {
      const auto path = directory / "cam0/data" / names.at(index);
      if (raw)
        return StereoImages{ReadRawImage(path, size), {},
                            exposures.empty() ? 0 : exposures.at(index), 0};
      return StereoImages{cv::imread(path.string(), cv::IMREAD_GRAYSCALE), {}};
    };
    return;
  }
  const auto right = ImageList(directory / "cam1/data.csv");
  if (left.empty() || right.empty())
    throw std::runtime_error("Stereo image lists are empty");
  std::vector<std::string> left_names, right_names;
  size_t left_index = 0, right_index = 0;
  while (left_index < left.size() && right_index < right.size()) {
    if (left[left_index].first < right[right_index].first) {
      ++left_index;
    } else if (right[right_index].first < left[left_index].first) {
      ++right_index;
    } else {
      timestamps_.push_back(left[left_index].first);
      left_names.push_back(left[left_index].second);
      right_names.push_back(right[right_index].second);
      ++left_index;
      ++right_index;
    }
  }
  if (timestamps_.empty())
    throw std::runtime_error("Stereo image lists have no timestamps in common");
  if (timestamps_.size() != left.size() || timestamps_.size() != right.size())
    std::fprintf(stderr,
                 "[TigerVSLAM WARN] cam0/cam1 image lists differ; using %zu "
                 "common frames (cam0=%zu, cam1=%zu)\n",
                 timestamps_.size(), left.size(), right.size());
  const auto a = ReadCalibration(directory / "cam0/sensor.yaml");
  const auto b = ReadCalibration(directory / "cam1/sensor.yaml");
  StereoRigCalibration rig{PhysicalCalibration(a), PhysicalCalibration(b),
                           a.body_from_camera, b.body_from_camera, mode};
  rig.mask_left = directory / "mask0.png";
  rig.mask_right = directory / "mask1.png";
  Configure(rig);
  const bool raw = mode == StereoImageMode::kRawModel;
  auto left_exposures =
      raw ? ReadRawExposures(directory / "cam0/exposure.csv", timestamps_)
          : std::vector<double>{};
  auto right_exposures =
      raw ? ReadRawExposures(directory / "cam1/exposure.csv", timestamps_)
          : std::vector<double>{};
  loader_ = [directory, raw, size = a.size, left_names = std::move(left_names),
             right_names = std::move(right_names),
             left_exposures = std::move(left_exposures),
             right_exposures = std::move(right_exposures)](int index) {
    const auto left_path = directory / "cam0/data" / left_names.at(index);
    const auto right_path = directory / "cam1/data" / right_names.at(index);
    if (raw)
      return StereoImages{
          ReadRawImage(left_path, size), ReadRawImage(right_path, size),
          left_exposures.empty() ? 0 : left_exposures.at(index),
          right_exposures.empty() ? 0 : right_exposures.at(index)};
    return StereoImages{cv::imread(left_path.string(), cv::IMREAD_GRAYSCALE),
                        cv::imread(right_path.string(), cv::IMREAD_GRAYSCALE)};
  };
}

StereoSequence::StereoSequence(const StereoRigCalibration& calibration,
                               std::vector<int64_t> timestamps, Loader loader)
    : image_mode_(calibration.image_mode),
      timestamps_(std::move(timestamps)),
      loader_(std::move(loader)) {
  if (!loader_ || timestamps_.empty() ||
      timestamps_.size() >
          static_cast<size_t>(std::numeric_limits<int>::max()) ||
      timestamps_.front() < 0 ||
      std::adjacent_find(timestamps_.begin(), timestamps_.end(),
                         std::greater_equal<int64_t>{}) != timestamps_.end())
    throw std::invalid_argument(
        "Stereo sequence needs a loader and increasing timestamps");
  Configure(calibration);
}

StereoSequence StereoSequence::WithImageRateLimit(double hz) const {
  if (!std::isfinite(hz) || hz < 0)
    throw std::invalid_argument("image_rate_hz must be finite and nonnegative");
  auto result = *this;
  if (hz == 0 || timestamps_.size() <= 1) return result;

  // Accumulate fractional camera periods, retaining the timing remainder
  // after each accepted exposure. Restart after a gap instead of catching up.
  // Allow 5% timestamp jitter so a nominally 20 Hz stream stays at 20 Hz.
  std::vector<int> indices{0};
  long double phase = 0;
  for (size_t i = 1; i < timestamps_.size(); ++i) {
    const auto dt = timestamps_[i] - timestamps_[i - 1];
    phase += dt * static_cast<long double>(hz) / 1e9L;
    if (phase < .95L) continue;
    phase = phase >= 1.95L ? 0 : phase - 1;
    indices.push_back(static_cast<int>(i));
  }
  if (indices.size() == timestamps_.size()) return result;
  result.timestamps_.resize(indices.size());
  for (size_t i = 0; i < indices.size(); ++i)
    result.timestamps_[i] = timestamps_[indices[i]];
  // Apply the same index to both images and exposure metadata, including
  // random reads from loop detection, initialization and batch refinement.
  result.loader_ = [load = std::move(result.loader_), ids = std::move(indices)](int i) {
    return load(ids.at(i));
  };
  return result;
}

StereoSequence StereoSequence::WithRightPitch(double radians) const {
  if (monocular() || imageMode() != StereoImageMode::kRectified ||
      !std::isfinite(radians) || std::abs(radians) > .02)
    throw std::invalid_argument("Invalid rectified stereo pitch correction");
  const auto& rig = physical_model_->rig();
  auto body_from_right = physical_model_->bodyFromRight();
  const Matrix3 source_from_rect =
      rightGeometry().sourceFromWorkingRotation();
  body_from_right.topLeftCorner<3, 3>() *=
      Eigen::AngleAxisd(radians, source_from_rect.col(0)).toRotationMatrix();
  StereoRigCalibration corrected{rig.left().calibration(),
                                 rig.right().calibration(), body_from_camera_,
                                 body_from_right, image_mode_};
  corrected.rolling_shutter = rs_spec_;
  corrected.mask_left = mask_left_path_;
  corrected.mask_right = mask_right_path_;
  return StereoSequence(corrected, timestamps_, loader_);
}

void StereoSequence::Configure(const StereoRigCalibration& calibration) {
  if (image_mode_ != StereoImageMode::kRectified &&
      image_mode_ != StereoImageMode::kRawModel)
    throw std::invalid_argument("Invalid stereo image mode");
  const auto& a = calibration.left;
  const auto& b = calibration.right;
  if (!calibration.monocular && (a.width != b.width || a.height != b.height))
    throw std::runtime_error("Stereo image sizes differ");
  if (image_mode_ == StereoImageMode::kRectified &&
      (a.projection == CameraProjection::kKannalaBrandt4 ||
       (!calibration.monocular && b.projection == CameraProjection::kKannalaBrandt4)))
    throw std::runtime_error(
        "Rectified image mode is unavailable for fisheye cameras; use --image-mode raw");
  physical_model_is_mono_ = calibration.monocular;
  body_from_camera_ = calibration.body_from_left;
  rs_spec_ = calibration.rolling_shutter;
  mask_left_path_ = calibration.mask_left;
  mask_right_path_ = calibration.mask_right;
  const auto load_mask = [](const std::filesystem::path& mask_path,
                            int width, int height) {
    if (mask_path.empty() || !std::filesystem::exists(mask_path))
      return cv::Mat();
    cv::Mat mask = cv::imread(mask_path.string(), cv::IMREAD_GRAYSCALE);
    if (mask.empty()) throw std::runtime_error("Cannot decode camera mask " + mask_path.string());
    if (mask.cols != width || mask.rows != height)
      cv::resize(mask, mask, cv::Size(width, height), 0, 0,
                 cv::INTER_NEAREST);
    cv::threshold(mask, mask, 127, 255, cv::THRESH_BINARY);
    return mask;
  };
  left_mask_ = load_mask(mask_left_path_, a.width, a.height);
  right_mask_ = calibration.monocular
                    ? cv::Mat()
                    : load_mask(mask_right_path_, b.width, b.height);
  physical_model_ = calibration.monocular
      ? std::make_shared<StereoModelContext>(a, body_from_camera_)
      : std::make_shared<StereoModelContext>(a, b, body_from_camera_,
                                             calibration.body_from_right);
  if (calibration.monocular && image_mode_ == StereoImageMode::kRectified) {
    camera_ = physical_model_->nominalCamera();
    rectification_.setIdentity();
    const cv::Size size(a.width, a.height);
    const auto matrix = camera_.Matrix();
    cv::initUndistortRectifyMap(matrix, cv::Mat(a.distortion), cv::Mat(),
                                matrix, size, CV_32FC1, left_x_, left_y_);
    auto pinhole = a;
    pinhole.projection = CameraProjection::kPinhole;
    pinhole.distortion.clear();
    rectified_model_ =
        std::make_shared<StereoModelContext>(pinhole, body_from_camera_);
    const auto image_geometry = [&](int camera) {
      ImageGeometrySpec spec;
      spec.camera_id = camera + 2;
      spec.source_camera_id = camera;
      spec.domain = MeasurementDomain::kRectifiedPixel;
      spec.source_model = MakeCameraModel(a);
      spec.working_model = MakeCameraModel(pinhole);
      spec.calibration_version = physical_model_->fingerprint();
      spec.working_calibration_version = rectified_model_->fingerprint();
      spec.processing_version = "opencv-" CV_VERSION ";mono-undistort";
      return std::make_shared<const ImageGeometry>(std::move(spec));
    };
    left_geometry_ = image_geometry(0);
    right_geometry_ = image_geometry(1);
    return;
  }
  if (image_mode_ == StereoImageMode::kRawModel) {
    camera_ = physical_model_->nominalCamera();
    rectification_ = Matrix3::Identity();
    auto geometry = [&](int side) {
      ImageGeometrySpec spec;
      spec.camera_id = spec.source_camera_id = side;
      spec.domain = MeasurementDomain::kRawSensorPixel;
      spec.source_model = MakeCameraModel((side ? physical_model_->rig().right()
                                                : physical_model_->rig().left())
                                              .calibration());
      spec.working_model = spec.source_model;
      spec.calibration_version = spec.working_calibration_version =
          physical_model_->fingerprint();
      spec.processing_version = "raw-unchanged;16-bit-shift=8";
      return std::make_shared<const ImageGeometry>(std::move(spec));
    };
    left_geometry_ = geometry(0);
    right_geometry_ = geometry(1);
    return;
  }
  const auto& rig = physical_model_->rig();
  cv::Mat rotation(3, 3, CV_64F), translation(3, 1, CV_64F);
  for (int row = 0; row < 3; ++row) {
    translation.at<double>(row) = rig.translation()(row);
    for (int col = 0; col < 3; ++col)
      rotation.at<double>(row, col) = rig.rotation()(row, col);
  }
  const cv::Size size(a.width, a.height);
  const auto matrix = [](const CameraCalibration& c) {
    return Camera{c.intrinsics[0], c.intrinsics[1], c.intrinsics[2],
                  c.intrinsics[3]}
        .Matrix();
  };
  const auto left_matrix = matrix(a), right_matrix = matrix(b);
  const cv::Mat left_distortion(a.distortion), right_distortion(b.distortion);
  cv::Mat r0, r1, p0, p1, q;
  cv::stereoRectify(left_matrix, left_distortion, right_matrix,
                    right_distortion, size, rotation, translation, r0, r1, p0,
                    p1, q, cv::CALIB_ZERO_DISPARITY, 0);
  camera_ = {p0.at<double>(0, 0), p0.at<double>(1, 1), p0.at<double>(0, 2),
             p0.at<double>(1, 2), -p1.at<double>(0, 3) / p1.at<double>(0, 0)};
  if (camera_.baseline <= 0 || camera_.fx <= 0)
    throw std::runtime_error("Invalid rectified stereo baseline");
  for (int row = 0; row < 3; ++row)
    for (int col = 0; col < 3; ++col)
      rectification_(row, col) = r0.at<double>(row, col);
  cv::initUndistortRectifyMap(left_matrix, left_distortion, r0, p0, size,
                              CV_32FC1, left_x_, left_y_);
  cv::initUndistortRectifyMap(right_matrix, right_distortion, r1, p1, size,
                              CV_32FC1, right_x_, right_y_);
  rectified_model_ = std::make_shared<StereoModelContext>(
      VirtualCalibration(p0, size), VirtualCalibration(p1, size),
      calibration.body_from_left * SourceFromVirtual(r0),
      calibration.body_from_right * SourceFromVirtual(r1));
  std::ostringstream processing;
  processing.imbue(std::locale::classic());
  processing << "opencv-" << CV_VERSION << ";rectify=pinhole"
             << ";flags=" << cv::CALIB_ZERO_DISPARITY
             << ";alpha/balance=0;fov_scale=1;map=" << CV_32FC1
             << ";interpolation=" << cv::INTER_LINEAR
             << ";output=" << size.width << 'x' << size.height;
  auto geometry = [&](int side, const cv::Mat& rectification) {
    ImageGeometrySpec spec;
    spec.camera_id = side + 2;
    spec.source_camera_id = side;
    spec.domain = MeasurementDomain::kRectifiedPixel;
    spec.source_model = MakeCameraModel(
        (side ? physical_model_->rig().right() : physical_model_->rig().left())
            .calibration());
    spec.working_model = MakeCameraModel((side ? rectified_model_->rig().right()
                                               : rectified_model_->rig().left())
                                             .calibration());
    spec.source_from_working_rotation =
        SourceFromVirtual(rectification).topLeftCorner<3, 3>();
    spec.calibration_version = physical_model_->fingerprint();
    spec.working_calibration_version = rectified_model_->fingerprint();
    spec.processing_version = processing.str();
    return std::make_shared<const ImageGeometry>(std::move(spec));
  };
  left_geometry_ = geometry(0, r0);
  right_geometry_ = geometry(1, r1);
}
const std::shared_ptr<const StereoModelContext>& StereoSequence::physicalModel()
    const {
  return physical_model_;
}
const std::shared_ptr<const StereoModelContext>&
StereoSequence::rectifiedModel() const {
  return rectified_model_;
}
const ImageGeometry& StereoSequence::leftGeometry() const {
  return *left_geometry_;
}
const ImageGeometry& StereoSequence::rightGeometry() const {
  return *right_geometry_;
}
StereoSequence StereoSequence::WithRollingShutter(
    std::shared_ptr<const RollingShutterModel> correction) const {
  if (!correction) throw std::invalid_argument("Missing rolling shutter model");
  auto result = *this;
  result.rs_correction_ = std::move(correction);
  auto corrected = std::make_shared<StereoModelContext>(*model());
  corrected->rolling_shutter_ = true;
  if (image_mode_ == StereoImageMode::kRawModel)
    result.physical_model_ = corrected;
  else
    result.rectified_model_ = corrected;
  return result;
}

StereoImages StereoSequence::Read(int index) const {
  const auto stamp = timestamps_.at(index);
  auto input = loader_(index);
  const cv::Size size(physical_model_->width(), physical_model_->height());
  input.left = NormalizeSensorImage(input.left, size);
  if (!monocular()) input.right = NormalizeSensorImage(input.right, size);
  input.left_mask = left_mask_;
  input.right_mask = right_mask_;
  if (rs_correction_ && rs_correction_->Covered(stamp)) {
    rs_correction_->Correct(0, stamp, input.left, input.left_mask);
    if (!monocular())
      rs_correction_->Correct(1, stamp, input.right, input.right_mask);
  }
  if (image_mode_ == StereoImageMode::kRawModel) return input;
  StereoImages result;
  cv::remap(input.left, result.left, left_x_, left_y_, cv::INTER_LINEAR);
  if (!monocular())
    cv::remap(input.right, result.right, right_x_, right_y_, cv::INTER_LINEAR);
  result.left_exposure_seconds = input.left_exposure_seconds;
  result.right_exposure_seconds = input.right_exposure_seconds;
  if (!input.left_mask.empty())
    cv::remap(input.left_mask, result.left_mask, left_x_, left_y_, cv::INTER_NEAREST);
  if (!input.right_mask.empty())
    cv::remap(input.right_mask, result.right_mask, right_x_, right_y_, cv::INTER_NEAREST);
  return result;
}
}  // namespace keyframe
