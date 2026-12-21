#include <algorithm>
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
#include <utility>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/image_geometry.h"
#include "tiger_vslam/raw_stereo_input.h"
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
  double row_delay_s = 0;
  double time_offset_s = 0;
  bool has_row_delay = false;
  bool has_time_offset = false;
};
bool ParseScalarMetadata(const std::string& text, const std::string& key,
                         double* value) {
  std::istringstream lines(text);
  for (std::string line; std::getline(lines, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto first = line.find_first_not_of(" \t");
    if (first == std::string::npos) continue;
    if (line.compare(first, key.size() + 1, key + ":") != 0) continue;
    std::istringstream value_stream(line.substr(first + key.size() + 1));
    double parsed;
    if (value_stream >> parsed && std::isfinite(parsed)) {
      *value = parsed;
      return true;
    }
  }
  return false;
}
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
    if (name != "radial-tangential" && name != "equidistant")
      throw std::runtime_error("Unsupported camera distortion model: " + name);
    result.equidistant = name == "equidistant";
  }
  result.matrix = (cv::Mat_<double>(3, 3) << intrinsics[0], 0, intrinsics[2], 0,
                   intrinsics[1], intrinsics[3], 0, 0, 1);
  result.distortion = cv::Mat(distortion).clone().reshape(1, 1);
  result.size = {static_cast<int>(resolution[0]),
                 static_cast<int>(resolution[1])};
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      result.body_from_camera(row, col) = extrinsic[4 * row + col];
  result.has_row_delay =
      ParseScalarMetadata(text, "row_delay", &result.row_delay_s);
  result.has_time_offset =
      ParseScalarMetadata(text, "time_offset", &result.time_offset_s);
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
}  // namespace
cv::Mat Camera::Matrix() const {
  return (cv::Mat_<double>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
}
CameraPose Compose(const CameraPose& a, const CameraPose& b) {
  return {a.rotation * b.rotation, a.rotation * b.translation + a.translation};
}
CameraPose Inverse(const CameraPose& pose) {
  return {pose.rotation.transpose(), pose.Center()};
}
StereoSequence::StereoSequence(const std::filesystem::path& directory,
                               StereoImageMode mode, bool monocular,
                               RollingShutterOptions rolling_shutter)
    : image_mode_(mode) {
  const auto left = ImageList(directory / "cam0/data.csv");
  if (monocular) {
    if (left.empty()) throw std::runtime_error("Monocular image list is empty");
    const auto calibration = ReadCalibration(directory / "cam0/sensor.yaml");
    Configure({PhysicalCalibration(calibration),
               {},
               calibration.body_from_camera,
               Eigen::Matrix4d::Identity(),
               mode,
               true,
               std::nullopt});
    const bool raw = mode == StereoImageMode::kRawModel;
    std::vector<std::string> names;
    for (const auto& [timestamp, name] : left) {
      timestamps_.push_back(timestamp);
      names.push_back(name);
    }
    auto exposures =
        raw ? ReadRawExposures(directory / "cam0/exposure.csv", timestamps_)
            : std::vector<double>{};
    loader_ = [directory, raw, size = calibration.size,
               names = std::move(names),
               exposures = std::move(exposures)](int index) {
      const auto path = directory / "cam0/data" / names.at(index);
      if (raw)
        return StereoImages{ReadRawImage(path, size),
                            {},
                            exposures.empty() ? 0 : exposures.at(index),
                            0};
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
  StereoRigCalibration rig{PhysicalCalibration(a),
                           PhysicalCalibration(b),
                           a.body_from_camera,
                           b.body_from_camera,
                           mode,
                           false,
                           std::nullopt};
  rig.mask_left = directory / "mask0.png";
  rig.mask_right = directory / "mask1.png";
  if (rolling_shutter.enabled) {
    RollingShutterSpec spec;
    const double left_delay = rolling_shutter.row_delay_s.value_or(
        a.has_row_delay ? a.row_delay_s : 0.0);
    if (!(left_delay > 0))
      throw std::runtime_error(
          "--rolling-shutter requires row_delay in cam0/sensor.yaml or "
          "--rs-row-delay-us");
    const double right_delay = rolling_shutter.row_delay_s.value_or(
        b.has_row_delay ? b.row_delay_s : left_delay);
    const double left_offset = rolling_shutter.time_offset_s.value_or(
        a.has_time_offset ? a.time_offset_s : 0.0);
    const double right_offset = rolling_shutter.time_offset_s.value_or(
        b.has_time_offset ? b.time_offset_s : left_offset);
    spec.left_row_delay_s = left_delay;
    spec.right_row_delay_s = right_delay > 0 ? right_delay : left_delay;
    spec.left_time_offset_s = left_offset;
    spec.right_time_offset_s = right_offset;
    spec.imu_csv = directory / "imu0/data.csv";
    std::ifstream imu_calibration(directory / "imu0/sensor.yaml");
    if (!imu_calibration || !std::filesystem::exists(spec.imu_csv))
      throw std::runtime_error(
          "--rolling-shutter requires imu0/data.csv and imu0/sensor.yaml "
          "under " +
          directory.string());
    const std::string imu_text(
        (std::istreambuf_iterator<char>(imu_calibration)), {});
    const auto extrinsic = Array(imu_text, "T_BS");
    if (extrinsic.size() != 16)
      throw std::runtime_error("Invalid imu0/sensor.yaml T_BS");
    for (int row = 0; row < 4; ++row)
      for (int col = 0; col < 4; ++col)
        spec.body_from_imu(row, col) = extrinsic[4 * row + col];
    rig.rolling_shutter = spec;
  }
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
       (!calibration.monocular &&
        b.projection == CameraProjection::kKannalaBrandt4)))
    throw std::runtime_error(
        "Rectified image mode is unavailable for fisheye cameras; use "
        "--image-mode raw");
  physical_model_is_mono_ = calibration.monocular;
  body_from_camera_ = calibration.body_from_left;
  const auto load_mask = [](const std::filesystem::path& mask_path,
                            int width, int height) {
    if (mask_path.empty() || !std::filesystem::exists(mask_path))
      return cv::Mat();
    cv::Mat mask = cv::imread(mask_path.string(), cv::IMREAD_GRAYSCALE);
    if (mask.empty()) return cv::Mat();
    if (mask.cols != width || mask.rows != height)
      cv::resize(mask, mask, cv::Size(width, height), 0, 0,
                 cv::INTER_NEAREST);
    cv::threshold(mask, mask, 127, 255, cv::THRESH_BINARY);
    return mask;
  };
  left_mask_ = load_mask(calibration.mask_left, a.width, a.height);
  right_mask_ = calibration.monocular
                    ? cv::Mat()
                    : load_mask(calibration.mask_right, b.width, b.height);
  if (!left_mask_.empty() || !right_mask_.empty())
    std::fprintf(stderr,
                 "[TigerVSLAM INFO] camera masks loaded: left=%s right=%s\n",
                 left_mask_.empty() ? "none" : "yes",
                 right_mask_.empty() ? "none" : "yes");
  physical_model_ =
      calibration.monocular
          ? std::make_shared<StereoModelContext>(a, body_from_camera_)
          : std::make_shared<StereoModelContext>(a, b, body_from_camera_,
                                                 calibration.body_from_right);
  if (calibration.rolling_shutter && calibration.rolling_shutter->valid()) {
    const auto& rig = physical_model_->rig();
    const CameraModel* right_model =
        calibration.monocular ? nullptr : &rig.right();
    rolling_shutter_ = std::make_shared<RollingShutterModel>(
        *calibration.rolling_shutter, rig.left(), right_model,
        physical_model_->bodyFromLeft(),
        calibration.monocular ? physical_model_->bodyFromLeft()
                              : physical_model_->bodyFromRight());
  }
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
StereoImages StereoSequence::Read(int index) const {
  const int64_t timestamp = timestamps_.at(index);
  auto input = loader_(index);
  const cv::Size size(physical_model_->width(), physical_model_->height());
  input.left = NormalizeSensorImage(input.left, size);
  if (!monocular()) input.right = NormalizeSensorImage(input.right, size);
  input.left_mask = left_mask_;
  input.right_mask = right_mask_;
  if (rolling_shutter_) {
    cv::Mat corrected_left, corrected_right;
    if (rolling_shutter_->CorrectImage(0, timestamp, input.left,
                                       corrected_left))
      input.left = corrected_left;
    if (!monocular() && rolling_shutter_->CorrectImage(
                            1, timestamp, input.right, corrected_right))
      input.right = corrected_right;
  }
  if (image_mode_ == StereoImageMode::kRawModel) return input;
  StereoImages result;
  cv::remap(input.left, result.left, left_x_, left_y_, cv::INTER_LINEAR);
  if (!monocular())
    cv::remap(input.right, result.right, right_x_, right_y_, cv::INTER_LINEAR);
  result.left_exposure_seconds = input.left_exposure_seconds;
  result.right_exposure_seconds = input.right_exposure_seconds;
  result.left_mask = left_mask_;
  result.right_mask = right_mask_;
  return result;
}
}  // namespace keyframe
