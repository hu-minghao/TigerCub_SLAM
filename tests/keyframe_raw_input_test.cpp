#include <filesystem>
#include <fstream>
#include <iostream>
#include <locale>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "keyframe_test_locale.h"
#include "tiger_vslam/euroc.h"
#include "tiger_vslam/image_geometry.h"
#include "tiger_vslam/stereo_model_context.h"

namespace {
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
Eigen::Matrix4d CommonBody() {
  Eigen::Matrix4d body = Eigen::Matrix4d::Identity();
  body.topLeftCorner<3, 3>() =
      Eigen::AngleAxisd(.23, keyframe::Vector3::UnitZ()).toRotationMatrix();
  body.topRightCorner<3, 1>() = keyframe::Vector3(1.2, -.4, .7);
  return body;
}
void WriteCamera(const std::filesystem::path& root, int index,
                 const std::string& model) {
  const auto directory = root / (index ? "cam1" : "cam0");
  std::filesystem::create_directories(directory);
  std::filesystem::remove(directory / "exposure.csv");
  std::ofstream(directory / "data.csv") << "1000000000,1000000000.png\n";
  Eigen::Matrix4d body = Eigen::Matrix4d::Identity();
  if (index) {
    body.topLeftCorner<3, 3>() =
        (Eigen::AngleAxisd(.01, keyframe::Vector3::UnitY()) *
         Eigen::AngleAxisd(.005, keyframe::Vector3::UnitZ()))
            .toRotationMatrix();
    body.topRightCorner<3, 1>() = keyframe::Vector3(.1, .002, -.001);
  }
  body = CommonBody() * body;
  std::filesystem::create_directories(directory / "data");
  cv::Mat image(480, 640, CV_8UC1);
  for (int row = 0; row < image.rows; ++row)
    for (int col = 0; col < image.cols; ++col)
      image.at<unsigned char>(row, col) =
          (col * 7 + row * 13 + index * 17 + ((row / 11 + col / 13) % 2) * 80) %
          256;
  Check(cv::imwrite((directory / "data/1000000000.png").string(), image),
        "fixture image write failed");
  std::ofstream stream(directory / "sensor.yaml");
  stream.precision(17);
  stream << "camera_model: pinhole\ndistortion_model: " << model
         << "\nintrinsics: [400,405,320,240]\n"
            "distortion_coefficients: [0.02,-0.005,0.0005,-0.0001]\n"
            "resolution: [640,480]\nT_BS:\n  data: [";
  for (int row = 0; row < 4; ++row)
    for (int col = 0; col < 4; ++col)
      stream << (row || col ? "," : "") << body(row, col);
  stream << "]\n";
}
void RateLimit() {
  using namespace keyframe;
  StereoRigCalibration rig;
  rig.left = rig.right = {CameraProjection::kKannalaBrandt4, 64, 48,
                          {40, 40, 32, 24}, {0., 0., 0., 0.}};
  rig.body_from_right(0, 3) = .08;
  rig.image_mode = StereoImageMode::kRawModel;
  std::vector<int> reads;
  const auto loader = [&](int id) {
    reads.push_back(id);
    return StereoImages{cv::Mat(48, 64, CV_8U, cv::Scalar(id)),
                        cv::Mat(48, 64, CV_8U, cv::Scalar(id + 1)),
                        .001 * id, .002 * id};
  };
  std::vector<int64_t> times;
  for (int i = 0; i <= 90; ++i)
    times.push_back(1793172194940080000LL + i * 1000000000LL / 30);
  const StereoSequence source(rig, times, loader);
  const auto limited = source.WithImageRateLimit(20);
  Check(reads.empty() && limited.timestamps().size() == 61 &&
            limited.timestamps().front() == times.front() &&
            limited.timestamps().back() == times.back(),
        "30 Hz to 20 Hz must select exposures without decoding");
  for (int i : {60, 1, 2, 1, 0}) {
    const int original = (3 * i + 1) / 2;
    const auto image = limited.Read(i);
    Check(reads.back() == original && limited.timestamps()[i] == times[original] &&
              image.left.at<uchar>(0, 0) == original &&
              image.right.at<uchar>(0, 0) == original + 1 &&
              image.left_exposure_seconds == .001 * original &&
              image.right_exposure_seconds == .002 * original,
          "rate limit must preserve stereo pairing and random access");
  }
  Check(reads.size() == 5 && source.WithImageRateLimit(0).timestamps() == times &&
            source.WithImageRateLimit(60).timestamps() == times,
        "disabled or faster limit changed input");
  rig.monocular = true;
  const std::vector<int64_t> sparse{0, 49990000, 100010000, 500000000, 510000000,
                                    550000000, 650000000};
  const auto mono = StereoSequence(rig, sparse, loader).WithImageRateLimit(20);
  Check(mono.monocular() && mono.timestamps() ==
            std::vector<int64_t>({0, 49990000, 100010000, 500000000, 550000000, 650000000}),
        "do not catch up across gaps or reject nominal-rate jitter");
}
void RawInput(const std::filesystem::path& root) {
  using namespace keyframe;
  for (int side = 0; side < 2; ++side) WriteCamera(root, side, "equidistant");
  EurocReader reader(root, StereoImageMode::kRawModel);
  Check(reader.imageMode() == StereoImageMode::kRawModel &&
            reader.model() == reader.physicalModel() &&
            !reader.rectifiedModel(),
        "raw selection/availability");
  Check(reader.rectification().isIdentity() &&
            reader.body_from_camera().isApprox(CommonBody()),
        "raw physical frame");
  auto images = reader.Read(0);
  Check(images.left_exposure_seconds == 0 && images.right_exposure_seconds == 0,
        "missing exposure");
  for (int side = 0; side < 2; ++side) {
    auto file = root / (side ? "cam1" : "cam0") / "data/1000000000.png";
    auto expected = cv::imread(file.string(), cv::IMREAD_UNCHANGED);
    Check(cv::norm(expected, side ? images.right : images.left, cv::NORM_INF) ==
              0,
          "raw pixels must be unchanged");
    const auto& geometry =
        side ? reader.rightGeometry() : reader.leftGeometry();
    Eigen::Vector2d mapped;
    Check(geometry.domain() == MeasurementDomain::kRawSensorPixel &&
              geometry.cameraId() == static_cast<CameraId>(side) &&
              geometry.sourceCameraId() == static_cast<CameraId>(side) &&
              geometry.ToSourcePixel({320, 240}, mapped) &&
              (mapped - Eigen::Vector2d(320, 240)).norm() < 1e-12,
          "raw geometry identity");
    cv::Mat wide(480, 640, CV_16UC1);
    for (int y = 0; y < 480; ++y)
      for (int x = 0; x < 640; ++x)
        wide.at<uint16_t>(y, x) = static_cast<uint16_t>((y * 640 + x) * 13);
    Check(cv::imwrite(file.string(), wide), "16bit fixture");
    std::ofstream(root / (side ? "cam1" : "cam0") / "exposure.csv")
        << "# response: linear\n1000000000,1234567\n";
  }
  EurocReader wide(root, StereoImageMode::kRawModel);
  images = wide.Read(0);
  Check(std::abs(images.left_exposure_seconds - .001234567) < 1e-15 &&
            images.left_exposure_seconds == images.right_exposure_seconds,
        "exposure seconds");
  for (int y = 0; y < 480; ++y)
    for (int x = 0; x < 640; ++x)
      Check(images.left.at<unsigned char>(y, x) ==
                (static_cast<uint16_t>((y * 640 + x) * 13) >> 8),
            "16bit must truncate, not round");
  for (const char* bad : {"# wrong\n1000000000,1\n", "# response: linear\n",
                          "# response: linear\n1000000001,1\n",
                          "# response: linear\n1000000000,0\n",
                          "# response: linear\n1000000000,-1\n",
                          "# response: linear\n1000000000,1.5\n",
                          "# response: linear\n1000000000,1x\n",
                          "# response: linear\n1000000000,1\n1000000000,1\n"}) {
    std::ofstream(root / "cam0/exposure.csv") << bad;
    bool threw = false;
    try {
      EurocReader invalid(root, StereoImageMode::kRawModel);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Check(threw, "strict exposure validation");
  }
}
void MixedPhysicalModels(const std::filesystem::path& root) {
  using namespace keyframe;
  WriteCamera(root, 0, "equidistant");
  WriteCamera(root, 1, "radial-tangential");
  EurocReader raw(root, StereoImageMode::kRawModel);
  Check(raw.model()->rig().left().calibration().projection ==
                CameraProjection::kKannalaBrandt4 &&
            raw.model()->rig().right().calibration().projection ==
                CameraProjection::kRadTan,
        "raw per-camera physical models must remain independent");
  Check(!raw.Read(0).left.empty(), "mixed raw image read");
  bool rejected = false;
  try {
    EurocReader rectified(root);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  Check(rejected, "rectified mixed-family rejection must remain");
}

void IndexedMono8(const std::filesystem::path& root) {
  using namespace keyframe;
  WriteCamera(root, 0, "radial-tangential");
  // Two ROS Image payloads separated by other records. The reader may
  // seek backwards when the place graph requests an old exposure.
  const auto index = root / "cam0/data.csv";
  const auto file = root / "cam0/data.mono8";
  const std::string a(640 * 480, 'a'), b(640 * 480, 'b');
  std::ofstream(file, std::ios::binary) << "abc" << a << "other" << b;
  std::ofstream(index) << "1000000000,mono8:3\n1100000000,mono8:307208\n";
  StereoSequence input(root, StereoImageMode::kRawModel, true);
  Check(input.timestamps().size() == 2 && input.Read(1).left.at<uchar>(479, 639) == 'b' &&
            input.Read(0).left.at<uchar>(0, 0) == 'a' && input.Read(0).right.empty(),
        "indexed mono8 must preserve offsets and random access");
  for (const auto* invalid : {"-1", "+1", "9x", "307209", "18446744073709551615"}) {
    std::ofstream(index) << "1000000000,mono8:" << invalid << '\n';
    bool rejected = false;
    try {
      StereoSequence bad(root, StereoImageMode::kRawModel, true);
      bad.Read(0);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Check(rejected, "bad or truncated mono8 offset");
  }
}

}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("fixture path required");
    RateLimit();
    RawInput(argv[1]);
    MixedPhysicalModels(std::filesystem::path(argv[1]) / "mixed");
    IndexedMono8(std::filesystem::path(argv[1]) / "mono8");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
