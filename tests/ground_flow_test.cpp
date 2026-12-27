#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "../src/optimization/vislam_ground_flow.h"
#include "../src/optimization/vislam_ground_calibration.h"

namespace {
using namespace keyframe;
using namespace keyframe::inertial;

void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void CheckHeightCalibration() {
  // Constant speed and even constant acceleration cannot distinguish a
  // camera height error from a small unknown tilt or accelerometer bias.
  constexpr int64_t dt_ns = 50000000;
  constexpr double dt = .05, height = 1.35;
  for (bool excited : {false, true}) {
    GroundCalibration calibration;
    double speed = .3;
    for (int i = 0; i < 1600; ++i) {
      const double accel = excited ? .45 * std::cos(.57 * (i + .5) * dt) : .04;
      const double average = speed + .5 * dt * accel;
      speed += dt * accel;
      Preintegration edge;
      edge.dt = dt;
      edge.velocity = dt * Vector3(accel - .042, .25, 9.78);
      edge.position = .5 * dt * edge.velocity;
      const Vector3 arm(.04, -.06, 0.);
      const Eigen::Vector2d flow = (Eigen::Vector2d(average, 0.) + arm.head<2>()) / height;
      calibration.Observe(i * dt_ns, (i + 1) * dt_ns, edge, arm, flow, 1.26);
    }
    if (excited)
      Require(std::abs(calibration.Height(1.26) - height) < .001,
              "motion calibration lost scale or scaled the metric lever");
    else
      Require(calibration.Height(1.26) == 1.26, "unobservable motion changed camera height");
  }
}

void CheckGround(const std::filesystem::path& root) {
  std::filesystem::create_directories(root / "imu0");
  std::ofstream(root / "imu0/sensor.yaml")
      << "T_BS: [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]\n"
         "gyroscope_noise_density: 0.0005\ngyroscope_random_walk: 0.000001\n"
         "accelerometer_noise_density: 0.008\naccelerometer_random_walk: 0.00005\n";
  constexpr int64_t start = 1700000000000000000LL;
  MonoRestStart rest;
  rest.begin_ns = start;
  rest.end_ns = start + 1000000000;
  rest.offset_ns = 24000000;
  rest.acceleration = Vector3(0, 0, 9.79);
  rest.gyro = Vector3(.001, -.002, .003);
  std::ofstream stream(root / "imu0/data.csv");
  for (int k = 0; k <= 600; ++k)
    stream << start + k * 10000000LL << ",0.001,-0.002,0.003,"
           << (k > 100 ? .4 : 0.) << ",0,9.79\n";
  stream.close();
  ImuData imu(root);
  CameraPose bc;
  bc.rotation << 0., 0., 1., -1., 0., 0., 0., -1., 0.;
  bc.translation = Vector3(.03, -.1, .03);
  const auto model = MakeCameraModel(
      {CameraProjection::kPinhole, 640, 360, {360., 360., 320., 180.}, {}});
  StereoConfig config;
  config.online_vislam = PreintegrationMethod::kTangent;
  GroundFlow flow(rest, bc, config);
  auto precise = rest;
  precise.gyro_mean_variance = 1.e-10;
  GroundFlow extended(precise, bc, config);
  auto noisy = rest;
  noisy.gyro_mean_variance = 1.e-6;
  GroundFlow short_baseline(noisy, bc, config);
  int first_extended = -1, first_short = -1;
  bool extended_baseline = false;
  cv::Mat image(360, 640, CV_8UC1), next;
  cv::RNG random(42);
  random.fill(image, cv::RNG::NORMAL, 110., 25.);
  cv::GaussianBlur(image, image, cv::Size(5, 5), 1.);
  int recovered = 0;
  const double height = 1.3;
  // At a stationary start, a subsequent forward translation d on a plane
  // below the optical axis maps (x,y) to (x,y)/(1 - d*y/height).
  cv::Matx33d k(360., 0., 320., 0., 360., 180., 0., 0., 1.);
  StereoFrame last;
  for (int i = 0; i < 48; ++i) {
    last.timestamp = rest.end_ns - rest.offset_ns + 800000000 + i * 50000000LL;
    const double speed = .4 * (.8 + .05 * i + .025 - .005);
    const auto stamp = last.timestamp + 50000000;
    auto h = cv::Matx33d::eye();
    h(2, 1) = -.05 * speed / height;
    cv::warpPerspective(image, next, k * h * k.inv(), image.size());
    const auto velocity = flow.Observe(imu, *model, last, image, next, stamp);
    if (extended.Observe(imu, *model, last, image, next, stamp) && first_extended < 0)
      first_extended = i;
    if (short_baseline.Observe(imu, *model, last, image, next, stamp) && first_short < 0)
      first_short = i;
    extended_baseline |= extended.refining_height();
    Require(!short_baseline.refining_height(), "uncertain gyro extended the inertial baseline");
    if (i < 5) Require(!velocity, "one interval cannot establish a height");
    if (velocity) {
      ++recovered;
      Require((velocity->metres_per_second - Eigen::Vector2d(speed, 0.)).norm() < .05 &&
                  velocity->sigma > 0 && velocity->sigma < .15,
              "incorrect planar velocity after startup");
    }
  }
  Require(recovered >= 17 && std::abs(flow.height() - height) < .06,
          "camera height was not recovered from IMU motion");
  Require(first_short > 0 && first_extended == first_short && extended_baseline &&
              !extended.refining_height() &&
              std::abs(extended.height() - height) < .06,
          "departure baseline did not respect inertial uncertainty");
  last.timestamp += 50000000;
  image.setTo(80);
  Require(!flow.Observe(imu, *model, last, image, image, last.timestamp + 50000000),
          "a textureless lower image cannot establish zero velocity");
  Require(!flow.Observe(imu, *model, last, next, next, last.timestamp + 900000000),
          "a long gap must not produce a ground velocity");

  // A slightly shrinking visual map during a turn. Only the camera
  // displacement is in visual units. The lever already has metric units.
  std::unordered_map<int, StereoFrame> frames;
  Vector3 body = Vector3::Zero();
  Matrix3 rotation = Matrix3::Identity();
  for (int i = 0; i <= 24; ++i) {
    const auto old = rotation;
    rotation = Eigen::AngleAxisd(.012 * i, Vector3::UnitZ()).toRotationMatrix();
    if (i) body += .05 * old.col(0);
    auto& f = frames[i];
    f.timestamp = start + i * 50000000LL;
    f.pose.rotation = (rotation * bc.rotation).transpose();
    f.pose.translation = -f.pose.rotation * (body + rotation * bc.translation) / 1.2;
    const Vector3 local = rotation.transpose() * old.col(0);
    f.ground_velocity = GroundVelocity{local.head<2>(), .04};
  }
  auto ratio = GroundScale(frames, 0, 24, bc);
  Require(ratio && std::abs(*ratio - 1.2) < .001, "lever arm scaled during ground refit");
  Require(!GroundScale(frames, 15, 24, bc), "short ground baseline supplied a scale");
  for (int i = 13; i <= 24; ++i) frames[i].ground_velocity->metres_per_second *= .5;
  Require(!GroundScale(frames, 0, 24, bc), "inconsistent ground halves approved a scale");
  for (auto& item : frames) item.second.ground_velocity->metres_per_second.setZero();
  Require(!GroundScale(frames, 0, 24, bc), "a stop supplied a new scale");
  frames.erase(18);
  Require(!GroundScale(frames, 0, 24, bc), "a gap in the local map supplied a scale");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    CheckHeightCalibration();
    CheckGround(argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
