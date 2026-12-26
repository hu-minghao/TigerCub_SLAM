#include <cmath>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "tiger_vslam/cross_keyframe_landmarks.h"
#include "tiger_vslam/gyro_rotation.h"
#include "tiger_vslam/imu.h"
#include "tiger_vslam/local_mapping_backend.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/rolling_shutter.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/stereo_input.h"
#include "tiger_vslam/stereo_pipeline_config.h"
#include "tiger_vslam/temporal_recovery.h"

namespace {
using namespace keyframe;
constexpr int64_t kTime = 1793172194706548000LL;
void Check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

std::shared_ptr<GyroRotation> Rotation(double rate, bool gap = false) {
  std::vector<ImuSample> samples;
  for (int i = -10; i <= 10; ++i) {
    if (gap && i >= -2 && i <= 2) continue;
    samples.push_back({kTime + i * 5000000, {rate, 0, 0}});
  }
  // Sensor x maps to the working camera's y axis.
  return std::make_shared<GyroRotation>(
      samples, Eigen::AngleAxisd(std::acos(-1.) / 2., Vector3::UnitZ())
                   .toRotationMatrix());
}

StereoFactorFactory Factory(const StereoSequence& source) {
  auto geometry = std::make_shared<StereoObservationGeometry>(
      source.camera(), source.physicalModel(), source.model(),
      source.leftGeometry(), source.rightGeometry());
  return StereoFactorFactory(source.camera(), geometry,
                             NewObservationSession());
}

void CheckGeometry(const StereoSequence& source, bool rs) {
  const auto f = Factory(source);
  Check(source.model()->maxLandmarkRange(.01) == 65., "metric stereo range changed");
  const Vector3 world(0, 0, .2);
  CameraPose a, b;
  b.translation.x() = -.025;
  const auto pixel = [&](const CameraPose& pose) {
    Eigen::Vector2d p;
    Check(source.model()->rig().ProjectLeft(pose.Transform(world), p),
          "projection");
    return cv::Point2f(p.x(), p.y());
  };
  const auto point = TriangulateCrossKeyframe(f, a, b, pixel(a), pixel(b));
  Check(point.has_value() == rs, "close-range and short-baseline limits");
  if (point) Check((point->world - world).norm() < 1e-5, "near point");
  b.translation.x() = -.005;
  Check(!TriangulateCrossKeyframe(f, a, b, pixel(a), pixel(b)),
        "insufficient baseline");
}

void CheckPoseRecovery(const StereoSequence& source, bool rs) {
  auto factory = std::make_shared<StereoFactorFactory>(Factory(source));
  ObservationPublisher publisher(factory->session(), factory->geometry(),
                                 factory->noise());
  StereoFrame frame;
  std::vector<Landmark> points;
  for (int i = 0; i < 24; ++i) {
    const Vector3 p(.07 * (i % 6 - 2), .08 * (i / 6 - 1), 1. + .05 * (i % 5));
    points.push_back({p});
    Eigen::Vector2d left, right;
    Check(source.model()->rig().ProjectLeft(p, left) &&
              source.model()->rig().ProjectRight(p, right),
          "stereo projection");
    // This disparity in the vertical residual cannot be absorbed by the pose.
    frame.observations.push_back({i,
                                  {float(left.x()), float(left.y())},
                                  float(right.x()),
                                  float(right.y() + (i % 2 ? 5 : -5))});
  }
  publisher.Stamp(frame);
  StereoOptimizer optimizer(source.camera(), factory);
  Check(optimizer.Track(frame, points) == rs,
        "only RS may retry with wider support");
  const auto& observation = frame.observations.front();
  Check(
      !factory->Inlier(frame.pose, observation, points[observation.point], 2.5),
      "tracking recovery changed the backend gate");
  frame.observations.resize(14);
  Check(!optimizer.Track(frame, points),
        "relaxed recovery must still require 15 observations");
}

void CheckWeakCorners(const StereoSequence& source) {
  // The normal candidate budget fills from one high-contrast object. A
  // textured but low-contrast surface remains visible to its right.
  cv::Mat image(480, 640, CV_8UC1, cv::Scalar(40));
  cv::Mat mask(image.size(), CV_8UC1, cv::Scalar(255));
  mask.colRange(560, image.cols).setTo(0);
  for (int y = 12; y < 464; y += 16)
    for (int x = 12; x < 624; x += 16)
      cv::rectangle(image, {x, y, 6, 6}, cv::Scalar(x < 300 ? 240 : 60), cv::FILLED);
  constexpr int target = 96;
  const std::vector<Observation> mapped{{0, {332, 332}}};
  StereoFrontend normal(source.camera(), false, nullptr, source.model());
  StereoFrontend weak(source.camera(), false, nullptr, source.model());
  normal.RefillTemporalCandidates(image, mapped, target, nullptr, mask);
  weak.RefillTemporalCandidates(image, mapped, target, nullptr, mask, true);
  const auto& global = normal.monoCandidates();
  const auto& spread = weak.monoCandidates();
  Check(global.size() == target && spread.size() == target, "corner budget changed");
  const auto surface = [](const auto& c) { return c.pixel.x > 320; };
  Check(std::none_of(global.begin(), global.end(), surface) &&
            std::count_if(spread.begin(), spread.end(), surface) >= 8,
        "weak unoccupied surface lost all its candidates");
  for (size_t i = 0; i < spread.size(); ++i) {
    const auto p = spread[i].pixel;
    if (i < 3 * target / 4)
      Check(p == global[i].pixel, "strong corner order changed");
    Check(p.x < 560 && cv::norm(p - mapped.front().pixel) > 8,
          "masked or already mapped pixel used");
    for (size_t j = 0; j < i; ++j)
      Check(cv::norm(p - spread[j].pixel) >= 8, "duplicate weak candidate");
  }
  // A textured foreground may supply plenty of features while every
  // background track is starved. Test before the count falls into recovery.
  std::vector<Observation> clustered;
  for (int y = 20; y < 420; y += 20)
    for (int x = 20; x < 100; x += 20)
      clustered.push_back({static_cast<int>(clustered.size()), {float(x), float(y)}});
  StereoFrontend dynamic(source.camera(), false, nullptr, source.model());
  dynamic.RefillTemporalCandidates(image, clustered, target, nullptr, mask, true, true);
  const auto& balanced = dynamic.monoCandidates();
  Check(balanced.size() == target &&
            std::count_if(balanced.begin(), balanced.end(), surface) >= target / 3,
        "strong foreground starved the rest of the image during dynamic tracking");
  for (const auto& c : balanced) {
    Check(c.pixel.x < 560, "dynamic refill ignored the camera mask");
    for (const auto& m : clustered)
      Check(cv::norm(c.pixel - m.pixel) > 8, "dynamic refill duplicated a mapped point");
  }

  StereoFrame active;
  active.id = 1;
  active.observations = clustered;
  const auto stereo = DetectStereoSeedCorners(image, active, target, {}, &mask, true, true);
  Check(stereo.size() == target &&
            std::count_if(stereo.begin(), stereo.end(), [](cv::Point2f p) {
              return p.x > 320;
            }) >= target / 3,
        "dynamic stereo seeds lost low-contrast background coverage");
  for (const auto& p : stereo)
    Check(p.x < 560, "stereo refill ignored the mask");

  // Some priority tracks will fail stereo verification. Do not spend
  // their backup slots while balancing the first set.
  const std::vector<MonoCandidate> pending{{1, {371.f, 200.f}}, {2, {431.f, 200.f}}};
  const auto reserve = DetectStereoSeedCorners(image, active, target, pending, &mask, true, true);
  Check(reserve.size() == target + pending.size(),
        "lost backup stereo slots when priority tracks have no depth");

  StereoFrontend flat(source.camera(), false, nullptr, source.model());
  image.setTo(60);
  flat.RefillTemporalCandidates(image, {}, target, nullptr, mask, true);
  Check(flat.monoCandidates().empty(), "blank surface produced synthetic features");
}

void CheckTemporalRecovery() {
  StereoRigCalibration cal{};
  cal.monocular = true;
  cal.image_mode = StereoImageMode::kRawModel;
  cal.left = {CameraProjection::kKannalaBrandt4, 640, 480,
              {300, 300, 320, 240}, {0., 0., 0., 0.}};
  StereoSequence raw(cal, {kTime, kTime + 20000000, kTime + 40000000},
                     [](int) { return StereoImages{}; });
  RollingShutterSpec spec;
  spec.left_row_delay_s = 38.04e-6;
  auto source = raw.WithRollingShutter(std::make_shared<RollingShutterModel>(
      spec, *raw.physicalModel(), *raw.model(), Rotation(0.)));
  CheckWeakCorners(source);
  auto factory = std::make_shared<StereoFactorFactory>(Factory(source));
  StereoConfig config;
  config.monocular = true;
  config.image_mode = cal.image_mode;
  config.rolling_shutter = true;
  LocalMappingBackend owner(source.camera(), config, factory->session(), factory);
  const auto proposal = [&](int id) {
    KeyframeProposal result;
    result.source = owner.CurrentToken();
    result.demand.requested = true;
    result.frame.id = id;
    result.frame.timestamp = kTime + id * 20000000;
    result.frame.pose.translation.x() = -.04 * id;
    result.exposure_seconds = {.002 + id * .001, 0};
    return result;
  };
  const auto pixel = [&](const Vector3& p) {
    Eigen::Vector2d q;
    Check(source.model()->rig().ProjectLeft(p, q), "invalid temporal projection");
    return cv::Point2f(q.x(), q.y());
  };
  // With a close-range seed, 100 visual units may be only 1 m.
  // A larger range must never substitute for parallax or verification.
  const auto distant = [&](double depth, double baseline, double scale) {
    const Vector3 x(0., 0., depth);
    CameraPose a, b;
    b.translation.x() = -baseline;
    return TriangulateCrossKeyframe(*factory, a, b, pixel(x), pixel(b.Transform(x)), scale);
  };
  Check(raw.model()->maxLandmarkRange(.01) == 65. &&
            raw.model()->maxLandmarkRange() == 65. &&
            !distant(100., 12., 0.) && !distant(100., .1, 0.) &&
            !distant(200., 24., 0.) && !distant(100., 12., .1) &&
            distant(100., 12., .01) && !distant(100., .1, .01) &&
            !distant(200., 24., .01) && !distant(160., 20., .02),
        "Monocular map units or geometric limits changed");
  for (int id = 0; id < 2; ++id) {
    auto p = proposal(id);
    for (int j = 0; j < 30; ++j) {
      const Vector3 x(.05 * (j % 6 - 3), .05 * (j / 6 + 2), .8);
      p.seeds.push_back({{-1, pixel(x)}, x});
    }
    owner.Process(owner.Admit(std::move(p)).ticket.value());
  }
  auto p = proposal(2);
  p.frame.status = "temporal_recovery";
  for (int j = 0; j < 15; ++j) {
    const Vector3 x(.045 * (j % 5 - 1), -.05 * (j / 5 + 1), .24);
    p.temporal_matches.push_back({0, pixel(x), pixel(p.frame.pose.Transform(x)), 1,
                                  pixel(owner.Read().frames[1].pose.Transform(x))});
  }
  auto insufficient = p;
  insufficient.temporal_matches.pop_back();
  Check(!owner.Admit(insufficient).ticket, "accepted a sparse temporal recovery");
  auto corrupt = p;
  corrupt.temporal_matches.front().current_pixel.y += 20;
  bool rejected = false;
  try {
    owner.Process(owner.Admit(std::move(corrupt)).ticket.value());
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected && owner.Read().points.size() == 60 &&
            owner.Read().frames[0].observations.size() == 30,
        "bad third view partially installed");
  owner.Process(owner.Admit(std::move(p)).ticket.value());
  Check(owner.Read().points.size() == 75 && owner.Read().frames.size() == 3,
        "near recovery failed");
  const auto& frames = owner.Read().frames;
  const auto& a = *frames[0].observations.back().binding;
  const auto& b = *frames[1].observations.back().binding;
  const auto& c = *frames[2].observations.back().binding;
  Check(a.track == b.track && b.track == c.track && a.group != b.group &&
            b.group != c.group && a.frame == 0 && b.frame == 1 && c.frame == 2 &&
            a.exposure_seconds[0] == .002 && b.exposure_seconds[0] == .003 &&
            c.exposure_seconds[0] == .004 && owner.Observers(74).size() == 3,
        "temporal observation identity, exposure or posting was lost");

  // The same middle image can supply real optical measurements for
  // different earlier visual hosts. It cannot be its own depth anchor.
  for (int id : {3, 4, 5}) {
    auto bridge = proposal(id);
    bridge.frame.status = "imu_bridge";
    owner.CommitOrdinary(bridge.frame, bridge.source);
  }
  auto mixed = proposal(6);
  mixed.frame.status = "temporal_recovery";
  Check(ValidTemporalHost(mixed.frame, 0, kTime) &&
            !ValidTemporalHost(mixed.frame, 0, mixed.frame.timestamp) &&
            !ValidTemporalHost(mixed.frame, 0, mixed.frame.timestamp - 500000001) &&
            !ValidTemporalHost(proposal(11).frame, 0, kTime),
        "Expired or future temporal recovery hosts must be rejected");
  const auto projected = [&](int id, const Vector3& x) {
    return pixel(owner.Read().frames[id].pose.Transform(x));
  };
  auto blind = mixed;
  for (int j = 0; j < 16; ++j) {
    const Vector3 x(.04 * (1 + j % 4), .015 * (j / 4 - 1.5), .32);
    const int host = j % 2;
    mixed.temporal_matches.push_back(
        {host, projected(host, x), pixel(mixed.frame.pose.Transform(x)), 5, projected(5, x)});
    blind.temporal_matches.push_back(
        {3, projected(3, x), pixel(blind.frame.pose.Transform(x)), 5, projected(5, x)});
  }
  rejected = false;
  try {
    owner.Process(owner.Admit(std::move(blind)).ticket.value());
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected && owner.Read().frames[5].observations.empty() &&
            owner.Read().points.size() == 75, "accepted two unobserved anchors");
  rejected = false;
  try {
    owner.Process(owner.Admit(mixed).ticket.value());
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected && owner.Read().frames[5].observations.empty() &&
            owner.Read().points.size() == 75, "a blind frame became a depth support");
  for (int j = 0; j < 16; ++j) {
    const Vector3 x(.04 * (1 + j % 4), .015 * (j / 4 - 1.5), .32);
    mixed.temporal_matches[j].support_frame = 2;
    mixed.temporal_matches[j].support_pixel = projected(2, x);
  }
  owner.Process(owner.Admit(std::move(mixed)).ticket.value());
  const auto& committed = owner.Read().frames;
  Check(committed[0].observations.size() == 53 && committed[1].observations.size() == 53 &&
            committed[3].observations.empty() && committed[4].observations.empty() &&
            committed[2].observations.size() == 31 &&
            committed[5].observations.empty() && committed[5].status == "imu_bridge" &&
            committed[6].observations.size() == 16 &&
            owner.Observers(75).size() == 3 && owner.Observers(90).size() == 3,
        "mixed visual hosts lost or duplicated a temporal measurement");
}

void CheckCorrection(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  cv::Mat ramp(145, 193, CV_8U);
  for (int x = 0; x < ramp.cols; ++x) ramp.col(x).setTo(x);
  const auto mask = dir / "mask.png";
  Check(cv::imwrite(mask.string(), ramp >= 96), "write mask");
  StereoRigCalibration cal{};
  cal.left = cal.right = {CameraProjection::kKannalaBrandt4,
                          193,
                          145,
                          {180, 180, 96, 72},
                          {0., 0., 0., 0.}};
  cal.body_from_right(0, 3) = .08;
  cal.image_mode = StereoImageMode::kRawModel;
  cal.mask_left = cal.mask_right = mask;
  StereoSequence source(cal, {kTime, kTime + 45000000}, [&](int) {
    StereoImages image;
    image.left = image.right = ramp;
    return image;
  });
  RollingShutterSpec spec;
  spec.left_row_delay_s = .0002;
  spec.right_row_delay_s = .0001;
  const auto corrected = [&](const std::shared_ptr<GyroRotation>& gyro) {
    return source.WithRollingShutter(std::make_shared<RollingShutterModel>(
        spec, *source.physicalModel(), *source.model(), gyro));
  };
  const auto gyro = Rotation(2.5);
  const auto reader = corrected(gyro);
  CheckGeometry(source, false);
  CheckGeometry(reader, true);
  CheckPoseRecovery(source, false);
  CheckPoseRecovery(reader, true);
  const auto first = reader.Read(0);
  Check(first.left.at<uchar>(72, 96) == 96, "principal row must not move");
  Check(first.left.at<uchar>(120, 96) == 92 &&
            first.left.at<uchar>(24, 96) == 100,
        "row rotation direction or magnitude");
  Check(first.right.at<uchar>(120, 96) == 94, "independent right row delay");
  Check(first.left_mask.at<uchar>(120, 97) == 0 &&
            first.right_mask.at<uchar>(120, 99) == 255,
        "mask remap");
  gyro->setTimeOffsetSeconds(.1);
  Check(cv::norm(reader.Read(0).left, first.left, cv::NORM_INF) == 0,
        "gyro ray offset changed reread pixels");
  for (const auto& unchanged :
       {source.Read(0), reader.Read(1), corrected(Rotation(0)).Read(0),
        corrected(Rotation(2.5, true)).Read(0)}) {
    Check(cv::norm(unchanged.left, ramp, cv::NORM_INF) == 0 &&
              cv::norm(unchanged.right, ramp, cv::NORM_INF) == 0 &&
              unchanged.left_mask.at<uchar>(120, 97) == 255,
          "GS, stationary, outside coverage or IMU gap");
  }

  for (int side : {0, 1}) {
    const auto camera = dir / ("cam" + std::to_string(side));
    std::filesystem::create_directories(camera);
    std::ofstream(camera / "sensor.yaml")
        << "row_delay: " << (side ? .0001 : .0002)
        << "\ntime_offset: -0.0171\n";
  }
  StereoConfig config;
  auto timing = ReadRollingShutterSpec(source, dir, config);
  Check(timing.left_row_delay_s == .0002 && timing.right_row_delay_s == .0001 &&
            timing.left_time_offset_s == -.0171,
        "camera metadata");
  config.rolling_shutter_row_delay_s = 38.04e-6;
  config.rolling_shutter_time_offset_s = 0.;
  timing = ReadRollingShutterSpec(source, dir, config);
  Check(timing.left_row_delay_s == 38.04e-6 &&
            timing.right_row_delay_s == 38.04e-6 &&
            timing.left_time_offset_s == 0.,
        "timing overrides");
  // The pair key is cam0 time. Rotate the cam1 central ray back by the
  // actual 5 ms exposure skew (2.5 rad/s * 180 px/rad * .005 s).
  std::ofstream(dir / "cam1/capture.csv")
      << "#pair_timestamp_ns,capture_timestamp_ns\n" << kTime << ','
      << kTime + 5000000 << '\n' << kTime + 45000000 << ','
      << kTime + 45000000 << '\n';
  spec = ReadRollingShutterSpec(source, dir, config);
  const auto skew = corrected(Rotation(2.5)).Read(0);
  Check(skew.left.at<uchar>(72, 96) == 96 && skew.right.at<uchar>(72, 96) == 94,
        "stereo exposure skew not corrected to cam0 centre");
  // Appending a future stationary interval cannot affect an earlier readout.
  spec.imu_csv = dir / "rates.csv";
  {
    std::ofstream rates(spec.imu_csv);
    for (int i = -10; i < 12; ++i)
      rates << kTime + i * 5000000 << ",0.5,0,0\n";
  }
  const auto prefix = LoadFrontendGyro(source, {}, spec);
  {
    std::ofstream rates(spec.imu_csv, std::ios::app);
    for (int i = 12; i < 420; ++i)
      rates << kTime + int64_t(i) * 5000000 << ",0.03,0,0\n";
  }
  const auto full = LoadFrontendGyro(source, {}, spec);
  Matrix3 a, b;
  Check(prefix->rotationAt(kTime, a) && full->rotationAt(kTime, b) &&
            a.isApprox(b, 1.e-12), "future gyro measurements changed an earlier frame");
  config.rolling_shutter_row_delay_s = 0.;
  try {
    ValidateStereoPipelineConfig(config);
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("zero row delay accepted");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Check(argc == 2, "missing test directory");
    CheckCorrection(argv[1]);
    CheckTemporalRecovery();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
