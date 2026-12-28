#include <QApplication>
#include <QCheckBox>
#include <QImage>
#include <QPushButton>
#include <QWheelEvent>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "keyframe_raw_runtime_fixture.h"
#include "tiger_vslam/online_vislam.h"
#include "tiger_vslam/prior_map.h"
#include "tiger_vslam/runtime_controller.h"
#include "tiger_vslam/runtime_metrics.h"
#include "tiger_vslam/runtime_resources.h"
#include "tiger_vslam/runtime_views.h"

namespace {
using namespace keyframe;
void Check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void Metrics(const std::filesystem::path& directory) {
  std::filesystem::create_directories(directory / "cam0");
  std::filesystem::create_directories(directory /
                                      "state_groundtruth_estimate0");
  const auto coverage = directory / "state_groundtruth_estimate0/coverage.csv";
  std::filesystem::remove(coverage);
  const Matrix3 bc = Eigen::AngleAxisd(.3, Vector3::UnitX()).toRotationMatrix();
  const Vector3 lever(.1, .2, .05);
  std::ofstream calibration(directory / "cam0/sensor.yaml");
  calibration.precision(17);
  calibration << "T_BS:\n  data: [";
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) {
      if (r || c) calibration << ", ";
      calibration << (r == 3   ? (c == 3 ? 1.0 : 0.0)
                      : c == 3 ? lever[r]
                               : bc(r, c));
    }
  calibration << "]\n";
  calibration.close();
  std::ofstream truth(directory / "state_groundtruth_estimate0/data.csv");
  truth.precision(17);
  for (int i = 0; i <= 40; ++i)
    truth << 1000000000LL + i * 100000000LL << "," << i * .1
          << ",0,0," << (i == 7 ? 1.00022 : 1.) << ",0,0,0\n";
  truth.close();
  RuntimeEvaluator evaluator(directory);
  const Matrix3 alignment =
      Eigen::AngleAxisd(.7, Vector3::UnitZ()).toRotationMatrix();
  std::vector<RuntimePose> poses;
  // Include interpolation queries and out-of-coverage ends. A rigid transform
  // changes neither the RPE nor aligned ATE; the camera lever arm is nonzero.
  for (int i = -1; i <= 81; ++i) {
    const double t = i * .05;
    CameraPose pose;
    pose.rotation = (alignment * bc).transpose();
    pose.translation =
        -pose.rotation *
        (alignment * (Vector3(t, 0, 0) + lever) + Vector3(3, 4, 5));
    poses.push_back({1000000000LL + i * 50000000LL, pose, false});
  }
  const auto perfect = evaluator.Evaluate(poses);
  Check(perfect.covered == 81 && perfect.ate_valid,
        "A small reference quaternion norm error must not discard the sequence");
  const auto as_frames = [](const std::vector<RuntimePose>& trajectory) {
    std::vector<StereoFrame> frames;
    for (const auto& pose : trajectory) {
      StereoFrame frame;
      frame.id = static_cast<int>(frames.size());
      frame.timestamp = pose.timestamp;
      frame.pose = pose.pose;
      frames.push_back(std::move(frame));
    }
    return frames;
  };
  const auto corrected = as_frames(poses);
  Check(perfect.covered == 81 && perfect.pairs == 41,
        "Truth range and fixed 2-second timestamp association");
  Check(perfect.translation_cm < 1e-9 && perfect.rotation_deg < 1e-9 &&
            perfect.ate_cm < 1e-9,
        "Camera extrinsics, SLERP/linear interpolation, and SE3 alignment must "
        "agree");
  auto prefix = std::vector<RuntimePose>(poses.begin(), poses.begin() + 10);
  Check(evaluator.Evaluate(prefix).pairs == 0,
        "Less than two seconds must report no RPE pairs");
  for (auto& p : poses) {
    const double t = (p.timestamp - 1000000000LL) * 1e-9;
    const Vector3 center = p.pose.Center() + alignment * Vector3(.03 * t, 0, 0);
    p.pose.translation = -p.pose.rotation * center;
  }
  const auto drift = evaluator.Evaluate(poses);
  Check(std::abs(drift.translation_cm - 6) < 1e-8,
        "RPE must not fit away scale or drift");
  Check(drift.ate_cm > 1, "ATE must use rigid alignment without scale fitting");
  RuntimeRecorder vi(directory, true);
  for (const auto& p : poses) {
    const double t = (p.timestamp - 1000000000LL) * 1.e-9;
    GlobalPose global;
    global.timestamp_ns = p.timestamp;
    global.enu_from_body.translation = {8. + t, 5., 0.};
    vi.RecordOdometry(p.timestamp, {Matrix3::Identity(), {1.03 * t, 0., 0.}}, 0, global);
  }
  // A replacement at the same timestamp and a perfect terminal camera map
  // must not edit the first publication or fit away monocular VI scale.
  vi.RecordOdometry(poses[41].timestamp, {Matrix3::Identity(), {2., 0., 0.}});
  const auto final_vi = vi.Finish(corrected, {}, {});
  Check(final_vi->global_metrics && final_vi->global_metrics->covered == 81 &&
            final_vi->global_metrics->ate_cm < 1.e-7,
        "GNSS must retain its independent online body metrics");
  Check(final_vi->online_metrics && final_vi->online_metrics->covered == 81 &&
            final_vi->online_metrics->pairs == 41 &&
            std::abs(final_vi->online_metrics->translation_cm - 6.) < 1.e-8 &&
            std::abs(final_vi->online_metrics->ate_cm - drift.ate_cm) < 1.e-8 &&
            final_vi->metrics.ate_cm < 1.e-8,
        "VI must retain rigid body-frame online metrics across terminal refinement");
  RuntimeRecorder recorder(directory);
  recorder.RecordFinalLoopComparison(FinalLoopStatus::kCommitted,
                                     as_frames(poses), corrected);
  const auto comparison = recorder.Finish(corrected, {}, {});
  const auto& errors = comparison->final_loop_comparison;
  Check(errors.status == FinalLoopStatus::kCommitted && errors.before.ate_cm &&
            errors.after.ate_cm &&
            *errors.before.ate_cm > *errors.after.ate_cm &&
            errors.before.translation_cm && errors.after.translation_cm &&
            std::abs(*errors.before.translation_cm - 6) < 1e-8 &&
            *errors.after.translation_cm < 1e-9 &&
            comparison->before_refinement.size() == corrected.size(),
        "Final loop comparison must use exactly the supplied pre/post "
        "trajectories");
  auto accelerating = poses;
  for (auto& p : accelerating) {
    const double t = (p.timestamp - 1000000000LL) * 1e-9;
    const Vector3 center =
        p.pose.Center() + alignment * Vector3(.01 * t * t, 0, 0);
    p.pose.translation = -p.pose.rotation * center;
  }
  const auto cumulative = evaluator.Evaluate(accelerating);
  double squared = 0;
  Check(cumulative.translation_rmse.size() == 41,
        "Every valid 2-second pair contributes a cumulative RMSE point");
  for (size_t i = 0; i < cumulative.translation_rmse.size(); ++i) {
    const double error = 10 + .2 * i;
    squared += error * error;
    Check(std::abs(cumulative.translation_rmse[i].value -
                   std::sqrt(squared / (i + 1))) < 1e-8,
          "RMSE curve must accumulate squared errors rather than average their "
          "magnitudes");
    Check(cumulative.translation_rmse[i].seconds ==
              cumulative.translation_errors[i].seconds,
          "RMSE uses the same image-time axis as pair errors");
  }
  Check(std::abs(cumulative.translation_rmse.back().value -
                 cumulative.translation_cm) < 1e-12,
        "The final cumulative RMSE point equals the reported translation RMSE");
  for (auto& p : poses) {
    const auto center = p.pose.Center();
    p.pose.rotation =
        (alignment * bc *
         Eigen::AngleAxisd(.1 * (p.timestamp - 1000000000LL) * 1e-9,
                           Vector3::UnitZ())
             .toRotationMatrix())
            .transpose();
    p.pose.translation = -p.pose.rotation * center;
  }
  const auto rotated = evaluator.Evaluate(poses);
  Check(rotated.rotation_rmse.size() == rotated.rotation_errors.size() &&
            std::abs(rotated.rotation_rmse.back().value -
                     rotated.rotation_deg) < 1e-12,
        "Rotation curve endpoint equals the reported rotation RMSE");
  Check(rotated.rotation_deg > 5, "Rotation RPE must expose orientation drift");
  Check(RuntimeEvaluator(directory / "missing").Evaluate(poses).covered == 0,
        "Missing truth must stay N/A");
  {
    std::ofstream ranges(coverage);
    ranges << "start_ns,end_ns\n1000000000,1500000000\n3000000000,3500000000\n";
  }
  const auto segmented = RuntimeEvaluator(directory).Evaluate(poses, true);
  Check(
      segmented.covered == 22 && segmented.ate_valid && segmented.pairs == 0,
      "Final loop metrics exclude uncovered times and cross-segment RPE pairs");
  RuntimeRecorder segmented_recording(directory, true);
  const auto recorded = segmented_recording.Finish(corrected, {}, {});
  Check(recorded->metrics.covered == 22 && recorded->metrics.pairs == 0 &&
            recorded->metrics.truth_segment_starts == std::vector<size_t>{0, 11},
        "Runtime monocular accuracy must only score covered segments");
  std::vector<RuntimePose> disjoint;
  for (const auto& frame : corrected)
    disjoint.push_back({frame.timestamp, frame.pose, false});
  for (auto& sample : disjoint)
    if (sample.timestamp >= 3000000000LL)
      sample.pose.translation -= sample.pose.rotation * Vector3(0, 3, 0);
  const auto overlay = RuntimeEvaluator(directory).Evaluate(disjoint, true);
  Check(overlay.ate_cm > 10 && overlay.truth.size() == 22 &&
            (overlay.truth[11] - disjoint[41].pose.Center()).norm() < 1e-9,
        "Disjoint reference overlays must register locally while ATE retains global drift");
  std::filesystem::remove(coverage);
  {
    std::ofstream invalid(directory / "state_groundtruth_estimate0/data.csv",
                          std::ios::app);
    invalid << "5100000000,4.1,0,0,1.1,0,0,0\n";
  }
  Check(!RuntimeEvaluator(directory).Evaluate(poses).ate_valid,
        "Reject a malformed reference quaternion");
  const auto drive = directory / "drive";
  std::filesystem::create_directories(drive / "state_groundtruth_estimate0");
  std::filesystem::create_directories(drive / "cam0");
  std::filesystem::copy_file(directory / "cam0/sensor.yaml", drive / "cam0/sensor.yaml",
                             std::filesystem::copy_options::overwrite_existing);
  std::ofstream(drive / "kitti.json") << "{}\n";
  std::ofstream ref(drive / "state_groundtruth_estimate0/data.csv");
  std::vector<RuntimePose> moving;
  for (int i = 0; i < 45; ++i) {
    const auto t = 1000000000LL + 103600000LL * i;
    ref << t << ',' << i << ",0,0,1,0,0,0\n";
    moving.push_back({t, {Matrix3::Identity(), Vector3(-i, 0, 0)}, true});
  }
  ref.close();
  const auto kit = RuntimeEvaluator(drive).Evaluate(
      moving, false, false, RuntimeEvaluator::Target::kBody);
  Check(kit.pairs == 26 && kit.translation_cm < 1.e-6,
        "KITTI GUI should use the nearest exposure within half a camera period");
  // A position-only reference must not fabricate IMU attitude errors or
  // align different sides of a recording gap independently.
  const auto reference = directory / "rtk_trj.txt";
  {
    std::ofstream rtk(reference);
    rtk.precision(18);
    for (int i = 0; i < 45; ++i) {
      if (i >= 15 && i < 24) continue;
      rtk << (1. + i * .1036) << ' ' << (i < 24 ? i : i + 2)
          << " 0 0 0 0 0 1\n";
    }
  }
  RuntimeEvaluator rtk(drive, reference);
  const auto report = rtk.Evaluate(moving, true, true, RuntimeEvaluator::Target::kBody);
  Check(report.covered == 36 && report.truth_segment_starts.size() == 2 &&
            report.ate_cm > 90 && report.pairs == 0 &&
            report.truth_status.find("SE3") != std::string::npos &&
            (report.truth.back() - report.truth.front()).norm() > 45.9,
        "RTK is position only, with one metric alignment and no gap interpolation");
  Check(!rtk.Evaluate(moving).ate_valid, "camera scored against RTK antenna");
}
RuntimePose PoseAt(double seconds, const Vector3& center,
                   const Matrix3& rotation) {
  const Matrix3 inverse = rotation.transpose();
  return {
      1400000000000000000LL + static_cast<int64_t>(std::llround(seconds * 1e9)),
      {inverse, -inverse * center},
      false};
}
void MotionSummaries() {
  Check(!SummarizeMotion({}).pose_valid, "Empty history has no current pose");
  const Matrix3 orientation = (Eigen::AngleAxisd(.4, Vector3::UnitZ()) *
                               Eigen::AngleAxisd(-.3, Vector3::UnitY()) *
                               Eigen::AngleAxisd(.2, Vector3::UnitX()))
                                  .toRotationMatrix();
  auto one = SummarizeMotion({PoseAt(0, Vector3(1, 2, 3), orientation)});
  Check(one.pose_valid && !one.interval_valid &&
            (one.position - Vector3(1, 2, 3)).norm() < 1e-12,
        "A current pose is valid before one-second motion is available");
  const double degrees = 180 / std::acos(-1.0);
  Check((one.rpy_degrees - Vector3(.2, -.3, .4) * degrees).norm() < 1e-10,
        "RPY uses camera-to-world ZYX rotation, not its inverse");
  std::vector<RuntimePose> poses;
  for (double t : {0.0, .5, 1.5, 2.0})
    poses.push_back(
        PoseAt(t, Vector3(t, 0, 0),
               Eigen::AngleAxisd(.4 * t, Vector3::UnitZ()).toRotationMatrix()));
  auto motion = SummarizeMotion(poses);
  Check(motion.interval_valid && std::abs(motion.path_m - 2) < 1e-10 &&
            std::abs(motion.displacement_m - 2) < 1e-10 &&
            std::abs(motion.speed_mps - 1) < 1e-10 &&
            std::abs(motion.rotation_degrees - .8 * degrees) < 1e-9,
        "Nonuniform timestamps need position/SLERP interpolation at the exact "
        "two-second boundary");
  poses = {PoseAt(0, {0, 0, 0}, Matrix3::Identity()),
           PoseAt(.5, {1, 0, 0}, Matrix3::Identity()),
           PoseAt(1, {1, 1, 0}, Matrix3::Identity()),
           PoseAt(1.5, {0, 1, 0}, Matrix3::Identity()),
           PoseAt(2, {0, 0, 0}, Matrix3::Identity())};
  motion = SummarizeMotion(poses);
  Check(std::abs(motion.path_m - 4) < 1e-10 && motion.displacement_m < 1e-10,
        "Two-second traveled distance must distinguish a closed path from zero "
        "net displacement");
  poses = {PoseAt(0, {0, 0, 0},
                  Eigen::AngleAxisd(179 / degrees, Vector3::UnitZ())
                      .toRotationMatrix()),
           PoseAt(2, {0, 0, 0},
                  Eigen::AngleAxisd(-179 / degrees, Vector3::UnitZ())
                      .toRotationMatrix())};
  Check(std::abs(SummarizeMotion(poses).rotation_degrees - 2) < 1e-10,
        "Relative rotation must cross the yaw branch cut without reporting 358 "
        "degrees");
  const Matrix3 singular =
      (Eigen::AngleAxisd(.6, Vector3::UnitZ()) *
       Eigen::AngleAxisd(std::acos(-1.0) / 2, Vector3::UnitY()) *
       Eigen::AngleAxisd(.2, Vector3::UnitX()))
          .toRotationMatrix();
  const Vector3 rpy =
      SummarizeMotion({PoseAt(0, {0, 0, 0}, singular)}).rpy_degrees / degrees;
  const Matrix3 reconstructed = (Eigen::AngleAxisd(rpy.z(), Vector3::UnitZ()) *
                                 Eigen::AngleAxisd(rpy.y(), Vector3::UnitY()) *
                                 Eigen::AngleAxisd(rpy.x(), Vector3::UnitX()))
                                    .toRotationMatrix();
  Check((reconstructed - singular).norm() < 1e-8,
        "RPY must remain a valid convention at gimbal lock");
}
void StalledImuDisplay() {
  ImuDisplayQueue display;
  ImuOdometrySample sample{};
  for (int i = 0; i < 5000; ++i) {
    sample.reference_frame = i;
    display.Post(sample, 0);
  }
  const auto packets = display.Take();
  Check(packets.size() == 512 && packets.front().reference_frame == 4488 &&
            packets.back().reference_frame == 4999 && display.Take().empty(),
        "A stalled display should keep only the most recent IMU packets");
  display.Post(sample, 0);
  display.Reset(1);
  display.Post(sample, 0);
  Check(display.Take().empty(), "Old IMU segment reappeared after restart");
  display.Post(sample, 1);
  Check(display.Take().size() == 1, "Fresh segment not displayed");
}
void ImuLayerDrawing() {
  TrajectoryView view(nullptr, true);
  view.resize(760, 480);
  auto snapshot = std::make_shared<RuntimeSnapshot>();
  snapshot->trajectory = {{1, {}, true, 1},
                          {2, {Matrix3::Identity(), {-2, 0, 0}}, false, 2}};
  view.SetSnapshot(snapshot);
  auto* toggle = view.findChild<QCheckBox*>("imuLayerControl");
  Check(toggle && toggle->isChecked(), "Missing IMU layer control");
  const auto grab = [&] { return view.grab().toImage().copy(110, 20, 630, 390); };
  const auto empty = grab();
  ImuOdometrySample a{}, b{};
  a.reference_frame = 1;
  b.reference_frame = 2;
  a.reference_from_body.translation.y() = .2;
  view.AppendImu({a, b}, 0);
  const auto connected = grab();
  Check(empty != connected, "No 3D IMU path");
  toggle->setChecked(false);
  Check(empty == grab(), "IMU layer still visible");
  toggle->setChecked(true);
  view.AppendImu({}, 1);
  Check(empty == grab(), "Previous IMU trajectory survived restart");
  b.segment = 2;
  view.AppendImu({a, b}, 0);
  Check(connected != grab(), "Connected IMU poses across a tracking gap");
}
void LandmarkLayerDrawing() {
  TrajectoryView view;
  view.resize(760, 480);
  auto snapshot = std::make_shared<RuntimeSnapshot>();
  snapshot->trajectory = {PoseAt(0, {-3, 0, 0}, Matrix3::Identity()),
                          PoseAt(1, {3, 0, 0}, Matrix3::Identity())};
  snapshot->map = {{{-1, 1, 1}, LandmarkState::kConfirmed,
                    LandmarkObservationRole::kMapOnly},
                   {{1, 1, 1}, LandmarkState::kConfirmed,
                    LandmarkObservationRole::kCurrentMono}};
  view.SetSnapshot(snapshot);
  const auto grab = [&] { return view.grab().toImage().copy(140, 70, 600, 320); };
  const auto mono = grab();
  auto changed = std::make_shared<RuntimeSnapshot>(*snapshot);
  changed->map[1].role = LandmarkObservationRole::kCurrentStereo;
  view.SetSnapshot(changed);
  const auto stereo = grab();
  Check(stereo != mono, "Mono and stereo observations need distinct markers");
  changed = std::make_shared<RuntimeSnapshot>(*changed);
  changed->map[0].state = LandmarkState::kRetired;
  view.SetSnapshot(changed);
  Check(stereo != grab(), "A map state change must refresh the landmark marker");
}

void TrajectoryGridDrawing() {
  TrajectoryView view;
  view.resize(520, 360);
  view.show();
  const QRect grid_region(0, 90, 520, 52);
  const auto before = view.grab().toImage().copy(grid_region);
  const QPointF mouse(260, 180);
  QWheelEvent zoom(mouse, view.mapToGlobal(mouse.toPoint()), QPoint(),
                   QPoint(0, 480), Qt::NoButton, Qt::NoModifier,
                   Qt::NoScrollPhase, false);
  QApplication::sendEvent(&view, &zoom);
  Check(before != view.grab().toImage().copy(grid_region),
        "The empty 3D view displays a metric grid that responds to zoom");
  auto* fit = view.findChild<QPushButton*>("fitTrajectoryButton");
  Check(fit && fit->parentWidget() == &view && fit->isVisible() &&
            fit->geometry().bottom() < grid_region.top(),
        "Fit is accessible in the 3D view header");
  fit->click();
  Check(before == view.grab().toImage().copy(grid_region),
        "The embedded Fit button restores the original view scale");

  auto snapshot = std::make_shared<RuntimeSnapshot>();
  snapshot->trajectory = {PoseAt(0, {-3, 0, 0}, Matrix3::Identity()),
                          PoseAt(1, {3, 0, 0}, Matrix3::Identity())};
  view.SetSnapshot(snapshot);
  const QRect scene(130, 90, view.width() - 130, view.height() - 155);
  const auto overview = view.grab().toImage().copy(scene);
  auto* follow = view.findChild<QCheckBox*>("followCameraControl");
  Check(follow && !follow->isChecked(), "Follow control starts unchecked");
  follow->click();
  fit->click();
  Check(!follow->isChecked(), "Fitting explicitly exits camera-follow mode");
  view.SetSnapshot(std::make_shared<RuntimeSnapshot>(*snapshot));
  Check(overview == view.grab().toImage().copy(scene),
        "A subsequent frame preserves the fitted overview");
  follow->click();
  Check(overview != view.grab().toImage().copy(scene),
        "Enabling follow recenters on the camera immediately");
}
void CameraOrientationMarkerDrawing() {
  TrajectoryView view;
  view.resize(520, 360);
  view.show();
  const auto marker = [&](const Matrix3& rotation) {
    auto snapshot = std::make_shared<RuntimeSnapshot>();
    snapshot->trajectory.push_back(PoseAt(0, Vector3::Zero(), rotation));
    view.SetSnapshot(snapshot);
    const auto image = view.grab().toImage();
    QPointF total;
    int count = 0;
    for (int y = 90; y < image.height() - 63; ++y)
      for (int x = 130; x < image.width(); ++x) {
        const auto c = image.pixelColor(x, y);
        if (c.red() >= 245 && c.green() >= 230 && c.blue() >= 145) {
          total += QPointF(x, y);
          ++count;
        }
      }
    Check(count > 3, "The camera front face shows a filled orientation square");
    return total / count;
  };
  const auto upright = marker(Matrix3::Identity());
  const auto inverted = marker(
      Eigen::AngleAxisd(std::acos(-1.0), Vector3::UnitZ()).toRotationMatrix());
  Check(std::hypot(inverted.x() - upright.x(), inverted.y() - upright.y()) > 8,
        "The front-face orientation marker follows the camera roll");
}
void ProcessUsage() {
  ProcessResourceSampler sampler;
  const auto first = sampler.Sample();
#ifdef __linux__
  Check(first.memory_valid && first.rss_mib > 0 &&
            first.peak_mib >= first.rss_mib,
        "Read the running process resident and peak memory");
  Check(!first.cpu_valid,
        "CPU usage requires a time delta, not a fabricated initial zero");
  const auto begin = std::chrono::steady_clock::now();
  const auto cpu = std::clock();
  volatile double work = 0;
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
             .count() < 1.1)
    work += std::sin(work + .1);
  const double used = double(std::clock() - cpu) / CLOCKS_PER_SEC;
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
  const auto current = sampler.Sample();
  Check(current.cpu_valid &&
            std::abs(current.cpu_percent - 100 * used / elapsed) < 6,
        "Process CPU usage must agree with an independent process clock");
  Check(sampler.Sample().cpu_percent == current.cpu_percent,
        "Sub-second calls must reuse the cached resource sample");
#else
  Check(!first.cpu_valid && !first.memory_valid,
        "Unavailable process metrics stay N/A");
#endif
}
void HistoryAndDrawing() {
  FeatureHistory history;
  StereoFrame frame;
  frame.timestamp = 1000000000;
  frame.observations = {{7, {40, 40}, 30, 40}};
  FrameDiagnostics d;
  auto f = history.Update(frame, d);
  Check(f[0].age_seconds == 0 && f[0].state == FeatureState::kNew,
        "New features start at zero age");
  for (int i = 1; i <= 15; ++i) {
    frame.id = i;
    frame.timestamp += 50000000;
    frame.observations[0].pixel.x += 1;
    f = history.Update(frame, d);
  }
  Check(std::abs(f[0].age_seconds - .75) < 1e-12 && f[0].tail.size() == 10,
        "Age uses image time, while tails use ten frames");
  ++frame.id;
  frame.timestamp += 50000000;
  d.candidates = frame.observations;
  frame.observations.clear();
  f = history.Update(frame, d);
  Check(f.size() == 1 && f[0].state == FeatureState::kRejected,
        "Rejected PnP candidate must not count as active");
  ++frame.id;
  frame.timestamp += 50000000;
  d.candidates.clear();
  frame.observations = {{7, {50, 40}, 40, 40}};
  f = history.Update(frame, d);
  Check(f[0].age_seconds == 0, "Reappearing IDs must reset continuous age");
  auto s = std::make_shared<RuntimeSnapshot>();
  s->images = {cv::Mat(100, 120, CV_8U, cv::Scalar(73)),
               cv::Mat(100, 120, CV_8U, cv::Scalar(83))};
  s->features = f;
  const auto left = s->images.left.clone(), right = s->images.right.clone();
  FeatureView view(false);
  view.resize(600, 400);
  view.SetSnapshot(s);
  view.show();
  Check(!view.grab().isNull(), "Feature panel renders offscreen");
  view.SetAgeMaximum(1);
  view.grab();
  Check(cv::norm(left, s->images.left) == 0 &&
            cv::norm(right, s->images.right) == 0,
        "Drawing must never contaminate LK input images");
  Check(AgeColor(0, 5) != AgeColor(2.5, 5) && AgeColor(5, 5) == AgeColor(30, 5),
        "Age colors vary continuously and saturate");
}
void RawImageSnapshot(const std::filesystem::path& directory) {
  RawRuntimeFixture(directory);
  EurocReader reader(directory, StereoImageMode::kRawModel);
  RuntimeRecorder recorder(directory);
  recorder.Start(reader, 1);
  auto images = reader.Read(0);
  images.left_exposure_seconds = .012;
  images.right_exposure_seconds = .018;
  StereoFrame frame;
  frame.timestamp = reader.timestamps().front();
  frame.pose.rotation =
      Eigen::AngleAxisd(.3, Vector3::UnitX()).toRotationMatrix();
  frame.pose.translation = {1, 2, 3};
  frame.observations = {{7, {40, 40}, 30, 55}, {8, {32, 38}}};
  FrameDiagnostics diagnostics;
  diagnostics.correction.applied = true;
  diagnostics.correction.epoch = 11;
  diagnostics.correction.global_loop_closures = 2;
  diagnostics.global_pose.emplace();
  diagnostics.global_pose->body_geodetic = {48.98, 8.39, 101.};
  diagnostics.global_pose->coasting = true;
  const std::vector<LandmarkDisplaySample> display{
      {7, {1, 0, 4}, LandmarkState::kConfirmed},
      {8, {2, 0, 4}, LandmarkState::kCandidate},
      {9, {3, 0, 4}, LandmarkState::kDormant},
      {10, {4, 0, 4}, LandmarkState::kRetired}};
  const auto snapshot =
      recorder.Frame(images, {frame}, {}, {0}, diagnostics, display);
  Check(snapshot->global_pose && snapshot->global_pose->coasting &&
            snapshot->global_pose->body_geodetic.z() == 101., "GNSS display snapshot");
  const auto& map = snapshot->map;
  Check(map.size() == 4 && map[0].state == LandmarkState::kConfirmed &&
            map[0].role == LandmarkObservationRole::kCurrentStereo &&
            map[1].state == LandmarkState::kCandidate &&
            map[1].role == LandmarkObservationRole::kCurrentMono &&
            map[2].state == LandmarkState::kDormant &&
            map[2].role == LandmarkObservationRole::kMapOnly &&
            map[3].state == LandmarkState::kRetired,
        "Map snapshot must preserve lifecycle and current mono/stereo roles");
  Check(snapshot->correction.applied && snapshot->correction.epoch == 11 &&
            snapshot->correction.global_loop_closures == 2,
        "Runtime snapshot must consume the commit correction value");
  Check(snapshot->image_mode == StereoImageMode::kRawModel,
        "Recorder must publish selected sensor image mode");
  {
    RuntimeRecorder live(directory, true);
    live.Start(reader, 2);
    auto a = frame, b = frame;
    a.pose = {};
    a.observations.clear();
    b.id = 1;
    b.timestamp += 50000000;
    b.pose = {};
    b.pose.translation.x() = -2.;
    auto solution = std::make_shared<ViMapSolution>();
    const CameraPose update{Matrix3::Identity(), {0., 1., 0.}};
    solution->knots = {{a.timestamp, {}}, {b.timestamp, update}};
    const auto origin = std::make_shared<ViMapUpdate>();
    const auto revision = std::make_shared<ViMapUpdate>(
        ViMapUpdate{0, {}, {}, update, solution});
    const CameraPose rig{Matrix3::Identity(), {.2, 0., 0.}};
    auto first_prior = std::make_shared<PriorMapPose>();
    first_prior->timestamp_ns = a.timestamp;
    first_prior->state = PriorMapPose::State::kTracking;
    first_prior->map_from_body.translation = Vector3(10.,0.,0.);
    live.RecordOdometry(a.timestamp, {}, 0, {}, rig, .5, origin, first_prior);
    auto second_prior = std::make_shared<PriorMapPose>(*first_prior);
    second_prior->timestamp_ns = b.timestamp;
    second_prior->map_from_body.translation = Vector3(11.2,.1,0.);
    live.RecordOdometry(b.timestamp, {Matrix3::Identity(), {1., 0., 0.}}, 1, {}, rig, .5,
                        revision, second_prior);
    FrameDiagnostics d;
    d.online_pose.emplace().vi_map = revision;
    d.online_pose->prior_map = second_prior;
    auto vi = live.Frame(images, {a, b}, {}, {0}, d,
        {{1, {0., 0., 4.}, {}, a.timestamp, {0., 0., 4.}},
         {2, {2., 0., 4.}, {}, b.timestamp, {0., 0., 4.}}});
    Check(vi->prior_track.size() == 2 && vi->scene_from_prior &&
              vi->scene_from_prior->translation.isApprox(Vector3(-10.,0.,0.)) &&
              vi->prior_track.back().position.isApprox(Vector3(1.2,.1,0.)),
          "the prior cloud must not follow later VI drift");
    Check(vi->live_vi_map && !vi->relative_scale &&
              vi->trajectory.back().pose.Center().isApprox(Vector3(1.2, 1., 0.)) &&
              vi->map[0].position.isApprox(Vector3(.2, 0., 2.)) &&
              vi->map[1].position.isApprox(Vector3(1.2, 1., 2.)),
          "VI global display must use the host exposure and metric camera lever");
    RuntimeBaseline baseline;
    baseline.transform.keep_live_vi = true;
    const auto end = live.Finish({a, b}, {}, {0}, {}, baseline);
    Check(end->live_vi_map && end->before_refinement.empty() &&
              end->trajectory.back().pose.Center().isApprox(Vector3(1.2, 1., 0.)),
          "an online-only finish switched to an unrelated local map");
  }
  {
    // Nonzero, varying td, a rotating lever and an exact time support
    // boundary distinguish camera poses from sensor-clock body positions.
    const auto ref = directory / "body-reference.txt";
    std::ofstream file(ref);
    file.precision(21);
    std::vector<StereoFrame> frames;
    for (int i = 0; i < 6; ++i) {
      auto& f = frames.emplace_back();
      f.id = i;
      f.timestamp = frame.timestamp + i * 50000000LL;
      file << (f.timestamp + 12000000 + i * 1000000) * 1.e-9L << ' '
           << i << ' ' << i * i << " 0\n";
    }
    file.close();
    RuntimeRecorder live(directory, true, ref);
    live.Start(reader, 6);
    const CameraPose rig{Matrix3::Identity(), {.4, -.1, 0.}};
    FrameDiagnostics diagnostics;
    for (auto& f : frames) {
      const int i = f.id;
      const CameraPose body{Eigen::AngleAxisd(.35 * i, Vector3::UnitZ()).toRotationMatrix(),
                            Vector3(i, i * i, 0.)};
      f.pose = Inverse(Compose(body, rig));
      auto update = std::make_shared<ViMapUpdate>();
      update->camera_offset_ns = 12000000 + i * 1000000;
      live.RecordOdometry(f.timestamp, body, i, {}, rig, 1., update);
      diagnostics.online_pose.emplace().vi_map = update;
    }
    const auto view = live.Frame(images, frames, {}, {}, diagnostics, {});
    Check(view->metrics.covered == 6 && view->metrics.ate_cm < 1.e-6 &&
              view->vi_global_metrics && view->vi_global_metrics->covered == 6 &&
              view->vi_global_metrics->ate_cm < 1.e-6,
          "RTK overlay omitted camera time offset or used camera centre");
    const auto end = live.Finish(frames, {}, {}, {}, {});
    Check(end->metrics.covered == 6 && end->metrics.ate_cm < 1.e-6,
          "RTK terminal score uses a different lever or clock");
  }
  Check(snapshot->images.left_exposure_seconds == .012 &&
            snapshot->images.right_exposure_seconds == .018,
        "Raw snapshot must preserve both camera exposure values");
  const auto left = images.left.clone(), right = images.right.clone();
  images.left.setTo(0);
  images.right.setTo(0);
  Check(
      cv::norm(snapshot->images.left, left) == 0 &&
          cv::norm(snapshot->images.right, right) == 0 &&
          snapshot->trajectory[0].pose.rotation.isApprox(frame.pose.rotation) &&
          snapshot->trajectory[0].pose.translation.isApprox(
              frame.pose.translation),
      "Raw snapshot must own original pixels and preserve physical cam0 pose");
  Check(snapshot->features[0].right.y == 55,
        "Raw snapshot must retain true nonhorizontal stereo observation");
  FeatureView view(true);
  view.resize(1000, 500);
  view.SetSnapshot(snapshot);
  view.show();
  const auto nonhorizontal = view.grab().toImage();
  auto horizontal = std::make_shared<RuntimeSnapshot>(*snapshot);
  horizontal->features[0].right.y = 40;
  view.SetSnapshot(horizontal);
  Check(nonhorizontal != view.grab().toImage(),
        "Stereo rendering must use independent right-image row");
}
void AssociationsAndDrawing() {
  auto make_frame = [](int id, std::initializer_list<int> points,
                       bool keyframe) {
    StereoFrame frame;
    frame.id = id;
    frame.keyframe = keyframe;
    for (int point : points)
      frame.observations.push_back({point, {10.f, 10.f}, 5.f, 10.f});
    return frame;
  };
  std::vector<StereoFrame> frames;
  frames.push_back(make_frame(0, {1, 2, 3}, true));
  frames.push_back(make_frame(10, {2, 3, 4}, true));
  frames.push_back(make_frame(20, {3, 4, 5}, true));
  frames.push_back(make_frame(30, {1, 2, 5}, false));
  auto links = BuildRuntimeAssociations(frames, {0, 1, 2});
  Check(links.keyframe_nodes == 3 && links.keyframe_edges.size() == 3,
        "Three keyframes with shared points must produce three covisibility "
        "edges");
  const auto find = [&](int from, int to) {
    for (const auto& edge : links.keyframe_edges)
      if (edge.from == from && edge.to == to) return edge.shared;
    return 0;
  };
  Check(find(0, 10) == 2 && find(10, 20) == 2 && find(0, 20) == 1,
        "Covisibility weight must equal the number of shared map points");
  Check(links.current_links == 3 && links.current_edges.size() == 3 &&
            links.max_shared == 2,
        "Current frame associations must count links to matched keyframes");
  Check(BuildRuntimeAssociations({}, {}).keyframe_edges.empty(),
        "Empty maps must not create associations");
  auto limited = BuildRuntimeAssociations(frames, {0, 1, 2}, 2);
  Check(limited.keyframe_nodes == 2,
        "The keyframe cap must retain only the most recent nodes");
  auto flagged = BuildRuntimeAssociations(frames, {});
  Check(flagged.keyframe_nodes == 3,
        "Keyframe flags are the fallback when the index list is empty");

  auto snapshot = std::make_shared<RuntimeSnapshot>();
  snapshot->trajectory = {PoseAt(0, {-2, 0, 0}, Matrix3::Identity()),
                          PoseAt(1, {0, 1, 0}, Matrix3::Identity()),
                          PoseAt(2, {2, 0, 0}, Matrix3::Identity())};
  snapshot->trajectory[0].frame = 0;
  snapshot->trajectory[1].frame = 10;
  snapshot->trajectory[2].frame = 20;
  for (auto& pose : snapshot->trajectory) pose.keyframe = true;
  snapshot->associations = links;
  TrajectoryView view;
  view.resize(500, 400);
  view.SetSnapshot(snapshot);
  view.show();
  auto* option = view.findChild<QCheckBox*>("associationsControl");
  Check(option && option->isChecked(),
        "The embedded association toggle starts on");
  const QRect scene(0, 90, view.width(), view.height() - 90);
  const auto with = view.grab().toImage().copy(scene);
  option->click();
  const auto without = view.grab().toImage().copy(scene);
  Check(without != with,
        "The association toggle must render covisibility and current links");
}

void LoopAndBarDrawing() {
  auto snapshot = std::make_shared<RuntimeSnapshot>();
  LoopEvent candidate;
  candidate.reference = 3;
  candidate.current = 40;
  candidate.stage = "query";
  candidate.score = .2;
  candidate.matches = 20;
  candidate.inliers = 8;
  LoopEvent accepted = candidate;
  accepted.stage = "committed";
  accepted.accepted = true;
  accepted.score = .8;
  accepted.matches = 60;
  accepted.inliers = 45;
  accepted.correction_m = .21;
  accepted.correction_rad = .02;
  accepted.fusion_status = LoopFusionStatus::kCommitted;
  snapshot->loop_history = {candidate, accepted};
  snapshot->latest_loop = accepted;
  snapshot->accepted_loops = 1;
  LoopView loop;
  loop.resize(520, 190);
  loop.SetSnapshot(snapshot);
  loop.show();
  Check(!loop.grab().isNull(), "Loop history and latest event must render");
  MetricBar bar("路程", "m", QColor("#35dfcd"));
  bar.resize(200, 28);
  bar.SetValue(3.272, 4, true);
  bar.show();
  Check(bar.grab().toImage().pixelColor(0, 0).lightness() < 70,
        "Motion gauge must paint its own dark background");

  MetricPlot rpe("2 s RPE", "cm", 2);
  rpe.resize(310, 140);
  const std::vector<PlotSample> errors{{0, .56}, {3.9, .56}};
  rpe.SetSamples(errors);
  rpe.show();
  const auto chart = rpe.grab().toImage();
  bool uses_upper_half = false;
  for (int y = 30; y < chart.height() / 2; ++y) {
    const auto color = chart.pixelColor(chart.width() / 2, y);
    uses_upper_half |= color.blue() > 135 && color.red() < 100;
  }
  Check(uses_upper_half, "Small RPE must use the available vertical range");

  snapshot->loop_match.reference = 3;
  snapshot->loop_match.current = 40;
  snapshot->loop_match.valid = true;
  snapshot->loop_match.reference_image =
      cv::Mat(120, 160, CV_8U, cv::Scalar(60));
  snapshot->loop_match.current_image =
      cv::Mat(120, 160, CV_8U, cv::Scalar(120));
  snapshot->loop_match.matches = {{20, 30, 30, 40}, {100, 80, 110, 90}};
  LoopMatchView match;
  match.resize(520, 200);
  match.SetSnapshot(snapshot);
  match.show();
  Check(!match.grab().isNull(),
        "Reference/current loop images and inlier links must render");
}

void AcceptedLoopSnapshotsAndSegments() {
  RuntimeRecorder recorder("missing-runtime-dataset");
  LoopEvent rejected;
  rejected.reference = 3;
  rejected.current = 12;
  rejected.stage = "rejected";
  rejected.reason = "geometry_rejected";
  auto first = recorder.Loop(rejected);
  Check(first->accepted_loops == 0 && first->loop_edges.empty(),
        "Rejected loop events must not add accepted edges");

  LoopEvent accepted = rejected;
  accepted.accepted = true;
  accepted.stage = "committed";
  accepted.reason = "accepted";
  accepted.inliers = 42;
  accepted.correction_m = .25;
  accepted.match_pixels = {{1, 2, 3, 4}};
  auto second = recorder.Loop(accepted);
  Check(second->accepted_loops == 1 && second->loop_edges.size() == 1 &&
            second->latest_loop.inliers == 42,
        "Accepted loop events must publish one owned edge and latest metrics");
  Check(first->loop_history.size() == 1 && second->loop_history.size() == 2 &&
            second->loop_history.back().accepted &&
            second->loop_history.back().match_pixels.size() == 1,
        "Loop history must retain rejected candidates and accepted closures");
  Check(first->accepted_loops == 0 && first->loop_edges.empty(),
        "Publishing a loop must not mutate an older runtime snapshot");
  auto duplicate = recorder.Loop(accepted);
  Check(duplicate->accepted_loops == 1 && duplicate->loop_edges.size() == 1,
        "Repeated accepted frame pairs must not increment the count");
  auto reversed = accepted;
  std::swap(reversed.reference, reversed.current);
  auto repeated_pair = recorder.Loop(reversed);
  Check(repeated_pair->accepted_loops == 1 &&
            repeated_pair->loop_edges.size() == 1,
        "An accepted pair must remain unique regardless of endpoint order");

  std::vector<RuntimePose> corrected{
      {0, PoseAt(0, {1, 2, 3}, Matrix3::Identity()).pose, true, 3},
      {1000000000, PoseAt(1, {8, 7, 6}, Matrix3::Identity()).pose, true, 12}};
  auto segments = ResolveLoopSegments(corrected, repeated_pair->loop_edges);
  Check(segments.size() == 1 &&
            (segments[0].reference - Vector3(1, 2, 3)).norm() < 1e-12 &&
            (segments[0].current - Vector3(8, 7, 6)).norm() < 1e-12,
        "Loop endpoints must use corrected poses resolved by frame ID");
  corrected.pop_back();
  Check(ResolveLoopSegments(corrected, repeated_pair->loop_edges).empty(),
        "A missing endpoint must skip its loop segment safely");

  RuntimeRecorder restarted("missing-runtime-dataset");
  auto reset = restarted.Loop(rejected);
  Check(reset->accepted_loops == 0 && reset->loop_edges.empty(),
        "A new recorder generation must start without prior accepted loops");
}
void StableRefinementView() {
  // A changed endpoint may extend the final bounds. The original layer must
  // stay put until the user explicitly asks to fit the new bounds.
  auto live = std::make_shared<RuntimeSnapshot>();
  live->trajectory = {PoseAt(0, {-2, 0, 0}, Matrix3::Identity()),
                      PoseAt(1, { 2, 0, 0}, Matrix3::Identity()),
                      PoseAt(2, { 1, 1, 0}, Matrix3::Identity())};
  live->trajectory[0].frame = 1;
  live->trajectory[1].frame = 2;
  live->trajectory[2].frame = 3;
  live->loop_edges = {{1, 2}};
  TrajectoryView view;
  view.resize(740, 520);
  view.SetMapVisible(false);
  view.SetLoopEdgesVisible(true);
  view.show();
  view.SetSnapshot(live);
  view.Fit();
  const auto edge = [&] {
    const auto image = view.grab().toImage();
    QRect pixels;
    for (int y = 60; y < image.height() - 50; ++y)
      for (int x = 120; x < image.width(); ++x)
        if (image.pixelColor(x, y) == QColor("#f080d0"))
          pixels |= QRect(x, y, 1, 1);
    return pixels;
  };
  const auto original = edge();
  Check(original.width() > 100, "Missing reference edge before finalization");
  auto final = std::make_shared<RuntimeSnapshot>(*live);
  final->final = true;
  final->before_refinement = live->trajectory;
  final->trajectory.back().pose.translation.x() -= 14.;
  view.SetAfterVisible(false);
  view.SetSnapshot(final);
  Check(edge() == original, "Final bounds moved the pre-refinement layer");
  view.SetSnapshot(std::make_shared<RuntimeSnapshot>(*final));
  Check(edge() == original, "Refreshing a completed frame moved the baseline");
  view.Fit();
  Check(edge() != original, "Explicit fit must include the final trajectory");

  // Reproduce a monocular VI export with a nonzero translation, a gravity
  // rotation and a scale change. Only the last pose is genuinely refined.
  std::vector<StereoFrame> frames;
  for (const auto& pose : live->trajectory) {
    StereoFrame f;
    f.id = pose.frame;
    f.timestamp = pose.timestamp;
    f.pose = pose.pose;
    frames.push_back(f);
  }
  FinalMapTransform transform;
  transform.scale = .1736;
  transform.gravity_from_map = {
      Eigen::AngleAxisd(1.55, Vector3::UnitX()).toRotationMatrix(),
      {-23., -1000., -12.}};
  auto baseline = CaptureRuntimeBaseline(frames, Matrix3::Identity(), transform);
  for (auto& f : frames) {
    f.pose = Compose(f.pose, Inverse(transform.gravity_from_map));
    f.pose.translation *= transform.scale;
  }
  frames.back().pose.translation.y() += .6;
  RuntimeRecorder recorder("missing-runtime-dataset", true);
  auto result = recorder.Finish(frames, {}, {}, {}, std::move(baseline));
  Check(result->before_refinement.size() == live->trajectory.size(),
        "The complete baseline must survive dropped display frames");
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& before = result->before_refinement[i];
    const auto& now = result->trajectory[i];
    const double correction = (before.pose.Center() - now.pose.Center()).norm();
    Check(before.frame == now.frame && before.timestamp == now.timestamp &&
              (before.pose.rotation - now.pose.rotation).norm() < 1.e-12 &&
              std::abs(correction - (i + 1 == frames.size() ? .6 : 0.)) < 1.e-10,
          "A coordinate change must cancel exactly without hiding a BA correction");
  }
  result->loop_edges = live->loop_edges;
  view.SetSnapshot(nullptr);
  view.SetSnapshot(live);
  view.Fit();
  view.SetSnapshot(result);
  Check(edge() == original, "Gravity and scale changes moved the original layer");
  view.SetSnapshot(nullptr);
  view.SetSnapshot(live);
  view.Fit();
  Check(edge() == original, "A new run inherited the previous gravity transform");
}
void LoopEdgeDrawing() {
  auto snapshot = std::make_shared<RuntimeSnapshot>();
  snapshot->trajectory = {PoseAt(0, {-1, 0, 0}, Matrix3::Identity()),
                          PoseAt(1, {1, 0, 0}, Matrix3::Identity())};
  snapshot->trajectory[0].frame = 5;
  snapshot->trajectory[1].frame = 20;
  snapshot->loop_edges = {{5, 20}};
  snapshot->final = true;
  snapshot->before_refinement = snapshot->trajectory;
  for (auto& pose : snapshot->before_refinement)
    pose.pose.translation.y() -= 1.0;
  TrajectoryView view;
  view.resize(500, 400);
  view.SetSnapshot(snapshot);
  view.SetBeforeVisible(false);
  view.show();
  const auto without_edges = view.grab().toImage();
  view.SetLoopEdgesVisible(true);
  const auto with_edges = view.grab().toImage();
  Check(without_edges != with_edges,
        "The optional trajectory control must render accepted loop edges");
  const auto pink_pixels = [](const QImage& image) {
    std::vector<std::pair<int, int>> pixels;
    for (int y = 42; y < image.height() - 72; ++y)
      for (int x = 0; x < image.width(); ++x)
        if (image.pixelColor(x, y) == QColor("#f080d0"))
          pixels.emplace_back(x, y);
    return pixels;
  };
  view.SetAfterVisible(false);
  view.SetBeforeVisible(true);
  const auto before_edges = view.grab().toImage();
  Check(!pink_pixels(with_edges).empty() &&
            !pink_pixels(before_edges).empty() &&
            pink_pixels(with_edges) != pink_pixels(before_edges),
        "Selected before/after trajectories must draw edges at their own "
        "positions");
}
}  // namespace
int main(int argc, char** argv) {
  QApplication app(argc, argv);
  try {
    Check(argc > 1, "Fixture output directory required");
    Metrics(argv[1]);
    HistoryAndDrawing();
    RawImageSnapshot(std::filesystem::path(argv[1]) / "raw");
    AssociationsAndDrawing();
    LoopAndBarDrawing();
    AcceptedLoopSnapshotsAndSegments();
    StableRefinementView();
    LoopEdgeDrawing();
    MotionSummaries();
    StalledImuDisplay();
    ImuLayerDrawing();
    TrajectoryGridDrawing();
    LandmarkLayerDrawing();
    CameraOrientationMarkerDrawing();
    ProcessUsage();
    std::cout << "Runtime metrics, ages and immutable display buffers passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
