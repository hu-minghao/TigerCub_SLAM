#include <iostream>
#include <limits>

#include "keyframe_frontend_fixture.h"
#include "keyframe_seed_fixture.h"
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/keyframe_policy.h"
namespace {
using namespace keyframe;
using keyframe_test::Check;
void Sequence(const std::filesystem::path& root, StereoImageMode mode) {
  EurocReader reader(root, mode);
  StereoConfig config;
  config.image_mode = mode;
  config.anchor_tracking = true;
  config.local_map_tracking = true;
  config.tracking_budget.max_observations = 80;
  config.tracking_budget.soft_time_ms = 1;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  auto noise = std::make_shared<const ObservationNoise>(
      config.pixel_noise, mode == StereoImageMode::kRawModel
                              ? "raw_sensor_pixel"
                              : "rectified_pixel");
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 7, noise);
  ObservationPublisher publisher(7, geometry, noise);
  FrameTracker tracker(
      reader.camera(), config, nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  FrontendTelemetry telemetry(root, false);
  const auto images = reader.Read(0);
  LocalMapToken token{7,
                      0,
                      3,
                      -1,
                      0,
                      geometry->left().workingCalibrationVersion(),
                      noise->version()};
  auto empty = LocalMapSnapshot::Create(token, {}, {}, {});
  auto initial = tracker.Process({0, reader.timestamps()[0], images, {}}, empty,
                                 {}, telemetry);
  Check(initial.tracking.map_version && *initial.tracking.map_version == 0 &&
            initial.tracking.state == TrackingState::kInitializing,
        "zero snapshot version absent");
  auto huge_config = config;
  huge_config.tracking_budget.soft_time_ms = std::numeric_limits<double>::max();
  FrameTracker huge(
      reader.camera(), huge_config, nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  const auto huge_result = huge.Process({0, reader.timestamps()[0], images, {}},
                                        empty, {}, telemetry);
  Check(!huge_result.tracking.work.soft_time_exceeded,
        "finite huge frontend budget overflowed its deadline");
  StereoFrame host;
  host.timestamp = reader.timestamps()[0];
  host.keyframe = true;
  std::vector<Landmark> points;
  keyframe_test::InitializeFromSeeds(
      reader.camera(), factory, tracker.frontend(), images, host, points, 600);
  publisher.Stamp(host, .01, .01);
  Check(host.observations.size() > 80, "fixture support");
  // Normal history selection must not turn healthy tracking into an urgent KF.
  auto healthy_config = config;
  healthy_config.anchor_tracking = healthy_config.local_map_tracking = false;
  healthy_config.tracking_budget = TrackingBudget{};
  healthy_config.tracking_budget.max_frames = 3;
  FrameTracker healthy(
      reader.camera(), healthy_config, nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  std::vector<StereoFrame> history;
  std::vector<int> keyframes;
  for (int id = 0; id < 8; ++id) {
    auto frame = host;
    frame.id = id;
    frame.timestamp = host.timestamp + id * 10000000LL;
    publisher.Stamp(frame);
    history.push_back(frame);
    keyframes.push_back(id);
  }
  auto history_token = token;
  history_token.reference_frame = 7;
  history_token.reference_timestamp = history.back().timestamp;
  auto selected =
      BuildLocalMapSnapshot({history, points, keyframes}, history_token, {},
                            healthy_config.tracking_budget, *factory);
  FrameTrackingCallbacks healthy_callbacks;
  healthy_callbacks.prepare = [&](StereoFrame& f) { publisher.Stamp(f); };
  int projection_requests = 0;
  healthy_callbacks.projection_snapshot = [&] {
    ++projection_requests;
    return selected;
  };
  auto healthy_result = healthy.Process(
      {8, history.back().timestamp + 10000000LL, images, images}, selected,
      healthy_callbacks, telemetry);
  Check(healthy_result.tracking.pose_valid &&
            healthy_result.tracking.frame.observations.size() >= 250,
        "healthy history fixture must have reliable pose and support");
  Check(!projection_requests, "Healthy tracking requested unused history");
  auto projection_config = healthy_config;
  projection_config.local_map_tracking = true;
  const auto with_projection = [&] {
    FrameTracker projection(
        reader.camera(), projection_config, nullptr,
        mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
    return projection.Process(
        {8, history.back().timestamp + 10000000LL, images, images}, selected,
        healthy_callbacks, telemetry);
  };
  Check(with_projection().tracking.pose_valid && projection_requests == 1,
        "Local projection must load its observations once");
  auto newer = history_token;
  ++newer.revision;
  healthy_callbacks.projection_snapshot = [&] {
    return BuildLocalMapSnapshot({history, points, keyframes}, newer, {},
                                 healthy_config.tracking_budget, *factory);
  };
  bool rejected = false;
  try {
    with_projection();
  } catch (const std::logic_error&) {
    rejected = true;
  }
  Check(rejected, "Mixed map revisions during lazy projection");
  KeyframePolicy policy(reader.camera(), mode == StereoImageMode::kRawModel
                                             ? reader.model()
                                             : nullptr);
  const auto demand = policy.Evaluate(healthy_result.tracking, &history.back(),
                                      10, {}, false, {});
  Check(selected->frames().size() == 3 &&
            selected->statistics().observations_dropped == 0 &&
            !selected->statistics().truncated &&
            !healthy_result.tracking.work.truncated &&
            healthy_result.tracking.state == TrackingState::kTracking &&
            !demand.urgent && !demand.requested,
        "normal recent history window must not degrade tracking or request KF");
  std::vector<SnapshotPoint> sparse;
  for (auto& o : host.observations) {
    auto pos = points.at(o.point).position;
    o.point = 1000000 + o.point * 17;
    sparse.push_back({o.point, pos, o.point});
  }
  token.reference_frame = 0;
  token.reference_timestamp = host.timestamp;
  tracker.RememberTrackingCaches(images, host, telemetry);
  auto snapshot = LocalMapSnapshot::Create(token, {host}, sparse, {});
  points.clear();
  host.observations.clear();
  FrameTrackingCallbacks callbacks;
  callbacks.prepare = [&](StereoFrame& f) { publisher.Stamp(f, .01, .01); };
  callbacks.deadline =
      std::chrono::steady_clock::now() - std::chrono::seconds(1);
  auto result = tracker.Process({1, reader.timestamps()[1], images, images},
                                snapshot, callbacks, telemetry);
  Check(result.failure == FrameTrackingFailure::kNone &&
            result.tracking.pose_valid,
        "snapshot sequence failed");
  Check(result.tracking.frame.observations.size() <= 80 &&
            result.tracking.quality.input_observations <= 80,
        "observation budget not applied before cohort");
  Check(result.tracking.work.observations_dropped > 0 &&
            result.tracking.work.soft_time_exceeded &&
            result.local_map_observations == 0 &&
            result.tracking.work.projection_attempts == 0 &&
            result.tracking.state == TrackingState::kDegraded,
        "budget degradation missing");
  Check(result.tracking.geometry_generation &&
            *result.tracking.geometry_generation == 3 &&
            result.tracking.reference_timestamp == token.reference_timestamp,
        "snapshot metadata missing");
  for (const auto& o : result.tracking.frame.observations)
    Check(o.point >= 1000000 && snapshot->FindPoint(o.point),
          "global sparse IDs changed");
  auto evidence = DescribeTrackingWithPointLookup(
      result.tracking.frame, CaptureTrackingCohort(result.tracking.frame),
      [&](int id) { return snapshot->Point(id); }, *factory, true);
  Check(evidence.quality.normalized_rmse.has_value(),
        "lookup quality evidence missing");
  auto missing = DescribeTrackingWithPointLookup(
      result.tracking.frame, CaptureTrackingCohort(result.tracking.frame),
      [](int) -> Vector3 { throw std::out_of_range("missing point"); },
      *factory, true);
  Check(missing.state == TrackingState::kDegraded &&
            !missing.quality.normalized_rmse,
        "missing required point fabricated residual quality");
  auto disabled_config = config;
  disabled_config.tracking_budget.soft_time_ms = 0;
  FrameTracker disabled(
      reader.camera(), disabled_config, nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  auto disabled_result =
      disabled.Process({1, reader.timestamps()[1], images, images}, snapshot,
                       callbacks, telemetry);
  Check(disabled_result.tracking.pose_valid &&
            !disabled_result.tracking.work.soft_time_exceeded,
        "zero soft budget did not disable deadline");
  // Keep the tracking predecessor but omit the cached anchor host (frame 0).
  FrameTracker missing_host_tracker(
      reader.camera(), disabled_config, nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  missing_host_tracker.RememberTrackingCaches(
      images, snapshot->frames().front(), telemetry);
  auto predecessor = result.tracking.frame;
  predecessor.id = 1;
  predecessor.timestamp = reader.timestamps()[1];
  auto missing_host_token = token;
  missing_host_token.reference_frame = 1;
  missing_host_token.reference_timestamp = predecessor.timestamp;
  auto missing_host_snapshot =
      LocalMapSnapshot::Create(missing_host_token, {predecessor}, sparse, {});
  auto missing_host_result =
      missing_host_tracker.Process({2, reader.timestamps()[2], images, images},
                                   missing_host_snapshot, callbacks, telemetry);
  Check(missing_host_result.tracking.pose_valid &&
            missing_host_result.tracking.work.skipped_hosts > 0,
        "Process did not report missing cached anchor host");
  AnchorPatchTracker anchors(
      reader.camera(), nullptr,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr);
  anchors.Remember(images.left, snapshot->frames().front());
  auto optional_host = result.tracking.frame;
  for (auto& observation : optional_host.observations) observation.weight = 2;
  size_t skipped = 0;
  anchors.Refine(images.left, optional_host, *empty, &skipped);
  Check(skipped == 1 &&
            optional_host.observations.size() ==
                result.tracking.frame.observations.size() &&
            std::all_of(optional_host.observations.begin(),
                        optional_host.observations.end(),
                        [](const Observation& o) { return o.weight == 1; }),
        "missing optional anchor host was not counted or fallback weights "
        "changed");
  StereoImages blank{cv::Mat::zeros(images.left.size(), CV_8U),
                     cv::Mat::zeros(images.right.size(), CV_8U)};
  auto lost = tracker.Process({1, reader.timestamps()[1], blank, images},
                              snapshot, callbacks, telemetry);
  Check(lost.tracking.state == TrackingState::kLost &&
            lost.tracking.map_version.has_value(),
        "budget overrode Lost or lost token");
}
void Prediction(const std::filesystem::path& root) {
  EurocReader reader(root);
  StereoConfig config;
  config.anchor_tracking = false;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  auto noise = DefaultObservationNoise(false);
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 29, noise);
  ObservationPublisher publisher(29, geometry, noise);
  FrameTracker tracker(reader.camera(), config, nullptr, nullptr, factory);
  FrontendTelemetry telemetry(root, false);
  StereoFrame older, last;
  older.id = 8;
  last.id = 9;
  older.timestamp = 1000000000;
  last.timestamp = 1100000000;
  older.pose.translation = {.1, .2, .3};
  last.pose.translation = {.4, .3, .2};
  last.pose.rotation =
      Eigen::AngleAxisd(.1, Vector3::UnitY()).toRotationMatrix();
  LocalMapToken token{29,
                      1,
                      1,
                      9,
                      last.timestamp,
                      geometry->left().workingCalibrationVersion(),
                      noise->version()};
  auto snapshot = LocalMapSnapshot::Create(token, {last, older}, {}, {});
  FrameTrackingCallbacks callbacks;
  callbacks.prepare = [&](StereoFrame& frame) { publisher.Stamp(frame); };
  const auto images = reader.Read(0);
  auto failed = tracker.Process({10, 1200000000, images, images}, snapshot,
                                callbacks, telemetry);
  const auto expected =
      Compose(Compose(last.pose, Inverse(older.pose)), last.pose);
  Check(failed.tracking.state == TrackingState::kLost &&
            failed.tracking.frame.pose.translation.isApprox(
                expected.translation, 1e-14) &&
            failed.tracking.frame.pose.rotation.isApprox(expected.rotation,
                                                         1e-14),
        "prediction depended on selected vector positions");
}

void Recovery(const std::filesystem::path& root, StereoImageMode mode) {
  EurocReader reader(root, mode);
  StereoConfig config;
  config.image_mode = mode;
  config.anchor_tracking = false;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  const bool raw = mode == StereoImageMode::kRawModel;
  auto noise = std::make_shared<const ObservationNoise>(
      config.pixel_noise, raw ? "raw_sensor_pixel" : "rectified_pixel");
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 19, noise);
  ObservationPublisher publisher(19, geometry, noise);
  FrameTracker tracker(reader.camera(), config, nullptr,
                       raw ? reader.model() : nullptr, factory);
  FrontendTelemetry telemetry(root, false);
  const auto images = reader.Read(0);
  std::vector<cv::KeyPoint> keys;
  cv::ORB::create(2000)->detect(images.left, keys);
  StereoFrame host;
  host.timestamp = reader.timestamps()[0];
  host.keyframe = true;
  for (const auto& key : keys)
    if (key.octave == 0) host.observations.push_back({-1, key.pt, -1});
  tracker.frontend().MatchStereo(images, host.observations);
  std::vector<SnapshotPoint> points;
  std::vector<Observation> valid;
  int id = 0;
  for (auto observation : host.observations) {
    Vector3 point;
    if (observation.right < 0 ||
        !reader.model()->rig().Triangulate(
            {observation.pixel.x, observation.pixel.y},
            {observation.right, observation.right_y}, .3, 65, point))
      continue;
    observation.point = id;
    valid.push_back(observation);
    points.push_back({id, point, 1000000 + id});
    points.push_back({1000000 + id, point, 1000000 + id});
    ++id;
  }
  host.observations = valid;
  publisher.Stamp(host, .01, .01);
  Check(valid.size() > 30, "recovery stereo fixture support");
  // Deliberately stale cached pose: candidate geometry must come from snapshot.
  auto stale = host;
  stale.pose.translation.x() = 1;
  tracker.RememberRelocalizer(images, stale, telemetry);
  auto requirements = tracker.Requirements(config.tracking_budget);
  Check(!requirements.host_frames.empty() && requirements.host_frames[0] == 0,
        "bounded recovery requirements absent");
  StereoFrame previous;
  previous.id = 1;
  previous.timestamp = reader.timestamps()[1];
  LocalMapToken token{19,
                      7,
                      1,
                      1,
                      previous.timestamp,
                      geometry->left().workingCalibrationVersion(),
                      noise->version()};
  auto snapshot = LocalMapSnapshot::Create(token, {previous, host}, points, {});
  FrameTrackingCallbacks callbacks;
  callbacks.prepare = [&](StereoFrame& f) { publisher.Stamp(f, .01, .01); };
  const StereoImages blank{cv::Mat::zeros(images.left.size(), CV_8U),
                           cv::Mat::zeros(images.right.size(), CV_8U)};
  auto recovered = tracker.Process({2, reader.timestamps()[2], images, blank},
                                   snapshot, callbacks, telemetry);
  Check(recovered.tracking.pose_valid && recovered.tracking.relocalized &&
            recovered.tracking.frame.observations.size() >= 30,
        "snapshot recovery outside previous cohort failed");
  for (const auto& o : recovered.tracking.frame.observations)
    Check(o.point >= 1000000,
          "recovery alias not canonicalized from pinned snapshot");
  Check(recovered.tracking.frame.pose.translation.norm() < .03,
        "recovery used stale cached host pose");
}

}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "root required");
    keyframe_test::Fixture(argv[1]);
    cv::setNumThreads(1);
    for (auto mode :
         {StereoImageMode::kRawModel, StereoImageMode::kRectified}) {
      cv::setRNGSeed(7);
      Sequence(argv[1], mode);
      Recovery(argv[1], mode);
    }
    Prediction(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
