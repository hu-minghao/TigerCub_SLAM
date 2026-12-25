#include <algorithm>
#include <iostream>

#include "../src/frontend/vi_stereo_tracks.h"
#include "keyframe_frontend_fixture.h"
#include "keyframe_seed_fixture.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/frame_tracker.h"
#include "tiger_vslam/pose_refinement_internal.h"
#include "tiger_vslam/raw_stereo_frontend.h"
#include "tiger_vslam/temporal_orb_appearance.h"

namespace {
using namespace keyframe;
using keyframe_test::Check;
void RetainOnlyVerifiedLeftRays() {
  const std::vector<Observation> before{
      {10, {40, 50}, 35, 50}, {11, {50, 60}, 44, 60}, {12, {60, 70}, 54, 70},
      {13, {80, 90}, 75, 90}, {11, {50, 60}, 44, 60}};
  auto anchor = before.front();
  Check(ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kReuse,
        "An unchanged, verified pixel needs no second stereo search");
  anchor.pixel.x += .5f;
  Check(ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kLocal,
        "A subpixel anchor update should keep its disparity seed");
  anchor.pixel.y += 2.f;
  Check(ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kFull &&
            ViAnchorSearch(before.front(), before[1]) == ViStereoSearch::kFull,
        "Do not transfer disparity across large changes or landmark IDs");
  anchor = before.front();
  anchor.right = -1.f;
  Check(ViAnchorSearch(anchor, anchor) == ViStereoSearch::kFull &&
            ViAnchorSearch(before.front(), anchor) == ViStereoSearch::kFull,
        "A missing or invalidated disparity still needs stereo search");
  std::vector<Observation> tracked{before.front()};
  const auto project = [](int id) -> std::optional<cv::Point2f> {
    if (id == 11) return cv::Point2f(50.2f, 59.5f);
    if (id == 12) return cv::Point2f(60.f, 73.f);
    return {};
  };
  RetainViLeftRays(before, tracked, project);
  Check(tracked.size() == 2 && tracked.front().right == 35 &&
            tracked[1].point == 11 && tracked[1].pixel == before[1].pixel &&
            tracked[1].right < 0 && tracked[1].right_y < 0,
        "Lost verified left pixels, restored bad disparity or duplicated a landmark");
  RetainViLeftRays(before, tracked, project);
  Check(tracked.size() == 2, "Restored a left measurement twice");
}
void InertialSeedsForFastMotion() {
  cv::Mat image(480, 640, CV_8UC1),
      shifted = cv::Mat::zeros(image.size(), image.type());
  cv::RNG rng(381);
  rng.fill(image, cv::RNG::UNIFORM, 0, 256);
  const cv::Point2f delta(88, 32);
  image(cv::Rect(0, 0, 552, 448)).copyTo(shifted(cv::Rect(88, 32, 552, 448)));
  StereoFrontend frontend(Camera{});
  std::vector<Observation> features;
  std::vector<cv::Point2f> predictions;
  for (int y = 120; y <= 320; y += 40)
    for (int x = 120; x <= 400; x += 40) {
      const cv::Point2f p(x, y);
      features.push_back({static_cast<int>(features.size()), p});
      predictions.push_back(p + delta + cv::Point2f(.8f, -.5f));
    }
  const auto correct = [&](const std::vector<cv::Point2f>& seeds) {
    const auto tracks = frontend.Track(image, shifted, features, 1., seeds);
    return std::count_if(tracks.begin(), tracks.end(), [&](const auto& o) {
      return cv::norm(o.pixel - features.at(o.point).pixel - delta) < .5;
    });
  };
  const auto guided = correct(predictions);
  Check(guided >= 44 && guided > correct({}),
        "Predicted LK seeds must recover large displacements");
  std::fill(predictions.begin(), predictions.end(), cv::Point2f(-1, -1));
  Check(frontend.Track(image, image, features, 1., predictions).size() ==
            features.size(),
        "Out-of-view projections must fall back to the visual seed");
}
void AppearanceRejectsDrift() {
  cv::Mat initial(120, 160, CV_8UC1), different(initial.size(), initial.type());
  cv::RNG random(17);
  random.fill(initial, cv::RNG::UNIFORM, 0, 256);
  random.fill(different, cv::RNG::UNIFORM, 0, 256);
  const cv::Point2f point(82, 61), border(4, 4);
  TemporalOrbAppearance appearance;
  OrbAppearanceChecks counts;
  const std::vector<TemporalAppearanceObservation> tracks{
      {4, point, point}, {8, border, border}};
  const auto same = appearance.Check(initial, initial, tracks, counts);
  Check(same[0] == OrbAppearance::kConsistent &&
            same[1] == OrbAppearance::kConsistent && counts.compared == 1,
        "consistent appearance and unmeasurable border tracks must pass");
  const auto changed = appearance.Check(different, different, tracks, counts, 112);
  Check(changed[0] == OrbAppearance::kChanged &&
            changed[1] == OrbAppearance::kConsistent,
        "an old appearance mismatch with a consistent recent view must remain trackable");
  const auto abrupt = appearance.Check(initial, different, tracks, counts, 112);
  Check(abrupt[0] == OrbAppearance::kAbruptChange,
        "disagreement with both views must flag an abrupt appearance change");
  const auto conservative = appearance.Check(initial, different, tracks, counts);
  Check(conservative[0] == OrbAppearance::kConsistent,
        "the default Hamming limit must allow borderline differences");
  appearance.Forget(tracks.front().track);
  const auto reacquired = appearance.Check(different, different, tracks, counts);
  Check(reacquired[0] == OrbAppearance::kConsistent,
        "a restarted track must seed its appearance from the new view");
  StereoFrontend frontend(Camera{});
  Check(frontend.RedetectDriftedCorners(different, {{-1, border}}, {point}, 4) == 1,
        "a rejected temporal match must trigger a new corner in the current image");
  const auto& replacement = frontend.monoCandidates().front();
  Check(replacement.track != tracks.front().track &&
            cv::norm(replacement.pixel - point) <= 25,
        "replacement must have a fresh ID near the rejected observation");
  const auto stereo = DetectStereoSeedCorners(different, {}, 4,
                                               frontend.monoCandidates());
  Check(stereo.size() > 1 && stereo.front() == replacement.pixel,
        "stereo seed matching must prioritize replacement corners and retain a fallback");
}
std::shared_ptr<const LocalMapSnapshot> Snapshot(
    const FrameTracker& tracker, const std::vector<StereoFrame>& history,
    const std::vector<Landmark>& points, const StereoFactorFactory& factory,
    const StereoConfig& config) {
  LocalMapToken token;
  token.session = factory.session();
  token.revision = history.size();
  token.geometry_generation = 3;
  token.calibration_version =
      factory.geometry()->left().workingCalibrationVersion();
  token.noise_version = factory.noise()->version();
  std::vector<int> keyframes;
  for (const auto& frame : history)
    if (frame.keyframe) keyframes.push_back(frame.id);
  if (!history.empty()) {
    token.reference_frame = history.back().id;
    token.reference_timestamp = history.back().timestamp;
  }
  return BuildLocalMapSnapshot({history, points, keyframes}, token,
                               tracker.Requirements(config.tracking_budget),
                               config.tracking_budget, factory);
}
void ParallelRelocalization(FrameTracker& tracker, const StereoConfig& config,
                            const StereoFactorFactory& factory, Camera camera,
                            const cv::Mat& image, ObservationPublisher& publisher,
                            FeatureParallelExecutor& pool) {
  std::vector<cv::KeyPoint> features;
  cv::Mat descriptors;
  cv::ORB::create(2000)->detectAndCompute(image, cv::noArray(), features, descriptors);
  Check(descriptors.rows >= 80, "recovery texture");
  std::vector<Landmark> points;
  std::vector<int> ids;
  StereoFrame host;
  host.keyframe = true;
  host.timestamp = 1;
  for (int i = 0; i < 80; ++i) {
    const auto uv = features[i].pt;
    const double depth = 2. + .25 * (i % 9);
    points.push_back({{depth * (uv.x - camera.cx) / camera.fx,
                       depth * (uv.y - camera.cy) / camera.fy, depth}});
    host.observations.push_back({i, uv});
    ids.push_back(i);
  }
  const auto stamp = [&](StereoFrame& frame) { publisher.Stamp(frame, .01, .01); };
  Relocalizer matcher;
  std::vector<StereoFrame> hosts;
  for (int id = 0; id < 5; ++id) {
    host.id = id;
    host.timestamp += 50000000;
    for (auto& pixel : host.observations) pixel.binding.reset();
    stamp(host);
    hosts.push_back(host);
    matcher.ImportEntry(id, host.pose, descriptors.rowRange(0, 80), ids);
  }
  const auto map = Snapshot(tracker, hosts, points, factory, config);
  auto predicted = hosts.back();
  // A fifth of the associations are wrong. Keep immutable pixel bindings,
  // swap only the associated map points, and check that IDs survive fitting.
  for (int i = 0; i < 16; ++i)
    predicted.observations[i].point = (i + 8) % 16;
  predicted.pose.translation.x() += .001;
  auto unsupported = predicted;
  unsupported.pose.translation.x() += 1;
  const auto original = unsupported;
  PoseDiagnostics diagnostics;
  Check(!TryRefineInertialPrediction(factory, unsupported, *map,
                                     config.tracking_budget, 1., diagnostics) &&
            unsupported.pose.translation == original.pose.translation &&
            unsupported.observations.size() == original.observations.size() &&
            unsupported.observations[0].point == original.observations[0].point,
        "A bad prediction must leave the full PnP fallback intact");
  Check(TryRefineInertialPrediction(factory, predicted, *map,
                                    config.tracking_budget, 1., diagnostics) &&
            diagnostics.inputs == 80 && diagnostics.ransac_inliers == 0 &&
            diagnostics.refined_inliers >= 64 &&
            predicted.pose.translation.norm() < .001 &&
            predicted.observations.back().point == 79,
        "A supported prediction must refine without PnP and preserve map IDs");
  auto cluster = hosts.back();
  auto clustered_points = points;
  for (auto& obs : cluster.observations) {
    const auto i = obs.point;
    obs.pixel = {float(camera.cx + 5 + i % 10), float(camera.cy + 5 + i / 10)};
    const double z = points[i].position.z();
    clustered_points[i].position =
        {z * (obs.pixel.x - camera.cx) / camera.fx,
         z * (obs.pixel.y - camera.cy) / camera.fy, z};
    obs.binding.reset();
  }
  stamp(cluster);
  const auto cluster_map = Snapshot(tracker, hosts, clustered_points, factory, config);
  Check(!TryRefineInertialPrediction(factory, cluster, *cluster_map,
                                     config.tracking_budget, 1., diagnostics),
        "Concentrated support cannot independently verify a predicted pose");
  StereoFrame serial, parallel;
  serial.id = parallel.id = 5;
  serial.timestamp = parallel.timestamp = host.timestamp + 50000000;
  Check(matcher.Recover(image, serial, *map, tracker.optimizer(), stamp, 5) &&
            matcher.Recover(image, parallel, *map, tracker.optimizer(), stamp, 5, &pool),
        "Multi-host recovery should match identical textured views");
  Check(serial.observations.size() == parallel.observations.size() &&
            serial.observations.size() >= 30,
        "Parallel recovery lost matches");
  for (size_t i = 0; i < serial.observations.size(); ++i)
    Check(serial.observations[i].point == parallel.observations[i].point &&
              serial.observations[i].pixel == parallel.observations[i].pixel,
          "Parallel relocalization reordered tied candidates");
}

void Sequence(const std::filesystem::path& root, StereoImageMode mode) {
  EurocReader reader(root, mode);
  StereoConfig config;
  config.image_mode = mode;
  config.stereo_temporal_cycle = true;
  config.temporal_orb_check = true;
  config.temporal_orb_max_hamming = 112;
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
  std::vector<StereoFrame> history;
  std::vector<Landmark> points;
  const auto pending = tracker.Process(
      {0, reader.timestamps()[0], images, {}},
      Snapshot(tracker, history, points, *factory, config), {}, telemetry);
  Check(!pending.tracking.pose_valid &&
            pending.tracking.state == TrackingState::kInitializing &&
            pending.tracking.map_version == 0 &&
            pending.tracking.source_token &&
            pending.tracking.source_token->session == factory->session(),
        "first frame must wait for mapping support");
  auto initial = pending.tracking.frame;
  keyframe_test::InitializeFromSeeds(reader.camera(), factory,
                                     tracker.frontend(), images, initial,
                                     points, 600);
  initial.keyframe = true;
  publisher.Stamp(initial, .01, .01);
  Check(initial.observations.size() >= 30, "initial stereo fixture support");
  history.push_back(initial);
  tracker.RememberTrackingCaches(images, history.back(), telemetry);
  tracker.RememberRelocalizer(images, history.back(), telemetry);
  FeatureParallelExecutor pool(4);
  if (mode == StereoImageMode::kRectified)
    ParallelRelocalization(tracker, config, *factory, reader.camera(), images.left,
                           publisher, pool);
  FrameTracker parallel_tracker(
      reader.camera(), config, &pool,
      mode == StereoImageMode::kRawModel ? reader.model() : nullptr, factory);
  parallel_tracker.RememberMapPatches(images.left, history.back());
  const auto recovery_map = Snapshot(tracker, history, points, *factory, config);
  StereoFrame serial_recovery, parallel_recovery;
  tracker.RecoverMapObservations(serial_recovery, *recovery_map, images.left);
  parallel_tracker.RecoverMapObservations(parallel_recovery, *recovery_map,
                                          images.left);
  Check(serial_recovery.observations.size() >= 16 &&
            serial_recovery.observations.size() == parallel_recovery.observations.size(),
        "Parallel patch evaluation must retain the serial recovery cohort");
  for (size_t i = 0; i < serial_recovery.observations.size(); ++i) {
    const auto& serial = serial_recovery.observations[i];
    const auto& parallel = parallel_recovery.observations[i];
    Check(serial.point == parallel.point && serial.pixel == parallel.pixel,
          "Parallel recovery changed a point, pixel, or acceptance order");
  }
  auto snapshot = history;
  auto point_snapshot = points;
  FrameTrackingCallbacks callbacks;
  callbacks.capture_candidates = true;
  callbacks.prepare = [&](StereoFrame& frame) {
    publisher.Stamp(frame, .01, .01);
  };
  auto result =
      tracker.Process({1, reader.timestamps()[1], images, images},
                      Snapshot(tracker, history, points, *factory, config),
                      callbacks, telemetry);
  Check(result.failure == FrameTrackingFailure::kNone &&
            result.tracking.pose_valid && result.tracking.map_version == 1 &&
            result.tracking.source_token &&
            result.tracking.source_token->session == factory->session() &&
            result.tracking.source_token->revision == 1 &&
            result.tracking.source_token->geometry_generation == 3 &&
            result.tracking.source_token->reference_frame == 0 &&
            result.tracking.source_token->reference_timestamp ==
                initial.timestamp &&
            !result.tracking.frame.keyframe,
        "actual tracking failed or leaked mapping state");
  Check(result.tracking.quality.input_observations >= 30 &&
            result.tracking.quality.retained_input_observations > 0 &&
            result.tracking.quality.inlier_ratio &&
            *result.tracking.quality.inlier_ratio <= 1 &&
            result.cycle_statistics.right_tracks_attempted > 0,
        "cohort or temporal-cycle evidence missing");
  Check(!result.diagnostics.candidates.empty() &&
            result.diagnostics.accepted.size() ==
                result.tracking.frame.observations.size(),
        "tracking diagnostics lost");
  Check(result.tracking.work.orb_appearance_compared > 0 &&
            result.tracking.work.orb_appearance_rejected == 0,
        "temporal ORB must verify repeat observations in both image models");
  Check(history.size() == snapshot.size() &&
            points.size() == point_snapshot.size(),
        "tracking changed map sizes");
  for (size_t i = 0; i < points.size(); ++i)
    Check(points[i].position == point_snapshot[i].position,
          "tracking changed map points");
  for (size_t i = 0; i < initial.observations.size(); ++i)
    Check(
        history[0].observations[i].pixel == snapshot[0].observations[i].pixel &&
            history[0].observations[i].binding ==
                snapshot[0].observations[i].binding,
        "tracking changed historical observations");
  auto copy = result.tracking;
  const auto lookup = [&](int point) { return points.at(point).position; };
  auto warm = copy.frame;
  PoseDiagnostics warm_diagnostics;
  Check(tracker.optimizer().RefineTrackedWithPointLookup(warm, lookup,
                                                         &warm_diagnostics) &&
            warm_diagnostics.ransac_inliers == 0 &&
            warm.observations.size() >= 15,
        "A well-supported prior must take the warm refinement path");
  auto fallback = copy.frame;
  fallback.pose.translation.x() += 1.0;
  auto cold = fallback;
  PoseDiagnostics fallback_diagnostics, cold_diagnostics;
  cv::setRNGSeed(7);
  Check(tracker.optimizer().RefineTrackedWithPointLookup(fallback, lookup,
                                                         &fallback_diagnostics),
        "A weak prior must fall back to cold pose tracking");
  cv::setRNGSeed(7);
  Check(tracker.optimizer().TrackWithPointLookup(cold, lookup,
                                                 &cold_diagnostics) &&
            fallback_diagnostics.ransac_inliers > 0 &&
            fallback_diagnostics.ransac_inliers ==
                cold_diagnostics.ransac_inliers &&
            fallback.pose.translation == cold.pose.translation &&
            fallback.pose.rotation == cold.pose.rotation &&
            fallback.observations.size() == cold.observations.size(),
        "Cold fallback must match the usual robust tracker");
  result.tracking.frame.observations.clear();
  Check(copy.frame.observations.size() >= 30 &&
            history[0].observations.size() == initial.observations.size(),
        "tracking result aliases mutable frame storage");
  StereoImages changed = images;
  changed.left = images.left.clone();
  changed.right = images.right.clone();
  for (auto* image : {&changed.left, &changed.right}) {
    auto region = (*image)(cv::Rect(0, 0, image->cols / 2, image->rows));
    cv::bitwise_not(region, region);
  }
  auto changed_history = history;
  changed_history.push_back(copy.frame);
  const auto appearance_checked = tracker.Process(
      {2, copy.frame.timestamp + 50000000, changed, changed},
      Snapshot(tracker, changed_history, points, *factory, config), callbacks,
      telemetry);
  Check(appearance_checked.tracking.pose_valid &&
            appearance_checked.tracking.work.orb_anchor_changes > 0 &&
            appearance_checked.tracking.work.orb_geometry_retained > 0,
        "geometrically consistent observations must survive an appearance change");
  const StereoImages blank{cv::Mat::zeros(images.left.size(), CV_8U),
                           cv::Mat::zeros(images.right.size(), CV_8U)};
  const auto recovered = tracker.Process(
      {1, reader.timestamps()[1], images, blank},
      Snapshot(tracker, history, points, *factory, config), callbacks, telemetry);
  Check(recovered.tracking.pose_valid && !recovered.tracking.relocalized &&
            recovered.tracking.frame.observations.size() >= 30,
        "stereo must recover mapped observations when temporal flow has no image support");
  auto failed =
      tracker.Process({1, reader.timestamps()[1], blank, images},
                      Snapshot(tracker, history, points, *factory, config),
                      callbacks, telemetry);
  Check(failed.failure == FrameTrackingFailure::kTrackingAndRecovery &&
            failed.tracking.state == TrackingState::kLost &&
            failed.tracking.map_version == 1 && failed.tracking.source_token &&
            failed.tracking.source_token->reference_frame == 0 &&
            !failed.tracking.pose_valid &&
            failed.error == "Tracking and relocalization failed at frame 1",
        "failed tracking must return typed Lost result");
  bool rejected = false;
  try {
    tracker.Process({1, reader.timestamps()[1], images, images},
                    Snapshot(tracker, history, points, *factory, config), {},
                    telemetry);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected, "noninitial tracking requires prepare callback");
  rejected = false;
  try {
    FrameTracker invalid(
        reader.camera(), config, nullptr,
        mode == StereoImageMode::kRawModel ? nullptr : reader.model(), factory);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Check(rejected, "tracker accepted inconsistent mode/context");
}
// Cache the full pre-BA frame, then prune observations as BA does. The index
// must see the pruned frame, while anchor matching retains the earlier patches.
void PhaseBehavior(const std::filesystem::path& root) {
  EurocReader reader(root);
  StereoConfig config;
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  auto noise = std::make_shared<const ObservationNoise>(config.pixel_noise,
                                                        "rectified_pixel");
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 9, noise);
  ObservationPublisher publisher(9, geometry, noise);
  FrameTracker before(reader.camera(), config, nullptr, nullptr, factory);
  FrameTracker after(reader.camera(), config, nullptr, nullptr, factory);
  FrontendTelemetry telemetry(root, false);
  const auto images = reader.Read(0);
  StereoFrame full;
  full.timestamp = reader.timestamps()[0];
  full.keyframe = true;
  std::vector<Landmark> points;
  keyframe_test::InitializeFromSeeds(
      reader.camera(), factory, before.frontend(), images, full, points, 600);
  publisher.Stamp(full, .01, .01);
  Check(full.observations.size() > 120, "phase fixture support");
  before.RememberTrackingCaches(images, full, telemetry);
  Check(before.relocalizer().ExportEntries().empty(),
        "pre-BA cache phase must not index observations");
  auto pruned = full;
  pruned.observations.resize(80);
  before.RememberRelocalizer(images, pruned, telemetry);
  const auto indexed = before.relocalizer().ExportEntries();
  Check(
      indexed.size() == 1 && indexed[0].point_ids.size() >= 30 &&
          std::all_of(indexed[0].point_ids.begin(), indexed[0].point_ids.end(),
                      [](int id) { return id < 80; }),
      "post-BA index retained pruned observations");
  after.RememberTrackingCaches(images, pruned, telemetry);
  std::vector<StereoFrame> history{pruned, full};
  history[1].id = 1;
  history[1].timestamp += 50000000;
  publisher.Stamp(history[1], .01, .01);
  FrameTrackingCallbacks callbacks;
  callbacks.prepare = [&](StereoFrame& frame) {
    publisher.Stamp(frame, .01, .01);
  };
  cv::setRNGSeed(7);
  auto early =
      before.Process({2, full.timestamp + 100000000, images, images},
                     Snapshot(before, history, points, *factory, config),
                     callbacks, telemetry);
  cv::setRNGSeed(7);
  auto late = after.Process({2, full.timestamp + 100000000, images, images},
                            Snapshot(after, history, points, *factory, config),
                            callbacks, telemetry);
  Check(early.tracking.pose_valid && late.tracking.pose_valid,
        "phase comparison failed to track");
  int cached_after_pruning = 0;
  for (const auto& o : early.tracking.frame.observations) {
    if (o.point < 80) continue;
    const auto it = std::find_if(
        late.tracking.frame.observations.begin(),
        late.tracking.frame.observations.end(),
        [&](const Observation& other) { return other.point == o.point; });
    if (it != late.tracking.frame.observations.end() && o.weight != it->weight)
      ++cached_after_pruning;
  }
  Check(cached_after_pruning >= 10,
        "post-BA index phase overwrote pre-BA anchor cache");

  // Local-map additions get fresh groups after the last outer pose cohort.
  config.anchor_tracking = false;
  config.local_map_tracking = true;
  FrameTracker local(reader.camera(), config, nullptr, nullptr, factory);
  local.RememberTrackingCaches(images, full, telemetry);
  history[0] = full;
  history[1].observations.resize(80);
  publisher.Stamp(history[1], .01, .01);
  auto merged = local.Process(
      {2, full.timestamp + 500000000, images, images},
      Snapshot(local, history, points, *factory, config), callbacks, telemetry);
  Check(merged.tracking.pose_valid && merged.local_map_observations >= 10 &&
            merged.tracking.quality.final_observations >
                merged.tracking.quality.input_observations &&
            merged.tracking.quality.retained_input_observations <=
                merged.tracking.quality.input_observations &&
            merged.tracking.quality.inlier_ratio &&
            *merged.tracking.quality.inlier_ratio <= 1,
        "new local-map groups contaminated main pose cohort");
}
}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "root required");
    keyframe_test::Fixture(argv[1]);
    cv::setNumThreads(1);
    RetainOnlyVerifiedLeftRays();
    InertialSeedsForFastMotion();
    AppearanceRejectsDrift();
    for (auto mode :
         {StereoImageMode::kRawModel, StereoImageMode::kRectified}) {
      cv::setRNGSeed(7);
      Sequence(argv[1], mode);
    }
    PhaseBehavior(argv[1]);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
