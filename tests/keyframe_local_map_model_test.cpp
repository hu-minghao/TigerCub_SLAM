#include <iostream>
#include <opencv2/imgproc.hpp>

#include "keyframe_frontend_fixture.h"
#include "keyframe_seed_fixture.h"
#include "tiger_vslam/feature_parallel.h"
#include "tiger_vslam/frame_tracker.h"
namespace {
using namespace keyframe;
using keyframe_test::Check;
void MissingTracks(const std::filesystem::path& root, StereoImageMode mode,
                   bool rear = false) {
  EurocReader reader(root, mode);
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  const bool raw = mode == StereoImageMode::kRawModel;
  auto noise = std::make_shared<const ObservationNoise>(
      StereoNoiseConfig{{1.2, 1.2, 0}, {1.2, 1.2, 0}, .95},
      raw ? "raw_sensor_pixel" : "rectified_pixel");
  auto factory = std::make_shared<const StereoFactorFactory>(
      reader.camera(), geometry, 9, noise);
  ObservationPublisher publisher(9, geometry, noise);
  StereoFrontend frontend(reader.camera(), false, nullptr,
                          raw ? reader.model() : nullptr);
  TrackingBudget budget;
  budget.max_local_additions = 40;
  budget.max_observations = 200;
  budget.max_local_candidates = 100;
  RecentMapTracker local(reader.camera(), raw ? reader.model() : nullptr,
                         factory, budget);
  StereoOptimizer optimizer(reader.camera(), factory, budget);
  auto images = reader.Read(0);
  images.right_exposure_seconds = .02;
  StereoFrame host;
  host.timestamp = 1000000000;
  host.keyframe = true;
  std::vector<Landmark> points;
  keyframe_test::InitializeFromSeeds(reader.camera(), factory, frontend, images,
                                     host, points, 600);
  publisher.Stamp(host, .01, .02);
  if (rear)
    host.observations.erase(
        std::remove_if(host.observations.begin(), host.observations.end(),
                       [&](const Observation& o) {
                         return points[o.point].position.z() >= 0;
                       }),
        host.observations.end());
  Check(host.observations.size() > (rear ? 50 : 120),
        "model local fixture support");
  local.Remember(images.left, host);
  LocalMapToken token{9,
                      5,
                      2,
                      0,
                      host.timestamp,
                      geometry->left().workingCalibrationVersion(),
                      noise->version()};
  std::vector<SnapshotPoint> selected;
  for (size_t i = 0; i < points.size(); ++i)
    selected.push_back(
        {static_cast<int>(i), points[i].position, static_cast<int>(i)});
  auto snapshot = LocalMapSnapshot::Create(token, {host}, selected, {});
  auto current = host;
  current.id = 1;
  current.timestamp += 500000000;
  current.keyframe = false;
  const size_t initial_count = rear ? 30 : 80;
  current.observations.resize(initial_count);
  publisher.Stamp(current, .01, .02);
  const auto before = current;
  // The normal monocular path has only poses and a measured keyframe
  // pixel per canonical point. It must work without full observation lists.
  {
    auto older = host;
    older.observations.clear();
    older.timestamp -= 300000000;
    older.pose.translation.x() -= .3;
    auto newest = host;
    newest.id = 1;
    newest.observations.clear();
    auto compact_token = token;
    compact_token.reference_frame = 1;
    auto summarized = selected;
    for (const auto& o : host.observations) {
      auto& p = summarized.at(o.point);
      p.first_keyframe = older.id;
      p.last_keyframe = newest.id;
      p.last_pixel = o.pixel;
    }
    RecentMapTracker matcher(reader.camera(), raw ? reader.model() : nullptr,
                             factory, budget);
    matcher.Remember(images.left, newest);
    const auto model = LocalMapSnapshot::Create(compact_token, {older, newest}, summarized, {});
    auto shifted = before;
    shifted.id = 2;
    for (auto& o : shifted.observations) {
      o.right = o.right_y = -1;
      o.pixel.x += .35f;
    }
    TrackingWorkStatistics checks;
    const auto aligned = matcher.AlignMature(images, shifted, *model, checks);
    Check(!aligned.empty() && aligned.size() == checks.anchor_aligned &&
              checks.anchor_attempts >= aligned.size() && shifted.observations.size() == initial_count,
          "no historical anchor alignment");
    for (size_t i : aligned)
      Check(shifted.observations[i].binding == before.observations[i].binding &&
                cv::norm(shifted.observations[i].pixel - before.observations[i].pixel) < .2,
            "subpixel remeasurement lost the original track or failed to remove flow drift");
    const auto run = [&](const StereoFrame& first, const StereoImages& input,
                         const std::vector<SnapshotPoint>& support,
                         TrackingWorkStatistics& recent, std::unordered_set<int> excluded = {}) {
      auto copy = before;
      copy.id = 2;
      const auto map = LocalMapSnapshot::Create(compact_token, {first, newest}, support, {});
      const auto added = matcher.MatchMature(input, copy, *map, 1., excluded, recent);
      Check(copy.observations.size() == initial_count + added &&
                copy.pose.translation == before.pose.translation,
            "rematching changed independent pose or reference");
      for (size_t i = 0; i < initial_count; ++i)
        excluded.insert(before.observations[i].point);
      for (size_t i = initial_count; i < copy.observations.size(); ++i) {
        const auto& o = copy.observations[i];
        Check(excluded.insert(o.point).second && o.right < 0 &&
                  cv::norm(o.pixel - support[o.point].last_pixel) < .55,
              "duplicate, excluded or unmeasured monocular pixel");
      }
      return added;
    };
    TrackingWorkStatistics recent;
    const int n = run(older, images, summarized, recent, {host.observations[initial_count].point});
    Check(n > 0 && recent.mature_matches == static_cast<size_t>(n) &&
              recent.mature_matches <= recent.mature_attempts &&
              recent.mature_attempts <= recent.mature_candidates &&
              recent.mature_candidates <= recent.mature_visible &&
              recent.mature_visible <= recent.mature_projected &&
              recent.mature_attempts <= 100,
          "mature projection failed with a compact snapshot");
    // Returning to the first camera centre must not erase intermediate
    // triangulation support in the compact, measurement-free frame list.
    {
      auto start = older, middle = older, finish = newest;
      start.pose = newest.pose;
      middle.id = 1;
      ++middle.timestamp;
      finish.id = 2;
      auto evidence = summarized;
      for (auto& p : evidence) {
        Eigen::Vector2d pixel;
        if (p.first_keyframe < 0 ||
            !geometry->left().workingModel().project(
                middle.pose.Transform(p.position), pixel))
          continue;
        p.first_pixel = p.last_pixel;
        p.last_keyframe = 2;
        p.baseline_keyframe = 1;
        p.baseline_pixel = cv::Point2f(pixel.x(), pixel.y());
      }
      auto token2 = compact_token;
      token2.reference_frame = 2;
      auto loop = LocalMapSnapshot::Create(token2, {start, middle, finish},
                                           evidence, {});
      RecentMapTracker trip(reader.camera(), raw ? reader.model() : nullptr,
                            factory, budget);
      trip.Remember(images.left, finish);
      auto probe = before;
      probe.id = 3;
      TrackingWorkStatistics work;
      Check(trip.MatchMature(images, probe, *loop, 1., {}, work) > 0,
            "intermediate baseline did not support projection after return");
      auto tracked = shifted;
      tracked.id = 3;
      Check(!trip.AlignMature(images, tracked, *loop, work).empty(),
            "intermediate baseline did not support remeasurement after return");
      // Driving towards a distant point also makes the first and last
      // bearings coincide. The centres, however, never returned.
      auto forward = start;
      auto one = evidence;
      const int target = probe.observations.back().point;
      for (auto& p : one)
        if (p.id != target) p.first_keyframe = -1;
      const auto& x = one.at(target).position;
      forward.pose.translation +=
          forward.pose.rotation * (x - finish.pose.Center()).normalized();
      auto approach = LocalMapSnapshot::Create(
          token2, {forward, middle, finish}, one, {});
      probe = before;
      probe.id = 3;
      work = {};
      Check(!trip.MatchMature(images, probe, *approach, 1., {}, work),
            "forward motion was mistaken for a return to the camera centre");
      // A displaced camera centre alone does not validate a measured ray.
      // A stale middle pixel must not resurrect a degenerate track.
      for (auto& p : evidence) p.baseline_pixel.x += 8;
      auto inconsistent = LocalMapSnapshot::Create(
          token2, {start, middle, finish}, evidence, {});
      probe = before;
      tracked = shifted;
      probe.id = tracked.id = 3;
      work = {};
      Check(!trip.MatchMature(images, probe, *inconsistent, 1., {}, work) &&
                trip.AlignMature(images, tracked, *inconsistent, work).empty(),
            "an invalid intermediate pixel manufactured depth support");
    }
    // Perturb the actual pixels while leaving the predicted pose alone.
    // A method that just reuses the projected centres must fail this check.
    auto translated = images;
    translated.left.release();
    cv::warpAffine(images.left, translated.left, cv::Matx23d(1, 0, 1, 0, 1, 0),
                   images.left.size());
    auto probe = before;
    probe.id = 2;
    TrackingWorkStatistics offset;
    Check(matcher.MatchMature(translated, probe, *model, 1., {}, offset) > 0,
          "a one-pixel innovation was not recovered");
    for (size_t i = initial_count; i < probe.observations.size(); ++i) {
      const auto& o = probe.observations[i];
      const auto measured = summarized[o.point].last_pixel + cv::Point2f(1, 0);
      Check(cv::norm(o.pixel - measured) < .2, "a prediction passed as a measured pixel");
    }
    auto stopped = older;
    stopped.pose = newest.pose;
    TrackingWorkStatistics rejected;
    Check(run(stopped, images, summarized, rejected) == 0 && !rejected.mature_attempts,
          "stationary views cannot manufacture parallax");
    auto masked = images;
    masked.left_mask = cv::Mat(images.left.size(), CV_8UC1, cv::Scalar(0));
    Check(run(older, masked, summarized, rejected) == 0, "masked reobservation");
    auto occluded = images;
    occluded.left = cv::Mat(images.left.size(), CV_8UC1, cv::Scalar(0));
    Check(run(older, occluded, summarized, rejected) == 0, "projection used without pixels");
    // Several equal peaks can pass a forward/backward check in a tiled image.
    auto repeated = images;
    repeated.left = cv::Mat(images.left.size(), CV_8UC1);
    for (int y = 0; y < repeated.left.rows; ++y)
      for (int x = 0; x < repeated.left.cols; ++x)
        repeated.left.at<uchar>(y, x) = (x % 3 + 3 * (y % 3)) * 28;
    RecentMapTracker ambiguous(reader.camera(), raw ? reader.model() : nullptr, factory, budget);
    ambiguous.Remember(repeated.left, newest);
    auto tiled = before;
    tiled.id = 2;
    TrackingWorkStatistics peaks;
    Check(!ambiguous.MatchMature(repeated, tiled, *model, 1., {}, peaks) &&
              peaks.mature_attempts > 0,
          "repeated texture produced an unverified match");
    TrackingWorkStatistics full;
    full.map_patch_matches = budget.max_local_additions;
    Check(!run(older, images, summarized, full) && !full.mature_attempts,
          "shared addition budget ignored");
    full = {};
    full.anchor_attempts = budget.max_local_candidates - 1;
    full.map_patch_attempts = 1;
    Check(!run(older, images, summarized, full) && !full.mature_attempts &&
              matcher.AlignMature(images, shifted, *model, full).empty(),
          "shared image search budget ignored");
    Check(!run(older, images, selected, rejected), "single-view point promoted");
    // The VI cache may keep dormant host pixels beyond the weak-tracking
    // interval without adding them to the recovery candidate list.
    auto late = before;
    late.timestamp += 5000000000LL;
    late.id = 3;
    matcher.Remember(images.left, late, true);
    Check(matcher.Requirements(10).host_frames.empty(), "aged host leaked to pose recovery");
    TrackingWorkStatistics revisited;
    Check(matcher.MatchMature(images, late, *model, 1., {}, revisited) > 0 &&
              revisited.mature_older_matches == revisited.mature_matches,
          "an older visible keyframe in the snapshot was silently ignored");
    matcher.Remember(images.left, late);
    Check(!matcher.MatchMature(images, late, *model, 1., {}, revisited),
          "disabled history could still use expired pixels");
    // A selected old keyframe can fall outside the entire full-image FIFO.
    // Its original subpixel location must still refer to measured intensity.
    auto tiny = budget;
    tiny.max_frames = 2;
    RecentMapTracker history(reader.camera(), raw ? reader.model() : nullptr,
                             factory, tiny);
    auto measured = newest;
    measured.observations = host.observations;
    history.Remember(images.left, measured, true, true);
    for (int id : {2, 3}) {
      measured.id = id;
      measured.timestamp += 5000000000LL;
      history.Remember(images.left, measured, true, true);
    }
    TrackingWorkStatistics archived;
    auto revisit = before;
    revisit.id = 4;
    revisit.timestamp = measured.timestamp + 500000000LL;
    Check(history.MatchMature(images, revisit, *model, 1., {}, archived) > 0 &&
              archived.mature_older_matches == archived.mature_matches &&
              archived.archive_matches == archived.mature_matches &&
              archived.archive_attempts <= 8,
          "old selected host has no measured pixels after full-image eviction");
    auto mismatched = newest;
    ++mismatched.timestamp;
    auto wrong = compact_token;
    ++wrong.reference_timestamp;
    auto foreign =
        LocalMapSnapshot::Create(wrong, {older, mismatched}, summarized, {});
    TrackingWorkStatistics missed;
    Check(!history.MatchMature(images, revisit, *foreign, 1., {}, missed) &&
              missed.mature_attempts == 0,
          "archived pixel reused across exposure timestamps");
    history.Remember(images.left, revisit);
    Check(!history.MatchMature(images, revisit, *model, 1., {}, missed) &&
              missed.mature_attempts == 0,
          "disabling history must clear archived pixels");
  }
  int prepared = 0;
  const auto prepare = [&](StereoFrame& f) {
    ++prepared;
    publisher.Stamp(f, .01, .02);
  };
  TrackingWorkStatistics stats;
  const int added = local.Refine(images, current, *snapshot, frontend,
                                 optimizer, prepare, &stats);
  Check(added >= 10 && added <= 40, "missing tracks were not reobserved");
  Check(prepared > 0 && stats.projection_attempts <= 100 &&
            stats.added_observations == static_cast<size_t>(added),
        "local work counts/preparation invalid");
  Check(current.observations.size() <= initial_count + 40,
        "local addition cap exceeded");
  bool nonparallel = false;
  if (rear)
    for (const auto& o : current.observations)
      Check(points[o.point].position.z() < 0,
            "rear associations clipped or replaced");
  for (const auto& o : current.observations) {
    Check(o.binding && o.binding->geometry == geometry &&
              o.binding->noise == noise &&
              o.binding->exposure_seconds[1] == .02,
          "local binding lost");
    if (raw && std::abs(o.right_y - o.pixel.y) > 1) nonparallel = true;
  }
  Check(!raw || nonparallel, "raw local path forced rectified right row");
  Check((current.pose.Center() - before.pose.Center()).norm() < .1 &&
            Eigen::AngleAxisd(current.pose.rotation *
                              before.pose.rotation.transpose())
                    .angle() < .03,
        "accepted local pose leap");
  if (raw) {
    FeatureParallelExecutor pool(4);
    RecentMapTracker parallel_local(reader.camera(), reader.model(),
                                   factory, budget, &pool);
    parallel_local.Remember(images.left, host);
    auto parallel_frame = before;
    TrackingWorkStatistics parallel_stats;
    StereoLkPyramids stereo_pyramids(images);
    auto stereo_matches = before.observations;
    frontend.MatchStereo(stereo_pyramids, stereo_matches);
    const int parallel_added = parallel_local.Refine(
        stereo_pyramids, parallel_frame, *snapshot, frontend, optimizer, prepare,
        &parallel_stats);
    Check(parallel_added == added &&
              parallel_stats.projection_attempts == stats.projection_attempts &&
              parallel_frame.observations.size() == current.observations.size(),
          "parallel local recovery changed support");
    for (size_t i = 0; i < current.observations.size(); ++i) {
      const auto& a = current.observations[i];
      const auto& b = parallel_frame.observations[i];
      Check(a.point == b.point && a.pixel == b.pixel &&
                a.right == b.right && a.right_y == b.right_y,
            "parallel local recovery changed measurement order or pixels");
    }
    Check(parallel_frame.pose.translation.isApprox(current.pose.translation,
                                                    1e-12) &&
              parallel_frame.pose.rotation.isApprox(current.pose.rotation,
                                                    1e-12),
          "parallel local recovery changed the fitted pose");
    auto exposure_images = images;
    exposure_images.left = images.left.clone();
    exposure_images.left_exposure_seconds = .005;
    const auto original_pixels = exposure_images.left.clone();
    auto exposure_frame = before;
    for (auto& observation : exposure_frame.observations)
      observation.binding.reset();
    publisher.Stamp(exposure_frame, .005, .02);
    const int exposure_added = local.Refine(
        exposure_images, exposure_frame, *snapshot, frontend, optimizer,
        [&](StereoFrame& f) { publisher.Stamp(f, .005, .02); });
    Check(exposure_added == added &&
              exposure_frame.observations.size() == current.observations.size(),
          "local map recovery must not depend on exposure metadata");
    Check(cv::norm(exposure_images.left, original_pixels, cv::NORM_INF) == 0,
          "local photometric matching mutated input pixels");
  }
  auto limited_budget = budget;
  limited_budget.max_local_candidates = 5;
  limited_budget.max_frames = 2;
  RecentMapTracker limited(reader.camera(), raw ? reader.model() : nullptr,
                           factory, limited_budget);
  limited.Remember(images.left, host);
  auto limited_frame = before;
  TrackingWorkStatistics limited_work;
  Check(limited.Refine(images, limited_frame, *snapshot, frontend, optimizer,
                       prepare, &limited_work) == 0 &&
            limited_work.projection_attempts == 5 && limited_work.truncated &&
            limited_frame.observations.size() == before.observations.size(),
        "candidate work cap or rejection rollback missing");
  for (int id = 1; id < 5; ++id) {
    auto cached = host;
    cached.id = id;
    cached.timestamp += id * 1000000;
    limited.Remember(images.left, cached);
  }
  Check(limited.Requirements(100).host_frames.size() == 2,
        "image cache hard cap missing");
  if (!rear) {
    auto decoy_host = host;
    decoy_host.id = 1;
    decoy_host.timestamp += 50000000;
    decoy_host.observations.erase(
        decoy_host.observations.begin(),
        decoy_host.observations.begin() + initial_count);
    for (auto& o : decoy_host.observations) o.binding.reset();
    publisher.Stamp(decoy_host, .01, .02);
    auto ranked_token = token;
    ranked_token.reference_frame = decoy_host.id;
    ranked_token.reference_timestamp = decoy_host.timestamp;
    auto ranked_snapshot = LocalMapSnapshot::Create(
        ranked_token, {host, decoy_host}, selected, {});
    auto ranked_budget = budget;
    ranked_budget.max_local_candidates = 25;
    RecentMapTracker ranked(reader.camera(), raw ? reader.model() : nullptr,
                            factory, ranked_budget);
    ranked.Remember(images.left, host);
    ranked.Remember(cv::Mat::zeros(images.left.size(), CV_8U), decoy_host);
    auto query = before;
    query.id = 2;
    for (auto& o : query.observations) o.binding.reset();
    publisher.Stamp(query, .01, .02);
    TrackingWorkStatistics ranked_work;
    Check(ranked.Refine(images, query, *ranked_snapshot, frontend, optimizer,
                        prepare, &ranked_work) >= 10 &&
              ranked_work.projection_attempts <= 25,
          "covisible host must receive projection work before newer decoy");
  }
  auto displaced = before;
  displaced.pose.translation.x() += .3;
  const auto displaced_pose = displaced.pose.translation;
  Check(local.Refine(images, displaced, *snapshot, frontend, optimizer,
                     prepare) == 0 &&
            displaced.pose.translation == displaced_pose &&
            displaced.observations.size() == before.observations.size(),
        "large pose inconsistency accepted or rollback lost");
  auto original = current;
  StereoImages blank{cv::Mat::zeros(images.left.size(), CV_8U),
                     cv::Mat::zeros(images.right.size(), CV_8U)};
  Check(local.Refine(blank, current, *snapshot, frontend, optimizer, prepare) ==
                0 &&
            current.observations.size() == original.observations.size() &&
            current.pose.translation == original.pose.translation,
        "failed local refinement did not roll back");
}
void RearFixture(const std::filesystem::path& root) {
  keyframe_test::Fixture(root);
  for (int side = 0; side < 2; ++side) {
    const auto path = root / (side ? "cam1" : "cam0") / "sensor.yaml";
    std::ifstream in(path);
    std::string yaml(std::istreambuf_iterator<char>(in), {});
    yaml.replace(yaml.find("radial-tangential"), 17, "equidistant");
    yaml.replace(yaml.find("350,350,320,240"), 15, "100,100,320,240");
    std::ofstream(path) << yaml;
  }
  EurocReader reader(root, StereoImageMode::kRawModel);
  const auto& rig = reader.model()->rig();
  cv::Mat left(480, 640, CV_8U), right;
  cv::RNG rng(745);
  rng.fill(left, cv::RNG::UNIFORM, 20, 220);
  cv::GaussianBlur(left, left, {3, 3}, .7);
  for (int y = 0; y < left.rows; ++y)
    for (int x = 0; x < left.cols; ++x) {
      Vector3 ray;
      if (!rig.UnprojectLeft({double(x), double(y)}, ray) || ray.x() < .05)
        left.at<unsigned char>(y, x) = 0;
    }
  cv::Mat mx(left.size(), CV_32F, cv::Scalar(-1)), my = mx.clone();
  const Vector3 center = -rig.rotation().transpose() * rig.translation();
  for (int y = 0; y < left.rows; ++y)
    for (int x = 0; x < left.cols; ++x) {
      Vector3 ray;
      if (!rig.UnprojectRight({double(x), double(y)}, ray)) continue;
      ray = rig.rotation().transpose() * ray;
      if (ray.x() < .05) continue;
      const Vector3 point = center + ray * ((2 - center.x()) / ray.x());
      Eigen::Vector2d pixel;
      if (!rig.ProjectLeft(point, pixel)) continue;
      mx.at<float>(y, x) = pixel.x();
      my.at<float>(y, x) = pixel.y();
    }
  cv::remap(left, right, mx, my, cv::INTER_LINEAR);
  for (int side = 0; side < 2; ++side)
    Check(
        cv::imwrite(
            (root / (side ? "cam1" : "cam0") / "data/1000000000.png").string(),
            side ? right : left),
        "rear image write");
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
      MissingTracks(argv[1], mode);
    }
    RearFixture(std::filesystem::path(argv[1]) / "rear");
    MissingTracks(std::filesystem::path(argv[1]) / "rear",
                  StereoImageMode::kRawModel, true);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
