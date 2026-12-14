#include <iostream>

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
