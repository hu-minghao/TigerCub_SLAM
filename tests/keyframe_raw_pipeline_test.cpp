#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "keyframe_frontend_fixture.h"
#include "tiger_vslam/map_export.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/runtime_data.h"
#include "tiger_vslam/stereo_factor_factory.h"
using namespace keyframe;
namespace {
void Check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
using keyframe_test::Fixture;
void RearPipeline(const std::filesystem::path& root) {
  Fixture(root / "input");
  for (int side = 0; side < 2; ++side) {
    const auto path = root / "input" / (side ? "cam1" : "cam0") / "sensor.yaml";
    std::ifstream in(path);
    std::string yaml(std::istreambuf_iterator<char>(in), {});
    yaml.replace(yaml.find("radial-tangential"), 17, "equidistant");
    yaml.replace(yaml.find("350,350,320,240"), 15, "100,100,320,240");
    std::ofstream(path) << yaml;
  }
  EurocReader reader(root / "input", StereoImageMode::kRawModel);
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
    for (int id = 0; id < 6; ++id) {
      const auto name = std::to_string(1000000000LL + id * 50000000LL) + ".png";
      Check(cv::imwrite(
                (root / "input" / (side ? "cam1" : "cam0") / "data" / name)
                    .string(),
                side ? right : left),
            "rear image write");
    }
  StereoConfig config;
  config.image_mode = StereoImageMode::kRawModel;
  config.features = 400;
  config.max_frames = 3;
  config.keyframe_gap = 1;
  config.ba_iterations = 2;
  config.stereo_temporal_cycle = true;
  config.profile_frontend = true;
  int checked = 0;
  PipelineHooks hooks;
  hooks.frame = [&](const auto&, const auto& frames, const auto& points,
                    const auto&, const auto&) {
    int rear = 0;
    for (const auto& o : frames.back().observations)
      rear += frames.back().pose.Transform(points.at(o.point).position).z() < 0;
    Check(rear >= 15, "raw pipeline lost rear-bearing observations");
    ++checked;
  };
  hooks.finished = [&](const auto& frames, const auto& points, const auto&) {
    std::ifstream csv(root / "output/landmark_quality.csv");
    Check(bool(csv), "rear production quality report missing at finished");
    std::string line, field;
    std::getline(csv, line);
    std::istringstream header(line);
    std::vector<std::string> columns;
    while (std::getline(header, field, ',')) columns.push_back(field);
    const auto column = [&](const std::string& name) {
      const auto it = std::find(columns.begin(), columns.end(), name);
      Check(it != columns.end(), "rear quality CSV missing field");
      return static_cast<size_t>(it - columns.begin());
    };
    const auto reason = column("final_reason"),
               distance = column("final_distance"), dof = column("final_dof");
    int rear_quality = 0;
    while (std::getline(csv, line)) {
      std::istringstream row(line);
      std::vector<std::string> fields;
      while (std::getline(row, field, ',')) fields.push_back(field);
      const size_t point = std::stoull(fields[0]);
      if (frames.front().pose.Transform(points.at(point).position).z() >= 0)
        continue;
      if (fields[reason] == "available") {
        Check(fields[dof] == "4" && std::stod(fields[distance]) > 0,
              "rear quality used rectified DOF or nonpositive z distance");
        ++rear_quality;
      }
    }
    Check(rear_quality >= 15, "rear production references lost valid geometry");
  };
  ProcessEuroc(root / "input", root / "output", config, hooks);
  Check(checked == 3, "rear raw pipeline did not track");
}
void Recovery(const std::filesystem::path& root) {
  EurocReader reader(root, StereoImageMode::kRawModel);
  auto geometry = std::make_shared<const StereoObservationGeometry>(
      reader.camera(), reader.physicalModel(), reader.model(),
      reader.leftGeometry(), reader.rightGeometry());
  const auto session = NewObservationSession();
  ObservationPublisher publisher(session, geometry);
  auto factory = std::make_shared<const StereoFactorFactory>(reader.camera(),
                                                             geometry, session);
  StereoOptimizer optimizer(reader.camera(), factory);
  const auto image = reader.Read(0).left;
  std::vector<cv::KeyPoint> keys;
  cv::ORB::create(2000)->detect(image, keys);
  StereoFrame reference;
  std::vector<Landmark> points;
  for (const auto& key : keys) {
    if (key.octave != 0) continue;
    Vector3 ray;
    if (!reader.model()->rig().UnprojectLeft({key.pt.x, key.pt.y}, ray))
      continue;
    reference.observations.push_back(
        {static_cast<int>(points.size()), key.pt, -1});
    points.push_back({ray * (4 + .1 * (points.size() % 7))});
  }
  publisher.Stamp(reference);
  Relocalizer relocalizer;
  relocalizer.Remember(image, reference);
  StereoFrame recovered;
  recovered.id = 8;
  recovered.timestamp = 2000000000;
  Check(!relocalizer.Recover(image, recovered, points, optimizer),
        "strict recovery accepted unbound observations");
  bool prepared = false;
  Check(relocalizer.Recover(image, recovered, points, optimizer,
                            [&](StereoFrame& proposal) {
                              prepared = true;
                              publisher.Stamp(proposal, .01, .01);
                            }) &&
            prepared && recovered.observations.size() >= 30,
        "recovery prepare must run before strict optimization");
}
std::string Read(const std::filesystem::path& path) {
  std::ifstream stream(path);
  Check(bool(stream), "output missing");
  return std::string(std::istreambuf_iterator<char>(stream), {});
}
}  // namespace
int main(int argc, char** argv) {
  try {
    Check(argc == 2, "root required");
    const std::filesystem::path root = argv[1];
    Fixture(root / "input");
    Recovery(root / "input");
    RearPipeline(root / "rear");
    StereoConfig config;
    config.image_mode = StereoImageMode::kRawModel;
    config.max_frames = 6;
    config.features = 800;
    config.pixel_noise.left = {1.2, 1.1, .1};
    config.pixel_noise.right = {1.5, 1.2, -.1};
    config.pixel_noise.inlier_confidence = .96;
    config.keyframe_gap = 2;
    config.ba_iterations = 2;
    config.stereo_temporal_cycle = true;
    config.profile_frontend = config.record_online_odometry = true;
    config.photometric_stereo = true;
    std::shared_ptr<const StereoObservationGeometry> geometry;
    SessionId session = 0;
    std::shared_ptr<const ObservationNoise> noise;
    std::shared_ptr<const StereoModelContext> reader_model;
    int seen = 0;
    int maps = 0;
    size_t point_count = 0, key_count = 0;
    std::shared_ptr<const MapBundle> paused_map;
    std::shared_ptr<const MapBundle> final_map;
    PipelineHooks hooks;
    int tracked_count = 0;
    hooks.tracking = [&](const TrackingResult& result) {
      Check(result.map_version && result.source_token &&
                result.geometry_generation && result.reference_timestamp,
            "production snapshot metadata missing");
      Check(result.frame.id == 0
                ? *result.map_version > 0
                : result.source_token->reference_frame == result.frame.id - 1,
            "bootstrap/precommit token incorrect");
      Check(result.frame.observations.size() <=
                static_cast<size_t>(config.tracking_budget.max_observations),
            "production observation cap exceeded");
      ++tracked_count;
    };
    hooks.before_frame_capture = [&](const auto& capture) {
      if (seen == 2) capture();
    };
    hooks.map_ready = [&](auto bundle) {
      ++maps;
      Check(bundle->poses.size() == static_cast<size_t>(seen),
            "raw map callback must capture all processed poses");
      Check(bundle->geometry == geometry &&
                bundle->rectification.isIdentity() &&
                bundle->geometry->kind() == StereoFactorKind::kModelPixel &&
                bundle->points.size() == point_count &&
                bundle->keyframe_ids.size() == key_count &&
                bundle->keyframes.empty() && bundle->vocabulary_path.empty(),
            "raw map callback lost calibration or complete map");
      if (seen == 2)
        paused_map = std::move(bundle);
      else
        final_map = std::move(bundle);
    };
    hooks.started = [&](const EurocReader& reader, int count) {
      reader_model = reader.model();
      Check(count == 6 && reader.model() == reader.physicalModel() &&
                reader.rectification().isIdentity(),
            "raw reader setup");
    };
    hooks.frame = [&](const StereoImages&, const auto& frames,
                      const auto& points, const auto& keys,
                      const auto& diagnostics) {
      ++seen;
      point_count = points.size();
      key_count = keys.size();
      const auto& frame = frames.back();
      const auto& pose = diagnostics.online_pose;
      Check(
          pose && pose->frame == frame.id &&
              pose->timestamp_ns == frame.timestamp &&
              pose->frontend_seq == static_cast<uint64_t>(seen) &&
              pose->map_revision > 0 &&
              pose->global_epoch == diagnostics.correction.epoch,
          "raw runtime must publish the same frame and committed map version");
      const auto map_from_body =
          Compose(pose->map_from_odom, pose->odom_from_body);
      Check(pose->map_from_body.rotation.isApprox(map_from_body.rotation,
                                                  1e-10) &&
                pose->map_from_body.translation.isApprox(
                    map_from_body.translation, 1e-10),
            "raw runtime must publish a consistent map/odom/body chain");
      Check(frame.observations.size() >= 30, "raw landmarks lost");
      for (const auto& o : frame.observations) {
        Check(bool(o.binding), "production observation unbound");
        if (!geometry) {
          geometry = o.binding->geometry;
          session = o.binding->session;
          noise = o.binding->noise;
        }
        Check(geometry->workingModel() == reader_model &&
                  o.binding->geometry == geometry &&
                  o.binding->session == session && o.binding->frame == frame.id,
              "identity drift");
        const auto group = DescribeObservation(o);
        Check(group.kind == StereoFactorKind::kModelPixel &&
                  group.residual_dimension == (o.right >= 0 ? 4 : 2),
              "wrong production factor");
        Check(o.binding->noise == noise &&
                  noise->config().left.sigma_u ==
                      config.pixel_noise.left.sigma_u &&
                  noise->config().right.correlation ==
                      config.pixel_noise.right.correlation &&
                  noise->config().inlier_confidence ==
                      config.pixel_noise.inlier_confidence,
              "production noise identity/config drift");
        Check(o.binding->exposure_seconds[0] == .01, "exposure lost");
      }
      Check(pose->session == session, "online pose map session drift");
    };
    hooks.finished = [&](const auto& frames, const auto& points,
                         const auto& keys) {
      Check(
          frames.size() == 6 && keys.size() >= 3 && keys.size() < frames.size(),
          "raw BA/drain incomplete");
      for (const auto& f : frames)
        Check(f.pose.translation.norm() < .03, "static raw pose drift");
      Check(final_map && final_map->keyframe_ids == keys,
            "final raw map missing");
      for (size_t i = 0; i < frames.size(); ++i)
        Check(final_map->poses[i].pose.translation.isApprox(
                  frames[i].pose.translation),
              "final map missed final pose refinement");
      for (size_t i = 0; i < points.size(); ++i)
        Check(final_map->points[i].isApprox(points[i].position),
              "final map missed final bundle points");
    };
    ProcessEuroc(root / "input", root / "output", config, hooks);
    Check(seen == 6 && tracked_count == 6, "raw Track was not exercised");
    const auto pose_csv = Read(root / "output/online_poses.csv");
    Check(std::count(pose_csv.begin(), pose_csv.end(), '\n') == 7,
          "online poses must contain one row per published frame");
    const auto budget_csv = Read(root / "output/tracking_budget.csv");
    Check(
        budget_csv.find("projection_attempts,added_observations,skipped_hosts,"
                        "truncated,soft_time_exceeded") != std::string::npos &&
            budget_csv.find("near_reference,near_flow,near_after_prefilter,near_tracked,"
                            "temporal_corners,temporal_forward,temporal_triangulated,"
                            "temporal_verified,candidates_before,candidates_carried,"
                            "candidates_after,near_dominated,history_added,background_refit,"
                            "candidates_recovered") !=
                std::string::npos &&
            std::count(budget_csv.begin(), budget_csv.end(), '\n') == 7,
        "budget telemetry missing rows/schema");
    Check(maps == 2 && paused_map && paused_map->poses.size() == 2,
          "raw paused and final map callbacks missing");
    const auto manifest = Read(root / "output/run.json");
    for (const auto& item :
         {"\"completed\":true", "\"image_processing\":\"raw\"",
          "\"pose_frame\":\"physical_cam0\"", "\"factor_kind\":\"model_pixel\"",
          "\"local_ba\":true", "\"completed\":true"})
      Check(manifest.find(item) != std::string::npos,
            "run manifest metadata missing");
    Check(manifest.find(geometry->left().id()) != std::string::npos &&
              manifest.find(geometry->physicalModel()->fingerprint()) !=
                  std::string::npos &&
              manifest.find("\"session_id\":" + std::to_string(session)) !=
                  std::string::npos,
          "manifest identity mismatch");
    Check(noise && manifest.find(noise->version()) != std::string::npos,
          "manifest differs from production bound noise");
    Check(Read(root / "output/trajectory.csv").size() > 50,
          "trajectory missing");
    auto rectified = config;
    rectified.image_mode = StereoImageMode::kRectified;
    rectified.save_map = true;
    PipelineHooks rectified_hooks;
    bool rectified_map = false;
    rectified_hooks.map_ready = [&](auto bundle) {
      Check(bundle->geometry &&
                bundle->geometry->kind() == StereoFactorKind::kRectifiedStereo,
            "rectified final snapshot lost geometry");
      rectified_map = true;
    };
    ProcessEuroc(root / "input", root / "rectified", rectified,
                 rectified_hooks);
    Check(rectified_map, "rectified completion must publish a calibrated map");
    const auto rectified_manifest = Read(root / "rectified/run.json");
    Check(
        rectified_manifest.find("\"pose_frame\":\"physical_cam0\"") !=
                std::string::npos &&
            rectified_manifest.find(
                "\"state_pose_frame\":\"rectified_cam0\"") != std::string::npos,
        "rectified export/state pose frames must be distinct");
    EurocReader rectified_reader(root / "input");
    std::istringstream trajectory(Read(root / "rectified/trajectory.csv"));
    std::string row;
    std::getline(trajectory, row);
    std::getline(trajectory, row);
    std::replace(row.begin(), row.end(), ',', ' ');
    std::istringstream values(row);
    int64_t timestamp;
    double x, y, z, qx, qy, qz, qw;
    values >> timestamp >> x >> y >> z >> qx >> qy >> qz >> qw;
    Check(bool(values) && !rectified_reader.rectification().isIdentity(1e-4) &&
              Eigen::Quaterniond(qw, qx, qy, qz)
                  .toRotationMatrix()
                  .isApprox(rectified_reader.rectification(), 1e-10),
          "rectified trajectory must export physical cam0 orientation");
    rectified.save_map = false;
    rectified.stereo_temporal_cycle = rectified.record_online_odometry = false;
    rectified.map_input = root / "rectified/visual_map.bin";
    PipelineHooks replay_hooks;
    replay_hooks.tracking = [](const TrackingResult&) {
      throw std::runtime_error("Archive replay invented a tracking result");
    };
    ProcessEuroc(root / "input", root / "archive_replay", rectified,
                 replay_hooks);
    Check(
        Read(root / "archive_replay/run.json").find("\"map_replayed\":true") !=
            std::string::npos,
        "legacy archive replay failed with strict factory");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
