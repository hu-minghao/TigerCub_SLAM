#include "tiger_vslam/euroc_long_term_pipeline.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/long_term_map.h"
#include "tiger_vslam/observation_contract.h"
#include "tiger_vslam/stereo.h"
#include "tiger_vslam/stereo_factor_factory.h"
#include "tiger_vslam/trajectory_output.h"

namespace keyframe {
void FallbackToLongTerm(
    const StereoSequence& reader, const std::filesystem::path& output,
    const StereoConfig& config, const PipelineHooks& hooks,
    std::shared_ptr<const StereoObservationGeometry> geometry,
    std::shared_ptr<const ObservationNoise> noise,
    std::shared_ptr<const StereoFactorFactory> factory, SessionId session,
    StereoOptimizer& optimizer, std::vector<TrajectoryPoseRow> prior,
    int first_frame, int count) {
  std::filesystem::create_directories(output);
  LongTermMapView view(config.long_term_fallback_input,
                       config.long_term_cache_bytes,
                       reader.leftGeometry().workingCalibrationVersion(),
                       reader.rightGeometry().workingCalibrationVersion(),
                       noise ? noise->version() : std::string{});
  LongTermTrackingAdapter adapter(view);
  ObservationPublisher publisher(session, geometry, noise);
  LongTermRelocalizationOptions options;
  options.max_keyframes = config.long_term_keyframes;
  options.max_descriptor_bytes = config.long_term_cache_bytes;
  const auto started = std::chrono::steady_clock::now();
  int recovered = 0;
  for (int id = first_frame; id < count; ++id) {
    if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
    const auto images = reader.Read(id);
    StereoFrame frame;
    frame.id = id;
    frame.timestamp = reader.timestamps()[id];
    const auto prepare = [&](StereoFrame& target) {
      publisher.Stamp(target, images.left_exposure_seconds,
                      images.right_exposure_seconds);
    };
    options.timestamp = frame.timestamp;
    const bool ok =
        adapter.Recover(images.left, frame, optimizer, prepare, options);
    recovered += ok;
    auto row = CaptureTrajectoryPoseRow(frame);
    row.valid = ok;
    if (!ok) row.status = "lost";
    prior.push_back(std::move(row));
  }
  WriteTrajectoryFiles(output, "trajectory.csv", "trajectory.tum", prior,
                       reader.rectification());
  WriteTrajectoryFiles(output, "progress.csv", "progress.tum", prior,
                       reader.rectification());
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  std::ofstream manifest(output / "run.json");
  if (!manifest) throw std::runtime_error("Cannot write fallback manifest");
  manifest << std::setprecision(17)
           << "{\"completed\":true,\"mode\":\"long_term_fallback\","
              "\"frames\":"
           << prior.size() << ",\"recovered\":" << recovered
           << ",\"fallback_start\":" << first_frame
           << ",\"elapsed_s\":" << seconds
           << ",\"long_term_map\":{\"namespace\":" << view.namespace_id()
           << ",\"archive_keyframes\":" << view.header().keyframe_count
           << "}}\n";
  std::cout << "Fallback completed " << prior.size() << " frames, recovered "
            << recovered << " from " << first_frame << "; " << output
            << std::endl;
}
void ProcessLongTermLocalization(
    const StereoSequence& reader, const std::filesystem::path& output,
    const StereoConfig& config, const PipelineHooks& hooks,
    std::shared_ptr<const StereoObservationGeometry> geometry,
    std::shared_ptr<const ObservationNoise> noise,
    std::shared_ptr<const StereoFactorFactory> factory, SessionId session) {
  std::filesystem::create_directories(output);
  LongTermMapView view(config.long_term_map_input, config.long_term_cache_bytes,
                       reader.leftGeometry().workingCalibrationVersion(),
                       reader.rightGeometry().workingCalibrationVersion(),
                       noise ? noise->version() : std::string{});
  LongTermTrackingAdapter adapter(view);
  StereoOptimizer optimizer(reader.camera(), factory);
  ObservationPublisher publisher(session, geometry, noise);
  LongTermRelocalizationOptions options;
  options.max_keyframes = config.long_term_keyframes;
  options.max_descriptor_bytes = config.long_term_cache_bytes;
  int count = static_cast<int>(reader.timestamps().size());
  if (config.max_frames > 0) count = std::min(count, config.max_frames);
  if (hooks.started) hooks.started(reader, count);
  const auto started = std::chrono::steady_clock::now();
  std::vector<TrajectoryPoseRow> rows;
  rows.reserve(static_cast<size_t>(count));
  int recovered = 0;
  for (int id = 0; id < count; ++id) {
    if (hooks.cancel_checkpoint) hooks.cancel_checkpoint();
    const auto images = reader.Read(id);
    StereoFrame frame;
    frame.id = id;
    frame.timestamp = reader.timestamps()[id];
    const auto prepare = [&](StereoFrame& target) {
      publisher.Stamp(target, images.left_exposure_seconds,
                      images.right_exposure_seconds);
    };
    options.timestamp = frame.timestamp;
    const bool ok =
        adapter.Recover(images.left, frame, optimizer, prepare, options);
    recovered += ok;
    auto row = CaptureTrajectoryPoseRow(frame);
    row.valid = ok;
    if (!ok) row.status = "lost";
    rows.push_back(std::move(row));
    if (ok && hooks.frame) {
      // Long-term mode has no live map; still expose the recovered frame.
      hooks.frame(images, {frame}, {}, {}, {});
    }
    if (ok && hooks.display_frame) {
      DisplayFrame display;
      display.images = images;
      display.frame = std::make_shared<const StereoFrame>(std::move(frame));
      hooks.display_frame(std::move(display));
    }
  }
  WriteTrajectoryFiles(output, "trajectory.csv", "trajectory.tum", rows,
                       reader.rectification());
  WriteTrajectoryFiles(output, "progress.csv", "progress.tum", rows,
                       reader.rectification());
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  std::ofstream manifest(output / "run.json");
  if (!manifest) throw std::runtime_error("Cannot write long-term manifest");
  manifest << std::setprecision(17)
           << "{\"completed\":true,\"mode\":\"long_term_localization\","
              "\"frames\":"
           << rows.size() << ",\"recovered\":" << recovered
           << ",\"keyframes\":0,\"landmarks\":0,\"elapsed_s\":" << seconds
           << ",\"long_term_map\":{\"namespace\":" << view.namespace_id()
           << ",\"archive_keyframes\":" << view.header().keyframe_count
           << ",\"archive_points\":" << view.header().point_count
           << ",\"max_keyframes\":" << options.max_keyframes
           << ",\"cache_bytes\":" << config.long_term_cache_bytes << "}}\n";
  std::cout << "Completed " << rows.size()
            << " long-term localization frames in " << seconds
            << " seconds; recovered " << recovered << "; " << output
            << std::endl;
  if (hooks.finished) hooks.finished({}, {}, {});
}
}  // namespace keyframe
