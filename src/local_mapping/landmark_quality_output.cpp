#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <stdexcept>

#include "tiger_vslam/landmark_quality_report.h"
#include "tiger_vslam/stereo_factor_factory.h"

namespace keyframe {
namespace {
void Finish(std::ofstream& file, const char* name) {
  file.flush();
  if (!file) throw std::runtime_error(std::string("Cannot write ") + name);
  file.close();
  if (!file) throw std::runtime_error(std::string("Cannot close ") + name);
}
void Number(std::ostream& out, double value) {
  if (std::isfinite(value)) out << value;
}
void OptionalId(std::ostream& out, int id) {
  if (id >= 0) out << id;
}
void Support(std::ostream& out, const LandmarkSupport& s) {
  out << s.frames << ',' << s.keyframes << ',';
  OptionalId(out, s.first_frame);
  out << ',';
  OptionalId(out, s.last_frame);
  out << ',';
  OptionalId(out, s.first_keyframe);
  out << ',';
  OptionalId(out, s.last_keyframe);
}
void Quality(std::ostream& out, const LandmarkQuality& q) {
  out << LandmarkQualityReasonName(q.reason) << ',' << q.dof << ',';
  Number(out, q.distance);
  out << ',';
  Number(out, q.sigma);
  out << ',';
  Number(out, q.relative_sigma);
  out << ',';
  Number(out, q.parallax_radians);
  out << ',';
  Number(out, q.squared_error);
  out << ',';
  Number(out, q.chi_square_threshold);
  out << ',';
  if (q.available()) out << q.inlier;
  out << ',';
  if (q.available()) out << q.weak_depth;
}
void Counts(std::ostream& out, const std::map<std::string, size_t>& counts) {
  out << '{';
  bool comma = false;
  for (const auto& [name, count] : counts) {
    if (comma) out << ',';
    out << '"' << name << "\":" << count;
    comma = true;
  }
  out << '}';
}
void Histogram(std::ostream& out, const std::array<size_t, 7>& histogram) {
  out << '[';
  for (size_t i = 0; i < histogram.size(); ++i) {
    if (i) out << ',';
    out << histogram[i];
  }
  out << ']';
}
void Csv(const std::filesystem::path& path, const LandmarkQualityReport& report,
         const LandmarkOriginSnapshot& origins,
         const std::function<void()>& checkpoint) {
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error("Cannot open landmark quality CSV");
  csv.imbue(std::locale::classic());
  csv << std::setprecision(17) << "point,canonical,source,birth_keyframe";
  for (const auto* prefix : {"raw", "canonical"})
    csv << ',' << prefix << "_frames," << prefix << "_keyframes," << prefix
        << "_first_frame," << prefix << "_last_frame," << prefix
        << "_first_keyframe," << prefix << "_last_keyframe";
  csv << ",hint";
  for (const auto* prefix : {"birth", "final"})
    csv << ',' << prefix << "_reason," << prefix << "_dof," << prefix
        << "_distance," << prefix << "_sigma," << prefix << "_relative_sigma,"
        << prefix << "_parallax_radians," << prefix << "_squared_error,"
        << prefix << "_chi_square_threshold," << prefix << "_inlier," << prefix
        << "_weak_depth";
  csv << ",reference_frame,canonical_support_state,birth_host_keyframe\n";
  for (size_t i = 0; i < report.rows.size(); ++i) {
    if (checkpoint && i % 64 == 0) checkpoint();
    const auto& row = report.rows[i];
    const auto& origin = origins.origins[i];
    csv << i << ',' << row.canonical << ',' << LandmarkSourceName(origin.source)
        << ',';
    OptionalId(csv, origin.birth_keyframe);
    csv << ',';
    Support(csv, row.raw);
    csv << ',';
    Support(csv, row.merged);
    csv << ',' << row.hint << ',';
    Quality(csv, row.birth);
    csv << ',';
    Quality(csv, row.current);
    csv << ',';
    OptionalId(csv, row.reference_frame);
    csv << ',' << LandmarkStateName(row.group_support_state) << ',';
    if (origin.cross_keyframe)
      OptionalId(csv, origin.cross_keyframe->host_keyframe);
    csv << '\n';
  }
  Finish(csv, "landmark quality CSV");
}
}  // namespace
void WriteLandmarkQualityReport(const std::filesystem::path& output,
                                bool profile,
                                const LandmarkOriginSnapshot& origins,
                                const std::vector<StereoFrame>& frames,
                                const std::vector<Landmark>& points,
                                const StereoFactorFactory& factory,
                                const std::function<int(int)>& canonicalize,
                                const std::function<void()>& checkpoint,
                                int active_window_start) {
  const auto started = std::chrono::steady_clock::now();
  const auto report =
      BuildLandmarkQualityReport(origins, frames, points, factory, canonicalize,
                                 checkpoint, active_window_start);
  if (profile)
    Csv(output / "landmark_quality.csv", report, origins, checkpoint);
  if (checkpoint) checkpoint();
  const auto pending = output / "landmark_quality.json.pending";
  std::ofstream json(pending);
  if (!json) throw std::runtime_error("Cannot open landmark quality JSON");
  json.imbue(std::locale::classic());
  json << std::setprecision(17)
       << "{\"schema_version\":1,\"completed\":true,\"mode\":\"statistics_"
          "only\","
          "\"maintenance_enabled\":false,\"session_id\":"
       << factory.session();
  const auto& geometry = factory.geometry();
  json << ",\"source_calibration_fingerprint\":";
  if (geometry)
    json << std::quoted(geometry->physicalModel()->fingerprint());
  else
    json << "null";
  json << ",\"working_calibration_fingerprint\":";
  if (geometry)
    json << std::quoted(geometry->workingModel()->fingerprint());
  else
    json << "null";
  json << ",\"noise_version\":";
  if (factory.noise())
    json << std::quoted(factory.noise()->version());
  else
    json << "null";
  const bool mono = geometry && geometry->workingModel()->monocular();
  const bool raw = factory.kind() == StereoFactorKind::kModelPixel;
  json << ",\"factor_kind\":\""
       << (mono ? "monocular_left" : raw ? "model_pixel" : "rectified_stereo")
       << "\",\"distance_metric\":\""
       << (raw ? "range" : "z")
       << "\",\"alias_history\":\"current_session_only\",\"archive_birth_"
          "history_available\":false"
       << ",\"raw_points\":" << points.size()
       << ",\"canonical_points\":" << report.canonical_points
       << ",\"source_counts\":";
  Counts(json, report.sources);
  json << ",\"hint_counts\":";
  Counts(json, report.hints);
  json << ",\"canonical_support_state_counts\":";
  Counts(json, report.group_support_states);
  json << ",\"birth_reason_counts\":";
  Counts(json, report.birth_reasons);
  json << ",\"final_reason_counts\":";
  Counts(json, report.current_reasons);
  json << ",\"relative_sigma_bins\":[0,0.05,0.1,0.25,0.5,1,null]"
          ",\"birth_relative_sigma_histogram\":";
  Histogram(json, report.birth_histogram);
  json << ",\"final_relative_sigma_histogram\":";
  Histogram(json, report.current_histogram);
  json << ",\"birth_weak_depth\":" << report.birth_weak_depth
       << ",\"final_weak_depth\":" << report.current_weak_depth
       << ",\"scanned_frames\":" << report.scanned_frames
       << ",\"scanned_observations\":" << report.scanned_observations
       << ",\"birth_evaluations\":" << report.birth_evaluations
       << ",\"reference_evaluations\":" << report.reference_evaluations
       << ",\"retained_payload_bytes\":"
       << origins.origins.size() * sizeof(LandmarkOrigin)
       << ",\"retained_capacity_bytes\":" << origins.retained_capacity_bytes
       << ",\"origin_snapshot_payload_bytes\":"
       << origins.origins.size() * sizeof(LandmarkOrigin)
       << ",\"origin_snapshot_capacity_bytes\":"
       << origins.origins.capacity() * sizeof(LandmarkOrigin)
       << ",\"report_temporary_payload_bytes\":"
       << report.temporary_payload_bytes
       << ",\"report_temporary_capacity_bytes\":"
       << report.temporary_capacity_bytes
       << ",\"scan_evaluation_ms\":" << report.diagnostics_ms
       << ",\"diagnostics_ms\":"
       << std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - started)
              .count()
       << "}\n";
  Finish(json, "landmark quality JSON");
  if (checkpoint) checkpoint();
  std::filesystem::rename(pending, output / "landmark_quality.json");
}
}  // namespace keyframe
