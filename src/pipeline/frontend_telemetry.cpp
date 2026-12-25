#include "tiger_vslam/frontend_telemetry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <locale>
#include <stdexcept>

#include "tiger_vslam/euroc.h"
#include "tiger_vslam/local_ba_neighborhood.h"

namespace keyframe {
namespace {
constexpr std::array<const char*, static_cast<size_t>(FrontendStage::kCount)>
    kStageNames = {"read",
                   "map_update",
                   "optical_flow",
                   "stereo",
                   "temporal_cycle",
                   "pose",
                   "relocalization",
                   "anchor",
                   "local_map",
                   "keyframe_mapping",
                   "patch_cache",
                   "triangulation",
                   "local_ba",
                   "alias_sync",
                   "relocalizer_index",
                   "enqueue",
                   "hooks_output",
                   "candidate_tracking",
                   "snapshot",
                   "unattributed"};
}  // namespace

FrontendTelemetry::FrontendTelemetry(const std::filesystem::path& output,
                                     bool enabled)
    : output_path_(output), enabled_(enabled) {
  if (!enabled_) return;
  std::filesystem::create_directories(output);
  output_.open(output / "frontend_stages.csv");
  if (!output_) throw std::runtime_error("Cannot write frontend stage log");
  output_ << "frame";
  for (const char* name : kStageNames) output_ << ',' << name << "_ms";
  output_ << ",local_ba_build_ms,local_ba_solve_ms,local_ba_postprocess_ms,"
             "frontend_total_ms\n"
          << std::setprecision(12);
}

void FrontendTelemetry::RecordBackendLoad(int frame, const char* sample,
                                          const LocalMapToken& token,
                                          const BackendResources& resources) {
  if (!enabled_) return;
  if (!resources.optimization)
    throw std::invalid_argument("Backend load log requires refreshed feedback");
  const auto& feedback = *resources.optimization;
  const char* mode = nullptr;
  switch (feedback.mode) {
    case BackendOptimizationMode::kDisabled:
      mode = "disabled";
      break;
    case BackendOptimizationMode::kBackground:
      mode = "background";
      break;
    case BackendOptimizationMode::kSynchronous:
      mode = "synchronous";
      break;
    default:
      throw std::invalid_argument("Invalid backend load log mode");
  }
  const auto source =
      feedback.worker ? feedback.worker->sampled_at : feedback.refreshed_at;
  const auto nanoseconds = [](auto time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               time.time_since_epoch())
        .count();
  };
  const auto validate_time = [](double value) {
    if (!std::isfinite(value) || value < 0)
      throw std::invalid_argument("Invalid backend load duration");
  };
  const double age = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - source)
                         .count();
  validate_time(age);
  if (feedback.worker) {
    const auto& worker = *feedback.worker;
    if (worker.oldest_job_age_ms) validate_time(*worker.oldest_job_age_ms);
    if (worker.last_completed) validate_time(worker.last_completed->solve_ms);
  }
  if (!backend_load_output_.is_open()) {
    backend_load_output_.open(output_path_ / "backend_load.csv");
    if (!backend_load_output_)
      throw std::runtime_error("Cannot write backend load log");
    backend_load_output_
        << "frame,sample,mode,map_revision,geometry_generation,source_sample_"
           "ns,"
           "refresh_ns,sample_age_ms,mapping_available,mapping_pending,"
           "optimization_busy,queued,running,result_ready,stopping,"
           "submission_available,oldest_job_age_ms,solve_ms,usable,active_"
           "frames,"
           "fixed_frames,ordinary_frames,points,observations,scanned_frames,"
           "scanned_observations,iteration_limit\n"
        << std::setprecision(12);
  }
  auto& out = backend_load_output_;
  out << frame << ',' << sample << ',' << mode << ',' << token.revision << ','
      << token.geometry_generation << ',' << nanoseconds(source) << ','
      << nanoseconds(feedback.refreshed_at) << ',' << age << ','
      << resources.mapping_available << ',' << resources.pending << ','
      << resources.optimization_busy;
  if (feedback.worker) {
    const auto& worker = *feedback.worker;
    out << ',' << worker.queued << ',' << worker.running << ','
        << worker.result_ready << ',' << worker.stopping << ','
        << worker.submission_available << ',';
    if (worker.oldest_job_age_ms) out << *worker.oldest_job_age_ms;
    if (worker.last_completed) {
      const auto& completed = *worker.last_completed;
      const auto& work = completed.selection;
      out << ',' << completed.solve_ms << ',' << completed.usable << ','
          << work.active_frames << ',' << work.fixed_frames << ','
          << work.ordinary_frames << ',' << work.points << ','
          << work.observations << ',' << work.scanned_frames << ','
          << work.scanned_observations << ',' << work.iterations;
    } else {
      for (int i = 0; i < 10; ++i) out << ',';
    }
  } else {
    for (int i = 0; i < 16; ++i) out << ',';
  }
  out << '\n';
  if (!out) throw std::runtime_error("Cannot write backend load row");
}

void FrontendTelemetry::RecordLocalBundle(int frame, const char* event,
                                          const BundleSubmitMetrics& m) {
  if (!m.submitted && !m.applied_previous && !m.busy && !m.stale_rejected &&
      !m.selection.skipped)
    return;
  RecordNeighborhood(frame, event, m);
  if (!local_ba_output_.is_open()) {
    std::filesystem::create_directories(output_path_);
    local_ba_output_.open(output_path_ / "local_ba_feedback.csv");
    if (!local_ba_output_)
      throw std::runtime_error("Cannot write local BA feedback log");
    local_ba_output_ << "frame,event,submitted,applied,geometry_changed,busy,"
                        "stale_rejected,skipped,active_frames,fixed_frames,"
                        "ordinary_frames,points,observations,scanned_frames,"
                        "scanned_observations,iterations,validated_frames,"
                        "validated_points,validated_observations,reason\n";
  }
  auto& total = local_ba_statistics_;
  const auto& s = m.selection;
  total.submitted += m.submitted;
  total.applied += m.applied_previous;
  total.busy += m.busy;
  total.stale_rejected += m.stale_rejected;
  total.skipped += s.skipped;
  auto& max = total.maximum;
  max.active_frames = std::max(max.active_frames, s.active_frames);
  max.fixed_frames = std::max(max.fixed_frames, s.fixed_frames);
  max.ordinary_frames = std::max(max.ordinary_frames, s.ordinary_frames);
  max.points = std::max(max.points, s.points);
  max.observations = std::max(max.observations, s.observations);
  max.scanned_frames = std::max(max.scanned_frames, s.scanned_frames);
  max.scanned_observations =
      std::max(max.scanned_observations, s.scanned_observations);
  max.iterations = std::max(max.iterations, s.iterations);
  local_ba_output_ << frame << ',' << event << ',' << m.submitted << ','
                   << m.applied_previous << ',' << m.geometry_changed << ','
                   << m.busy << ',' << m.stale_rejected << ',' << s.skipped
                   << ',' << s.active_frames << ',' << s.fixed_frames << ','
                   << s.ordinary_frames << ',' << s.points << ','
                   << s.observations << ',' << s.scanned_frames << ','
                   << s.scanned_observations << ',' << s.iterations << ','
                   << m.validated_frames << ',' << m.validated_points << ','
                   << m.validated_observations << ',' << m.rejection_reason
                   << '\n';
  local_ba_output_.flush();
  if (!local_ba_output_)
    throw std::runtime_error("Cannot write local BA feedback row");
}

void FrontendTelemetry::RecordNeighborhood(int frame, const char* event,
                                           const BundleSubmitMetrics& m) {
  const auto& s = m.selection;
  if ((!m.submitted && !s.skipped) ||
      s.neighborhood == LocalBaNeighborhood::kLegacy)
    return;
  const char* mode = LocalBaNeighborhoodName(s.neighborhood);
  if (!std::isfinite(s.selection_ms) || s.selection_ms < 0)
    throw std::invalid_argument("Invalid local BA neighborhood duration");
  auto& total = local_ba_statistics_;
  auto& max = total.maximum;
  max.candidate_frames = std::max(max.candidate_frames, s.candidate_frames);
  max.candidate_scans = std::max(max.candidate_scans, s.candidate_scans);
  max.active_scans = std::max(max.active_scans, s.active_scans);
  max.historical_scans = std::max(max.historical_scans, s.historical_scans);
  max.historical_observations =
      std::max(max.historical_observations, s.historical_observations);
  max.historical_shared_points =
      std::max(max.historical_shared_points, s.historical_shared_points);
  max.selection_ms = std::max(max.selection_ms, s.selection_ms);
  total.maximum_historical_frames =
      std::max(total.maximum_historical_frames, s.fixed_frames);
  if (m.submitted) {
    total.submitted_historical_observations += s.historical_observations;
    total.submitted_historical_shared_points += s.historical_shared_points;
    total.submitted_no_historical_constraint += s.no_historical_constraint;
    total.submitted_candidate_scan_truncated += s.candidate_scan_truncated;
  }
  if (!enabled_) return;
  if (!neighborhood_output_.is_open()) {
    std::filesystem::create_directories(output_path_);
    neighborhood_output_.open(output_path_ / "local_ba_neighborhood.csv");
    if (!neighborhood_output_)
      throw std::runtime_error("Cannot write local BA neighborhood log");
    neighborhood_output_.imbue(std::locale::classic());
    neighborhood_output_
        << "frame,event,mode,candidate_frames,candidate_scans,active_scans,"
           "historical_scans,historical_frames,historical_observations,"
           "historical_shared_points,candidate_scan_truncated,"
           "no_historical_constraint,selection_ms\n"
        << std::setprecision(12);
  }
  neighborhood_output_ << frame << ',' << event << ',' << mode << ','
                       << s.candidate_frames << ',' << s.candidate_scans << ','
                       << s.active_scans << ',' << s.historical_scans << ','
                       << s.fixed_frames << ',' << s.historical_observations
                       << ',' << s.historical_shared_points << ','
                       << s.candidate_scan_truncated << ','
                       << s.no_historical_constraint << ',' << s.selection_ms
                       << '\n';
  // Finish may submit after the final frontend frame, so check this flush now.
  neighborhood_output_.flush();
  if (!neighborhood_output_)
    throw std::runtime_error("Cannot write local BA neighborhood row");
}

double FrontendTelemetry::Elapsed(
    std::chrono::steady_clock::time_point started) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - started)
      .count();
}

void FrontendTelemetry::Add(FrontendStage stage, double milliseconds) {
  if (!enabled_) return;
  times_.at(static_cast<size_t>(stage)) += milliseconds;
}

void FrontendTelemetry::AddBundle(const BundleTiming& timing) {
  if (!enabled_) return;
  bundle_.build_ms += timing.build_ms;
  bundle_.solve_ms += timing.solve_ms;
  bundle_.postprocess_ms += timing.postprocess_ms;
}

void FrontendTelemetry::FlushBackendLoad() {
  if (backend_load_output_.is_open()) {
    backend_load_output_.flush();
    if (!backend_load_output_)
      throw std::runtime_error("Cannot finish backend load rows");
  }
}

void FrontendTelemetry::WriteFrame(int frame_id, double total_ms) {
  if (!enabled_) return;
  output_ << frame_id;
  double accounted = 0;
  for (size_t i = 0; i < times_.size(); ++i) {
    if (i + 1 == times_.size())
      times_[i] += std::max(0.0, total_ms - accounted - times_[i]);
    const double milliseconds = times_[i];
    output_ << ',' << milliseconds;
    accounted += milliseconds;
  }
  output_ << ',' << bundle_.build_ms << ',' << bundle_.solve_ms << ','
          << bundle_.postprocess_ms << ',' << total_ms << '\n';
  output_.flush();
  if (!output_) throw std::runtime_error("Cannot finish frontend stage row");
  times_.fill(0);
  bundle_ = {};
}
}  // namespace keyframe
