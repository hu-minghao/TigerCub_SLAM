#include "tiger_vslam/bundle_worker.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "tiger_vslam/historical_bundle.h"
#include "tiger_vslam/stereo_factor_factory.h"
namespace keyframe {
namespace {
BundleSubmitMetrics Sum(BundleSubmitMetrics total,
                        const BundleSubmitMetrics& added) {
  const auto unite = [](std::vector<int>& ids, const std::vector<int>& added) {
    ids.insert(ids.end(), added.begin(), added.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  };
  unite(total.merged_frame_ids, added.merged_frame_ids);
  unite(total.merged_point_ids, added.merged_point_ids);
  total.timing.build_ms += added.timing.build_ms;
  total.timing.solve_ms += added.timing.solve_ms;
  total.timing.postprocess_ms += added.timing.postprocess_ms;
  total.applied_previous |= added.applied_previous;
  total.submitted |= added.submitted;
  total.geometry_changed |= added.geometry_changed;
  total.stale_rejected += added.stale_rejected;
  if (!added.rejection_reason.empty())
    total.rejection_reason = added.rejection_reason;
  total.busy |= added.busy;
  if (added.selection.scanned_frames) total.selection = added.selection;
  return total;
}
}  // namespace
std::unique_ptr<BundleWorker::Job> BundleWorker::MakeJob(
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const std::vector<int>& keys) {
  auto job = std::make_unique<Job>();
  job->selection = SelectLocalBundle(frames, points, keys, window_, budget_);
  job->selection.statistics.iterations = iterations_;
  return job;
}
BundleSubmitMetrics BundleWorker::ApplyResult(Job& job,
                                              std::vector<StereoFrame>& frames,
                                              std::vector<Landmark>& points) {
  BundleSubmitMetrics m;
  m.timing = job.result.timing;
  m.selection = job.selection.statistics;
  if (job.historical) {
    MergeHistoricalBundle(job.selection, job.result, job.tag->reference_frame,
                          frames, points, m);
    return m;
  }
  m.applied_previous = true;
  m.geometry_changed =
      MergeLocalBundle(job.selection, job.result, frames, points);
  m.merged_frame_ids.assign(
      job.selection.frame_ids.begin() + job.selection.active_begin,
      job.selection.frame_ids.end());
  m.merged_point_ids = job.selection.point_ids;
  return m;
}
BundleSubmitMetrics BundleWorker::Drain(std::vector<StereoFrame>& frames,
                                        std::vector<Landmark>& points,
                                        const FeedbackValidator* validator) {
  std::vector<std::unique_ptr<Job>> finished;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // Legacy entry points cannot consume a tagged job without validation.
    while (!solved_.empty()) {
      if (!validator && solved_.front()->tag) break;
      finished.push_back(std::move(solved_.front()));
      solved_.pop();
    }
  }
  BundleSubmitMetrics total;
  for (auto& job : finished) {
    if (validator) {
      std::string reason;
      if (!job->tag || !(*validator) || !(*validator)(*job->tag, &reason)) {
        ++total.stale_rejected;
        total.rejection_reason =
            job->tag ? (reason.empty() ? "feedback validator rejected" : reason)
                     : "unversioned feedback";
        total.selection = job->selection.statistics;
        continue;
      }
    }
    total = Sum(total, ApplyResult(*job, frames, points));
  }
  return total;
}
BundleSubmitMetrics BundleWorker::Apply(std::vector<StereoFrame>& frames,
                                        std::vector<Landmark>& points) {
  return Drain(frames, points, nullptr);
}
BundleSubmitMetrics BundleWorker::ApplyTagged(
    std::vector<StereoFrame>& frames, std::vector<Landmark>& points,
    const FeedbackValidator& validator) {
  return Drain(frames, points, &validator);
}
BundleSubmitMetrics BundleWorker::SubmitHistorical(
    LocalBundleSelection selection, const MapFeedbackTag& tag,
    BackgroundBudget::Lease lease) {
  BundleSubmitMetrics m;
  selection.statistics.iterations = iterations_;
  m.selection = selection.statistics;
  if (!selection.usable || iterations_ <= 0 || selection.active_begin != 1 ||
      selection.data.fixed_count != 1 ||
      selection.point_ids.size() != selection.data.fixed_points.size()) {
    m.selection.skipped = true;
    m.rejection_reason = "insufficient historical BA support";
    return m;
  }
  auto job = std::make_unique<Job>();
  job->selection = std::move(selection);
  job->historical = true;
  job->lease.emplace(std::move(lease));
  job->tag = tag;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || solving_ || !pending_.empty() || !solved_.empty()) {
      m.busy = true;
      return m;
    }
    job->enqueued_at = std::chrono::steady_clock::now();
    pending_.push(std::move(job));
    solving_ = true;
    m.submitted = true;
    m.load_at_submit = LoadLocked();
  }
  ready_.notify_one();
  return m;
}
BundleSubmitMetrics BundleWorker::SubmitTagged(
    const std::vector<StereoFrame>& frames, const std::vector<Landmark>& points,
    const std::vector<int>& keys, const MapFeedbackTag& tag) {
  BundleSubmitMetrics m;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || solving_ || !pending_.empty() || !solved_.empty()) {
      m.busy = true;
      return m;
    }
    auto job = MakeJob(frames, points, keys);
    m.selection = job->selection.statistics;
    if (!job->selection.usable) {
      m.rejection_reason = "unusable optional local BA window";
      return m;
    }
    job->tag = tag;
    job->enqueued_at = std::chrono::steady_clock::now();
    pending_.push(std::move(job));
    solving_ = true;
    m.submitted = true;
    m.load_at_submit = LoadLocked();
  }
  ready_.notify_one();
  return m;
}
BundleSubmitMetrics BundleWorker::Submit(std::vector<StereoFrame>& frames,
                                         std::vector<Landmark>& points,
                                         const std::vector<int>& keys) {
  auto m = Apply(frames, points);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || solving_ || !solved_.empty()) {
      m.busy = true;
      return m;
    }
    auto job = MakeJob(frames, points, keys);
    m.selection = job->selection.statistics;
    if (!job->selection.usable) {
      m.rejection_reason = "unusable optional local BA window";
      return m;
    }
    job->enqueued_at = std::chrono::steady_clock::now();
    pending_.push(std::move(job));
    solving_ = true;
    m.submitted = true;
    m.load_at_submit = LoadLocked();
  }
  ready_.notify_one();
  return m;
}
BundleLoadSnapshot BundleWorker::Load() {
  std::lock_guard<std::mutex> lock(mutex_);
  return LoadLocked();
}
BundleLoadSnapshot BundleWorker::LoadLocked() {
  BundleLoadSnapshot load;
  load.sampled_at = std::chrono::steady_clock::now();
  load.queued = pending_.size();
  load.running = running_enqueued_at_ ? 1 : 0;
  load.result_ready = solved_.size();
  load.stopping = stopping_;
  load.submission_available =
      !stopping_ && !solving_ && pending_.empty() && solved_.empty();
  load.last_completed = last_completed_;
  std::optional<std::chrono::steady_clock::time_point> oldest;
  const auto include = [&](std::chrono::steady_clock::time_point enqueued) {
    if (!oldest || enqueued < *oldest) oldest = enqueued;
  };
  if (!pending_.empty()) include(pending_.front()->enqueued_at);
  if (running_enqueued_at_) include(*running_enqueued_at_);
  if (!solved_.empty()) include(solved_.front()->enqueued_at);
  if (oldest)
    load.oldest_job_age_ms =
        std::chrono::duration<double, std::milli>(load.sampled_at - *oldest)
            .count();
  return load;
}
void BundleWorker::WaitUntilIdle() {
  std::unique_lock<std::mutex> lock(mutex_);
  ready_.wait(lock, [&] { return !solving_ && pending_.empty(); });
}
void BundleWorker::Stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  ready_.notify_all();
  if (thread_.joinable()) thread_.join();
}
BundleSubmitMetrics BundleWorker::Finish(std::vector<StereoFrame>& f,
                                         std::vector<Landmark>& p) {
  Stop();
  return Apply(f, p);
}
BundleSubmitMetrics BundleWorker::FinishTagged(std::vector<StereoFrame>& f,
                                               std::vector<Landmark>& p,
                                               const FeedbackValidator& v) {
  Stop();
  return ApplyTagged(f, p, v);
}
BundleWorker::BundleWorker(const Camera& camera, int window, int iterations,
                           std::shared_ptr<const StereoFactorFactory> factory,
                           LocalBaBudget budget)
    : budget_(budget),
      camera_(camera),
      factory_(factory ? std::move(factory)
                       : std::make_shared<StereoFactorFactory>(camera)),
      window_(window),
      iterations_(iterations) {
  if (window < 2 || iterations < 0 || budget.fixed_frames < 0 ||
      budget.max_points < 30 || budget.max_observations < 60)
    throw std::invalid_argument("Invalid local BA worker budget");
  thread_ = std::thread([this] { Loop(); });
}
BundleWorker::~BundleWorker() { Stop(); }
void BundleWorker::Loop() {
  for (;;) {
    std::unique_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ready_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
      if (stopping_ && pending_.empty()) return;
      job = std::move(pending_.front());
      pending_.pop();
      running_enqueued_at_ = job->enqueued_at;
      job->started_at = std::chrono::steady_clock::now();
    }
    try {
      job->result = SolveWindowBundle(*factory_, job->selection.data,
                                      iterations_, nullptr);
    } catch (const std::exception& e) {
      job->result.usable = false;
      job->result.error = e.what();
    }
    job->lease.reset();  // Never wait for feedback with the budget held.
    const double solve_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - job->started_at)
            .count();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      last_completed_ = BundleLoadCompletion{
          solve_ms, job->selection.statistics, job->result.usable};
      running_enqueued_at_.reset();
      solved_.push(std::move(job));
      solving_ = false;
    }
    ready_.notify_all();
  }
}
}  // namespace keyframe
