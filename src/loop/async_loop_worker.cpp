#include "tiger_vslam/async_loop_worker.h"

#include <stdexcept>
#include <type_traits>
#include <utility>

namespace keyframe {
static_assert(std::is_nothrow_move_constructible<AsyncLoopAck>::value,
              "AsyncLoopAck must move into the worker slot without throwing");

AsyncLoopWorker::AsyncLoopWorker(Processor processor,
                                 size_t queued_image_cache_limit)
    : processor_(std::move(processor)),
      image_cache_limit_(queued_image_cache_limit) {
  if (!processor_) throw std::invalid_argument("Async loop processor is empty");
  thread_ = std::thread(&AsyncLoopWorker::Run, this);
}

AsyncLoopWorker::~AsyncLoopWorker() noexcept {
  Cancel();
  try {
    Join();
  } catch (...) {
  }
}

void AsyncLoopWorker::Enqueue(const AsyncLoopTask& task) {
  QueuedTask queued;
  queued.task.frame = task.frame;
  queued.task.previous_from_current = task.previous_from_current;
  queued.task.has_previous = task.has_previous;
  queued.task.source_epoch = task.source_epoch;
  queued.task.source = task.source;
  bool clone_images = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failure_) std::rethrow_exception(failure_);
    if (input_closed_ || cancel_requested_ || finished_)
      throw std::logic_error("Cannot enqueue into a closed async loop worker");
    clone_images =
        task.images && statistics_.cached_images < image_cache_limit_;
  }
  std::optional<StereoImages> cloned_images;
  if (clone_images)
    cloned_images =
        StereoImages{task.images->left.clone(), task.images->right.clone()};
  queued.enqueued_at = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failure_) std::rethrow_exception(failure_);
    if (input_closed_ || cancel_requested_ || finished_)
      throw std::logic_error("Cannot enqueue into a closed async loop worker");
    if (cloned_images && statistics_.cached_images < image_cache_limit_) {
      queued.task.images = std::move(cloned_images);
      queued.cached_images = true;
    }
    queue_.push_back(std::move(queued));
    if (queue_.back().cached_images) {
      ++statistics_.cached_images;
      if (statistics_.cached_images > statistics_.peak_cached_images)
        statistics_.peak_cached_images = statistics_.cached_images;
    }
    ++statistics_.enqueued;
    statistics_.queue_size = queue_.size();
    if (statistics_.queue_size > statistics_.peak_queue_size)
      statistics_.peak_queue_size = statistics_.queue_size;
    ++activity_generation_;
  }
  activity_.notify_all();
}

std::optional<AsyncLoopProposal> AsyncLoopWorker::TryTakeProposal() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!proposal_) return std::nullopt;
  std::optional<AsyncLoopProposal> result(std::move(proposal_));
  proposal_.reset();
  return result;
}

void AsyncLoopWorker::Acknowledge(AsyncLoopAck ack) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pending_acknowledgement_ || acknowledgement_)
      throw std::logic_error(
          "No async loop proposal is awaiting acknowledgement");
    if (ack.sequence != pending_sequence_ ||
        ack.base_epoch != pending_base_epoch_)
      throw std::invalid_argument(
          "Async loop acknowledgement does not match proposal");
    acknowledgement_.emplace(std::move(ack));
    ++activity_generation_;
  }
  acknowledgement_ready_.notify_one();
  activity_.notify_all();
}

std::vector<LoopEvent> AsyncLoopWorker::TakeEvents() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<LoopEvent> result;
  result.swap(events_);
  return result;
}

void AsyncLoopWorker::RecordEvent(const LoopEvent& event) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.push_back(event);
    ++activity_generation_;
  }
  activity_.notify_all();
}

void AsyncLoopWorker::CloseInput() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cancel_requested_) return;
    input_closed_ = true;
    ++activity_generation_;
  }
  activity_.notify_all();
}

bool AsyncLoopWorker::IsFinished() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return finished_ && queue_.empty() && !statistics_.processor_active &&
         !pending_acknowledgement_;
}

bool AsyncLoopWorker::WaitForActivity(std::chrono::milliseconds timeout) {
  std::unique_lock<std::mutex> lock(mutex_);
  const uint64_t generation = activity_generation_;
  return activity_.wait_for(lock, timeout, [this, generation] {
    return activity_generation_ != generation || proposal_.has_value() ||
           !events_.empty() || finished_ || failure_ || cancel_requested_;
  });
}

void AsyncLoopWorker::Cancel() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (finished_) return;
    cancel_requested_ = true;
    statistics_.cancelled += queue_.size();
    queue_.clear();
    statistics_.queue_size = 0;
    statistics_.cached_images = 0;
    ++activity_generation_;
  }
  activity_.notify_all();
  acknowledgement_ready_.notify_all();
}

void AsyncLoopWorker::Join() {
  if (thread_.joinable()) thread_.join();
}

void AsyncLoopWorker::ThrowIfFailed() const {
  std::exception_ptr failure;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    failure = failure_;
  }
  if (failure) std::rethrow_exception(failure);
}

AsyncLoopStatistics AsyncLoopWorker::Statistics() const {
  std::lock_guard<std::mutex> lock(mutex_);
  AsyncLoopStatistics result = statistics_;
  result.queue_size = queue_.size();
  result.proposal_pending = pending_acknowledgement_;
  return result;
}

void AsyncLoopWorker::Run() noexcept {
  try {
    while (true) {
      QueuedTask queued;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        activity_.wait(lock, [this] {
          return cancel_requested_ || !queue_.empty() || input_closed_;
        });
        if (cancel_requested_) break;
        if (queue_.empty() && input_closed_) break;
        queued = std::move(queue_.front());
        queue_.pop_front();
        statistics_.queue_size = queue_.size();
        if (queued.cached_images) --statistics_.cached_images;
        statistics_.processor_active = true;
        queued.task.queue_wait_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - queued.enqueued_at)
                .count();
        queued.task.remaining_tasks = queue_.size();
        ++activity_generation_;
      }
      activity_.notify_all();
      const PublishProposal publish =
          [this, enqueued_at = queued.enqueued_at](AsyncLoopProposal proposal) {
            proposal.enqueued_at = enqueued_at;
            return Publish(std::move(proposal));
          };
      const Checkpoint checkpoint = [this] { CheckCancelled(); };
      processor_(queued.task, publish, checkpoint);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++statistics_.processed;
        statistics_.processor_active = false;
        ++activity_generation_;
      }
      activity_.notify_all();
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (statistics_.processor_active) {
      if (cancel_requested_)
        ++statistics_.cancelled;
      else
        ++statistics_.failed_tasks;
    }
    if (!cancel_requested_) failure_ = std::current_exception();
    statistics_.processor_active = false;
    statistics_.cancelled += queue_.size();
    queue_.clear();
    statistics_.queue_size = 0;
    statistics_.cached_images = 0;
    ++activity_generation_;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    finished_ = true;
    ++activity_generation_;
  }
  activity_.notify_all();
  acknowledgement_ready_.notify_all();
}

AsyncLoopAck AsyncLoopWorker::Publish(AsyncLoopProposal proposal) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (cancel_requested_)
    throw std::runtime_error("Async loop worker cancelled");
  if (pending_acknowledgement_ || proposal_) {
    throw std::logic_error("Only one async loop proposal may be pending");
  }
  proposal.sequence = next_sequence_++;
  proposal.proposed_at = std::chrono::steady_clock::now();
  pending_sequence_ = proposal.sequence;
  pending_base_epoch_ = proposal.base_epoch;
  pending_acknowledgement_ = true;
  proposal_ = std::move(proposal);
  statistics_.proposal_pending = true;
  ++activity_generation_;
  lock.unlock();
  activity_.notify_all();
  lock.lock();
  acknowledgement_ready_.wait(lock, [this] {
    return acknowledgement_.has_value() || cancel_requested_ || failure_;
  });
  if (cancel_requested_) {
    pending_acknowledgement_ = false;
    statistics_.proposal_pending = false;
    proposal_.reset();
    acknowledgement_.reset();
    throw std::runtime_error("Async loop worker cancelled");
  }
  if (failure_) std::rethrow_exception(failure_);
  AsyncLoopAck ack = std::move(*acknowledgement_);
  acknowledgement_.reset();
  pending_acknowledgement_ = false;
  statistics_.proposal_pending = false;
  if (ack.accepted) ++statistics_.accepted_proposals;
  ack.event.accepted = ack.accepted;
  ++activity_generation_;
  lock.unlock();
  activity_.notify_all();
  return ack;
}

void AsyncLoopWorker::CheckCancelled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (cancel_requested_)
    throw std::runtime_error("Async loop worker cancelled");
  if (failure_) std::rethrow_exception(failure_);
}

}  // namespace keyframe
