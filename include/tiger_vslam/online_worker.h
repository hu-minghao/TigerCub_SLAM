#ifndef TIGER_VSLAM_ONLINE_WORKER_H_
#define TIGER_VSLAM_ONLINE_WORKER_H_

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace keyframe {

// A single owner for a background estimator. Requests own their inputs,
// and each answer is a complete snapshot, never an incremental correction.
// A reset seals both the queue and any solve already running.
template <class Request, class Result>
class OnlineWorker {
 public:
  using Compute = std::function<std::optional<Result>(Request, uint64_t)>;
  OnlineWorker(size_t capacity, Compute compute)
      : capacity_(capacity), compute_(std::move(compute)) {
    if (!capacity || !compute_) throw std::invalid_argument("Invalid online worker");
    worker_ = std::thread(&OnlineWorker::Run, this);
  }
  ~OnlineWorker() { Shutdown(); }

  void Submit(Request job) {
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    if (stop_) throw std::logic_error("Submitting to stopped worker");
    if (queue_.size() == capacity_) {
      queue_.pop_front();
      ++dropped_;
    }
    queue_.push_back(std::move(job));
    ready_.notify_one();
  }
  std::optional<Result> Take() {
    std::lock_guard<std::mutex> lock(mutex_);
    Check();
    return std::exchange(answer_, std::nullopt);
  }
  void Invalidate() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++generation_;
    queue_.clear();
    answer_.reset();
  }
  size_t Dropped() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
  }
  void Stop() {
    Shutdown();
    Check();
  }
  // A terminal estimator may still need the final accepted requests.
  // The default Stop and destruction retain the fast cancellation path.
  void Finish() {
    Shutdown(true);
    Check();
  }

 private:
  void Check() const {
    if (error_) std::rethrow_exception(error_);
  }
  void Shutdown(bool drain = false) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      drain_ = drain;
      ready_.notify_one();
    }
    if (worker_.joinable()) worker_.join();
  }
  void Run() {
    try {
      for (;;) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this] { return stop_ || !queue_.empty(); });
        if (stop_ && (!drain_ || queue_.empty())) return;
        const auto generation = generation_;
        Request job = std::move(queue_.front());
        queue_.pop_front();
        lock.unlock();
        auto result = compute_(std::move(job), generation);
        lock.lock();
        if (generation == generation_ && result) answer_ = std::move(result);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = std::current_exception();
    }
  }

  const size_t capacity_;
  bool drain_ = false;
  const Compute compute_;
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Request> queue_;
  std::optional<Result> answer_;
  uint64_t generation_ = 0;
  size_t dropped_ = 0;
  bool stop_ = false;
  std::exception_ptr error_;
  std::thread worker_;
};
}  // namespace keyframe
#endif
