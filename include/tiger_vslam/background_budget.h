#ifndef TIGER_VSLAM_BACKGROUND_BUDGET_H_
#define TIGER_VSLAM_BACKGROUND_BUDGET_H_

#include <condition_variable>
#include <memory>
#include <mutex>

namespace keyframe {
// Per-session concurrency budget. The map owner may only try to reserve it.
// Unlike a locked mutex, a reservation can move from owner to BA worker.
class BackgroundBudget {
  struct State {
    std::mutex mutex;
    std::condition_variable available;
    bool busy = false;
    unsigned waiting = 0;
  };
 public:
  class Lease {
   public:
    Lease() = default;
    Lease(Lease&&) = default;
    Lease(const Lease&) = delete;
    ~Lease() {
      if (!state_) return;
      {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->busy = false;
      }
      state_->available.notify_one();
    }
    explicit operator bool() const { return bool(state_); }
   private:
    friend class BackgroundBudget;
    explicit Lease(std::shared_ptr<State> state) : state_(std::move(state)) {}
    std::shared_ptr<State> state_;
  };
  Lease TryReserve() {
    std::lock_guard<std::mutex> lock(state_->mutex);
    if (state_->busy || state_->waiting) return {};
    state_->busy = true;
    return Lease(state_);
  }
  // Only used by the loop worker around computation. Never hold during
  // image reads, publication, or a wait for the map owner's response.
  Lease ReserveLoop() {
    std::unique_lock<std::mutex> lock(state_->mutex);
    ++state_->waiting;
    state_->available.wait(lock, [&] { return !state_->busy; });
    --state_->waiting;
    state_->busy = true;
    return Lease(state_);
  }
 private:
  std::shared_ptr<State> state_ = std::make_shared<State>();
};
}  // namespace keyframe
#endif
