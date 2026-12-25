#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>

#include "tiger_vslam/online_worker.h"

namespace {
void Check(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}

void TestNeverWaitOrApplyStaleResult() {
  using namespace std::chrono_literals;
  using Worker = keyframe::OnlineWorker<int, int>;
  std::promise<void> started, release, next;
  auto resume = release.get_future().share();
  Worker worker(2, [&](int job, uint64_t generation) -> std::optional<int> {
    if (job == 1) {
      started.set_value();
      resume.wait();
    }
    if (job == 5) {
      Check(generation == 1, "reset generation missing");
      next.set_value();
    }
    return job;
  });
  worker.Submit(1);
  started.get_future().wait();
  worker.Submit(2);
  worker.Invalidate();
  worker.Submit(3);
  worker.Submit(4);
  worker.Submit(5);
  Check(!worker.Take(), "in-flight work cannot be published");
  Check(worker.Dropped() == 1, "stalled worker must have bounded backlog");
  release.set_value();
  Check(next.get_future().wait_for(2s) == std::future_status::ready, "stuck worker");
  worker.Stop();
  Check(worker.Take() == 5, "publish the freshest result only");
  Check(!worker.Take(), "a correction must be applied only once");
}

void TestResetWhileComputing() {
  using Worker = keyframe::OnlineWorker<int, int>;
  std::promise<void> started, release, consumed;
  auto resume = release.get_future().share();
  Worker worker(1, [&](int job, uint64_t) -> std::optional<int> {
    if (job == 2) {
      consumed.set_value();
      return {};
    }
    started.set_value();
    resume.wait();
    return job;
  });
  worker.Submit(1);
  started.get_future().wait();
  worker.Invalidate();
  worker.Submit(2);
  release.set_value();
  consumed.get_future().wait();
  worker.Stop();
  Check(!worker.Take(), "old segment leaked across reset");
}

void TestWorkerExceptionsAreReported() {
  std::promise<void> started;
  keyframe::OnlineWorker<int, int> worker(1, [&](int, uint64_t) -> std::optional<int> {
    started.set_value();
    throw std::logic_error("test worker error");
  });
  worker.Submit(1);
  started.get_future().wait();
  try { worker.Stop(); } catch (const std::logic_error&) { return; }
  throw std::runtime_error("background exception lost");
}
}  // namespace

int main() {
  try {
    TestNeverWaitOrApplyStaleResult();
    TestResetWhileComputing();
    TestWorkerExceptionsAreReported();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
