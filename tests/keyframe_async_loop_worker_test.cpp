#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tiger_vslam/async_loop_worker.h"

namespace {
using namespace std::chrono_literals;
using keyframe::AsyncLoopAck;
using keyframe::AsyncLoopProposal;
using keyframe::AsyncLoopTask;
using keyframe::AsyncLoopWorker;

void Check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void CheckTaskAccounting(const AsyncLoopWorker& worker) {
  const auto stats = worker.Statistics();
  Check(
      stats.enqueued == stats.processed + stats.cancelled + stats.failed_tasks,
      "Every enqueued task must be processed, cancelled, or failed");
}

AsyncLoopTask Task(int id, int pixel = -1) {
  AsyncLoopTask task;
  task.frame.id = id;
  if (pixel >= 0) {
    const cv::Mat left(2, 2, CV_8U, cv::Scalar(pixel));
    const cv::Mat right(2, 2, CV_8U, cv::Scalar(pixel + 1));
    task.images = keyframe::StereoImages{left, right};
  }
  return task;
}

AsyncLoopProposal Proposal(int epoch = 0) {
  AsyncLoopProposal proposal;
  proposal.base_epoch = epoch;
  proposal.geometry.accepted = true;
  proposal.solve.usable = true;
  return proposal;
}

AsyncLoopAck Accept(const AsyncLoopProposal& proposal) {
  AsyncLoopAck ack;
  ack.sequence = proposal.sequence;
  ack.base_epoch = proposal.base_epoch;
  ack.accepted = true;
  ack.event.stage = "async-test";
  return ack;
}

void WaitFinished(AsyncLoopWorker& worker) {
  while (!worker.IsFinished()) worker.WaitForActivity(100ms);
  worker.Join();
}

void TestEnqueueDoesNotWaitForProcessorAndPreservesFifo() {
  std::promise<void> started;
  std::promise<void> release;
  const auto gate = release.get_future().share();
  std::mutex mutex;
  std::vector<int> processed;
  auto first = Task(0);
  first.source.session = 42;
  first.source.revision = 19;
  first.source.geometry_generation = 7;
  first.source.calibration_version = "test-calibration";
  keyframe::LocalMapToken received;
  AsyncLoopWorker worker(
      [&](const AsyncLoopTask& task, const auto&, const auto&) {
        if (task.frame.id == 0) {
          received = task.source;
          started.set_value();
          gate.wait();
        }
        std::lock_guard<std::mutex> lock(mutex);
        processed.push_back(task.frame.id);
      });
  worker.Enqueue(first);
  started.get_future().wait();
  std::promise<void> enqueued;
  std::thread enqueue_thread([&] {
    worker.Enqueue(Task(1));
    worker.Enqueue(Task(2));
    enqueued.set_value();
  });
  const bool enqueue_completed =
      enqueued.get_future().wait_for(2s) == std::future_status::ready;
  if (!enqueue_completed) release.set_value();
  enqueue_thread.join();
  Check(enqueue_completed, "Enqueue waited for the slow worker");
  release.set_value();
  worker.CloseInput();
  WaitFinished(worker);
  Check(received.session == 42 && received.revision == 19 &&
            received.geometry_generation == 7 &&
            received.calibration_version == "test-calibration",
        "Queue must preserve the complete map source token");
  Check(processed == std::vector<int>({0, 1, 2}),
        "Worker must process every task in FIFO order");
  Check(worker.Statistics().processed == 3,
        "Worker must report all processed tasks");
  CheckTaskAccounting(worker);
}

void TestDetectionBudgetPreservesTheTail() {
  auto task = Task(4);
  task.queue_wait_ms = 100;
  task.remaining_tasks = 3;
  Check(task.DetectionIsOverBudget(50, 3),
        "An overdue task with a newer detection opportunity may skip");
  Check(!task.DetectionIsOverBudget(0, 3),
        "Zero queue budget must retain detection");
  Check(!task.DetectionIsOverBudget(100, 3),
        "An on-time task must retain detection");
  task.remaining_tasks = 2;
  Check(!task.DetectionIsOverBudget(50, 3),
        "The last detection opportunity must be retained");
}

void TestImageClonesAreIndependentAndQueueCacheIsBounded() {
  std::promise<void> started;
  std::promise<void> release;
  const auto gate = release.get_future().share();
  std::mutex mutex;
  std::vector<int> image_values;
  AsyncLoopWorker worker(
      [&](const AsyncLoopTask& task, const auto&, const auto&) {
        if (task.frame.id == 0) {
          started.set_value();
          gate.wait();
        }
        if (task.images) {
          std::lock_guard<std::mutex> lock(mutex);
          image_values.push_back(task.images->left.at<unsigned char>(0, 0));
        }
      },
      8);
  worker.Enqueue(Task(0));
  started.get_future().wait();
  std::vector<cv::Mat> originals;
  for (int i = 1; i <= 10; ++i) {
    originals.emplace_back(2, 2, CV_8U, cv::Scalar(i));
    AsyncLoopTask task;
    task.frame.id = i;
    task.images = keyframe::StereoImages{originals.back(), originals.back()};
    worker.Enqueue(task);
  }
  const auto queued_stats = worker.Statistics();
  Check(queued_stats.cached_images == 8 && queued_stats.peak_cached_images == 8,
        "Queued image cache must be capped at eight tasks");
  for (auto& image : originals) image.setTo(cv::Scalar(99));
  release.set_value();
  worker.CloseInput();
  WaitFinished(worker);
  Check(
      image_values == std::vector<int>({1, 2, 3, 4, 5, 6, 7, 8}),
      "Cached images must be independent clones; overflow tasks keep metadata");
}

void TestEnqueueWhileWaitingForAcknowledgement() {
  std::promise<void> second_processed;
  AsyncLoopWorker worker([&](const AsyncLoopTask& task,
                             const AsyncLoopWorker::PublishProposal& publish,
                             const auto&) {
    if (task.frame.id == 0) {
      AsyncLoopProposal proposal = Proposal(7);
      const AsyncLoopAck ack = publish(std::move(proposal));
      Check(ack.accepted, "Proposal acknowledgement was not returned");
    } else {
      second_processed.set_value();
    }
  });
  worker.Enqueue(Task(0));
  AsyncLoopProposal proposal;
  bool found = false;
  while (!found) {
    worker.WaitForActivity(100ms);
    auto next = worker.TryTakeProposal();
    if (next) {
      proposal = std::move(*next);
      found = true;
    }
  }
  worker.Enqueue(Task(1));
  worker.Acknowledge(Accept(proposal));
  second_processed.get_future().wait();
  worker.CloseInput();
  WaitFinished(worker);
  Check(worker.Statistics().accepted_proposals == 1,
        "Accepted proposal count must advance after ACK");
  CheckTaskAccounting(worker);
}

void TestRejectsMismatchedAndDuplicateAcknowledgements() {
  std::promise<void> acknowledged;
  AsyncLoopWorker worker([&](const AsyncLoopTask&,
                             const AsyncLoopWorker::PublishProposal& publish,
                             const auto&) {
    publish(Proposal(11));
    acknowledged.set_value();
  });
  worker.Enqueue(Task(1));
  AsyncLoopProposal proposal;
  while (true) {
    worker.WaitForActivity(100ms);
    auto next = worker.TryTakeProposal();
    if (next) {
      proposal = std::move(*next);
      break;
    }
  }
  AsyncLoopAck wrong = Accept(proposal);
  ++wrong.sequence;
  bool mismatch_rejected = false;
  try {
    worker.Acknowledge(wrong);
  } catch (const std::invalid_argument&) {
    mismatch_rejected = true;
  }
  Check(mismatch_rejected, "Mismatched ACK must be rejected");
  AsyncLoopAck rejection = Accept(proposal);
  rejection.accepted = false;
  rejection.event.accepted = false;
  worker.Acknowledge(rejection);
  acknowledged.get_future().wait();
  bool duplicate_rejected = false;
  try {
    worker.Acknowledge(Accept(proposal));
  } catch (const std::logic_error&) {
    duplicate_rejected = true;
  }
  Check(duplicate_rejected, "Duplicate ACK must be rejected");
  worker.CloseInput();
  WaitFinished(worker);
  Check(worker.Statistics().accepted_proposals == 0 &&
            worker.TakeEvents().empty(),
        "Rejected proposal must not be counted or emitted as accepted");
  keyframe::LoopEvent backend_event;
  backend_event.stage = "backend-rejected";
  worker.RecordEvent(backend_event);
  const auto events = worker.TakeEvents();
  Check(events.size() == 1 && events.front().stage == "backend-rejected" &&
            !events.front().accepted,
        "Backend events must be recorded explicitly after its transaction");
}

void TestWorkerExceptionIsPropagated() {
  AsyncLoopWorker worker([](const AsyncLoopTask&, const auto&, const auto&) {
    throw std::runtime_error("processor failure sentinel");
  });
  worker.Enqueue(Task(1));
  WaitFinished(worker);
  bool propagated = false;
  try {
    worker.ThrowIfFailed();
  } catch (const std::runtime_error& error) {
    propagated = std::string(error.what()) == "processor failure sentinel";
  }
  Check(propagated, "Worker exception must reach the frontend thread");
  propagated = false;
  try {
    worker.Enqueue(Task(2));
  } catch (const std::runtime_error& error) {
    propagated = std::string(error.what()) == "processor failure sentinel";
  }
  Check(propagated, "Enqueue must preserve the original processor failure");
  const auto stats = worker.Statistics();
  Check(stats.enqueued == 1 && stats.processed == 0 && stats.cancelled == 0 &&
            stats.failed_tasks == 1,
        "A failed active task must have a distinct failure count");
  CheckTaskAccounting(worker);
}

void TestCloseInputDrainsWhileFrontendAcknowledges() {
  std::mutex mutex;
  std::vector<int> processed;
  AsyncLoopWorker worker([&](const AsyncLoopTask& task,
                             const AsyncLoopWorker::PublishProposal& publish,
                             const auto&) {
    AsyncLoopProposal proposal = Proposal(task.frame.id);
    publish(std::move(proposal));
    std::lock_guard<std::mutex> lock(mutex);
    processed.push_back(task.frame.id);
  });
  for (int id = 0; id < 5; ++id) worker.Enqueue(Task(id));
  worker.CloseInput();
  while (!worker.IsFinished()) {
    worker.WaitForActivity(100ms);
    auto proposal = worker.TryTakeProposal();
    if (proposal) worker.Acknowledge(Accept(*proposal));
    worker.ThrowIfFailed();
  }
  worker.Join();
  Check(processed == std::vector<int>({0, 1, 2, 3, 4}),
        "CloseInput must drain all FIFO tasks");
  Check(worker.Statistics().processed == 5,
        "Drain must account for every processed task");
  CheckTaskAccounting(worker);
}

void TestCancelAndDestructorWakePendingAcknowledgement() {
  std::promise<void> proposal_ready;
  auto worker = std::make_unique<AsyncLoopWorker>(
      [&](const AsyncLoopTask&, const AsyncLoopWorker::PublishProposal& publish,
          const auto&) {
        proposal_ready.set_value();
        publish(Proposal());
      });
  worker->Enqueue(Task(0));
  proposal_ready.get_future().wait();
  while (!worker->TryTakeProposal()) worker->WaitForActivity(100ms);
  worker->Cancel();
  worker->Join();
  Check(worker->IsFinished(), "Cancel must wake and finish pending proposal");
  Check(worker->Statistics().cancelled == 1,
        "Cancelling an active pending-ACK task must count as cancelled");
  CheckTaskAccounting(*worker);

  std::promise<void> second_proposal_ready;
  auto pending = std::make_unique<AsyncLoopWorker>(
      [&](const AsyncLoopTask&, const AsyncLoopWorker::PublishProposal& publish,
          const auto&) {
        second_proposal_ready.set_value();
        publish(Proposal());
      });
  pending->Enqueue(Task(0));
  second_proposal_ready.get_future().wait();
  while (!pending->TryTakeProposal()) pending->WaitForActivity(100ms);
  pending.reset();
}

void TestCheckpointCancellationAccountsForActiveTask() {
  std::promise<void> entered;
  std::promise<void> release;
  const auto gate = release.get_future().share();
  AsyncLoopWorker worker([&](const AsyncLoopTask&, const auto&,
                             const AsyncLoopWorker::Checkpoint& checkpoint) {
    entered.set_value();
    gate.wait();
    checkpoint();
  });
  worker.Enqueue(Task(0));
  entered.get_future().wait();
  worker.Cancel();
  release.set_value();
  worker.Join();
  const auto stats = worker.Statistics();
  Check(stats.cancelled == 1 && stats.failed_tasks == 0,
        "Checkpoint cancellation must account for its active task");
  CheckTaskAccounting(worker);
}

}  // namespace

int main() {
  try {
    TestEnqueueDoesNotWaitForProcessorAndPreservesFifo();
    TestDetectionBudgetPreservesTheTail();
    TestImageClonesAreIndependentAndQueueCacheIsBounded();
    TestEnqueueWhileWaitingForAcknowledgement();
    TestRejectsMismatchedAndDuplicateAcknowledgements();
    TestWorkerExceptionIsPropagated();
    TestCloseInputDrainsWhileFrontendAcknowledges();
    TestCancelAndDestructorWakePendingAcknowledgement();
    TestCheckpointCancellationAccountsForActiveTask();
    std::cout << "Async loop worker tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
