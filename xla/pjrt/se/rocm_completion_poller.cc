// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/pjrt/se/rocm_completion_poller.h"

#if defined(__linux__)
#include <sys/prctl.h>
#endif

#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/activate_context.h"

namespace xla {

void PublishCompletion(const BufferSequencingEventRef& event,
                       CompletionCleanup cleanup, absl::Status status) {
  if (cleanup) {
    std::move(cleanup)();
    cleanup = nullptr;
  }
  if (status.ok()) {
    event.SetStateConcrete();
  } else {
    event.SetError(event->AppendErrorContext(std::move(status)));
  }
}

void QuarantineRocmCompletion(CompletionCleanup cleanup) {
  if (cleanup) {
    static auto* quarantined = new std::vector<CompletionCleanup>;
    static auto* quarantine_mu = new std::mutex;
    std::lock_guard lock(*quarantine_mu);
    quarantined->push_back(std::move(cleanup));
  }
}

// The source stream or executor must finish before staging allocations or events used by outstanding GPU work can be released on a submission error.
void RecoverRocmCompletion(se::Stream* stream, CompletionCleanup* cleanup) {
  const absl::Status sync = stream->BlockHostUntilDone();
  if (sync.ok() || stream->parent()->SynchronizeAllActivity()) {
    return;
  }
  LOG(ERROR) << "ROCm completion synchronization failed: " << sync;
  // The driver failed to establish quiescence.
  QuarantineRocmCompletion(std::move(*cleanup));
}

void PublishAfter(BufferSequencingEventRef before,
                  BufferSequencingEventRef event, CompletionCleanup cleanup,
                  absl::Status status) {
  if (before && !before.IsAvailable()) {
    before.AndThen([event = std::move(event), cleanup = std::move(cleanup),
                    status = std::move(status)]() mutable {
      PublishCompletion(event, std::move(cleanup), std::move(status));
    });
  } else {
    PublishCompletion(event, std::move(cleanup), std::move(status));
  }
}

RocmEventCompletionPoller::RocmEventCompletionPoller(
    se::StreamExecutor* executor, WorkerThread* worker,
    const tsl::ThreadOptions& options)
    : executor_(executor), worker_(worker) {
  thread_.reset(tsl::Env::Default()->StartThread(options, "py_xla_rocm_evt",
                                                 [this] { Poll(); }));
}

void RocmEventCompletionPoller::Stop(absl::Status status) {
  {
    std::lock_guard lock(poller_mu_);
    shutdown_status_ = std::move(status);
    stopping_ = true;
  }
  wake_.notify_one();
  thread_.reset();
}

bool RocmEventCompletionPoller::TryEnqueue(
    se::Stream* stream, se::Event* recorded,
    const BufferSequencingEventRef& event, CompletionCleanup& cleanup,
    BufferSequencingEventRef& before) {
  BufferSequencingEventRef retired_fallback;
  std::lock_guard lock(poller_mu_);
  Bucket& bucket = streams_[stream];
  if (bucket.fallback && bucket.fallback.IsAvailable()) {
    retired_fallback = std::move(bucket.fallback);
  }
  if (bucket.fallback || size_ == kCapacity) {
    before = bucket.fallback;
    if (!before && !bucket.pending.empty()) {
      before = bucket.pending.back().event;
    }
    bucket.fallback = event;
    return false;
  }
  bucket.pending.push_back({recorded, event, std::move(cleanup)});
  ++size_;
  ++generation_;
  wake_.notify_one();
  return true;
}

void RocmEventCompletionPoller::Poll() {
  using Clock = std::chrono::steady_clock;
  using namespace std::chrono_literals;
#if defined(__linux__)
  // Relax this thread timed wait slack to 1 us.
  prctl(PR_SET_TIMERSLACK, 1000UL, 0L, 0L, 0L);
#endif
  const std::unique_ptr<se::ActivateContext> active = executor_->Activate();
  std::vector<std::pair<se::Stream*, Request*>> heads;
  std::unique_lock lock(poller_mu_);
  auto idle_since = Clock::now();
  auto spin_budget = 45us;
  while (true) {
    if (size_ == 0) {
      wake_.wait(lock, [&] { return size_ != 0 || stopping_; });
      if (size_ == 0) {
        return;
      }
      idle_since = Clock::now();
      spin_budget = 45us;
    }

    heads.clear();
    for (auto& [stream, bucket] : streams_) {
      if (!bucket.pending.empty()) {
        heads.emplace_back(stream, &bucket.pending.front());
      }
    }
    const bool stopping = stopping_;
    const absl::Status shutdown_status = shutdown_status_;
    const size_t generation = generation_;
    lock.unlock();

    bool progressed = false;
    for (auto [stream, request] : heads) {
      absl::StatusOr<bool> complete = request->recorded->QueryCompletion();
      if (complete.ok() && !*complete && !stopping) {
        continue;
      }
      absl::Status status = complete.status();
      if (complete.ok() && !*complete) {
        status = shutdown_status.ok() ? request->recorded->Synchronize()
                                      : shutdown_status;
      }
      if (!status.ok()) {
        request->event->DisableEventReuse();
        RecoverRocmCompletion(stream, &request->cleanup);
      }
      worker_->Schedule([event = request->event,
                         cleanup = std::move(request->cleanup),
                         status = std::move(status)]() mutable {
        PublishCompletion(event, std::move(cleanup), std::move(status));
      });
      // Keep the head visible for fallback admission until its terminal action has been posted.
      lock.lock();
      Bucket& bucket = streams_.find(stream)->second;
      Request retired = std::move(bucket.pending.front());
      bucket.pending.pop_front();
      if (bucket.pending.empty() && !bucket.fallback) {
        streams_.erase(stream);
      }
      --size_;
      lock.unlock();
      progressed = true;
    }

    lock.lock();
    if (progressed) {
      idle_since = Clock::now();
      spin_budget = 25us;
      continue;
    }
    const auto idle_elapsed = Clock::now() - idle_since;
    if (idle_elapsed < spin_budget) {
      lock.unlock();
      std::this_thread::yield();
      lock.lock();
    } else {
      auto delay = 15us;
      if (idle_elapsed >= 10ms) {
        delay = 200us;
      } else if (idle_elapsed >= 2ms) {
        delay = 20us;
      }
      wake_.wait_for(lock, delay,
                     [&] { return generation_ != generation || stopping_; });
    }
  }
}

}  // namespace xla
