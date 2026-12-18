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

#ifndef XLA_PJRT_SE_ROCM_COMPLETION_POLLER_H_
#define XLA_PJRT_SE_ROCM_COMPLETION_POLLER_H_

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/worker_thread.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"

namespace xla {

using CompletionCleanup = absl::AnyInvocable<void() &&>;

void PublishCompletion(const BufferSequencingEventRef& event,
                       CompletionCleanup cleanup, absl::Status status);
void QuarantineRocmCompletion(CompletionCleanup cleanup);
void RecoverRocmCompletion(se::Stream* stream, CompletionCleanup* cleanup);
void PublishAfter(BufferSequencingEventRef before,
                  BufferSequencingEventRef event, CompletionCleanup cleanup,
                  absl::Status status);

class RocmEventCompletionPoller {
 public:
  RocmEventCompletionPoller(se::StreamExecutor* executor, WorkerThread* worker,
                            const tsl::ThreadOptions& options);
  void Stop(absl::Status status);

  // Serialized with recording by the caller.
  bool TryEnqueue(se::Stream* stream, se::Event* recorded,
                  const BufferSequencingEventRef& event,
                  CompletionCleanup& cleanup, BufferSequencingEventRef& before);

 private:
  struct Request {
    se::Event* recorded;
    BufferSequencingEventRef event;
    CompletionCleanup cleanup;
  };

  struct Bucket {
    std::deque<Request> pending;
    BufferSequencingEventRef fallback;
  };

  void Poll();

  // The maximum in-flight compute count is much smaller than this limit.
  static constexpr size_t kCapacity = 256;
  se::StreamExecutor* const executor_;
  WorkerThread* const worker_;
  std::mutex poller_mu_;
  std::condition_variable wake_;
  absl::flat_hash_map<se::Stream*, Bucket> streams_;
  size_t size_ = 0;
  size_t generation_ = 0;
  bool stopping_ = false;
  absl::Status shutdown_status_;
  std::unique_ptr<tsl::Thread> thread_;
};

}  // namespace xla

#endif  // XLA_PJRT_SE_ROCM_COMPLETION_POLLER_H_
