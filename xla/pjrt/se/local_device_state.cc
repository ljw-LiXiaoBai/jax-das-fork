// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/pjrt/se/local_device_state.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "tsl/profiler/lib/traceme.h"
#include "xla/client/local_client.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/rocm_completion_poller.h"
#include "xla/pjrt/worker_thread.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/protobuf/error_codes.pb.h"
#include "xla/tsl/util/env_var.h"
#include "xla/util.h"

namespace xla {
// Driver callbacks can outlive a failed ROCm synchronization.
class LocalDeviceState::RocmCallbackDispatch
    : public std::enable_shared_from_this<RocmCallbackDispatch> {
 public:
  explicit RocmCallbackDispatch(WorkerThread* worker) : worker_(worker) {}

  void Schedule(CompletionCleanup callback) {
    std::lock_guard lock(mu_);
    if (worker_) {
      worker_->Schedule(std::move(callback));
    } else {
      // A late driver callback can hold a staging buffer or an event whose reuse pool has been destroyed.
      QuarantineRocmCompletion(std::move(callback));
    }
  }

  void TrackFallback(const BufferSequencingEventRef& event) {
    const uint64_t sequence = event->sequence_number();
    {
      std::lock_guard lock(mu_);
      pending_.emplace(sequence, event);
    }
    event.AndThen([dispatch = weak_from_this(), sequence] {
      if (auto owner = dispatch.lock()) {
        std::lock_guard lock(owner->mu_);
        owner->pending_.erase(sequence);
      }
    });
  }

  void Detach(const absl::Status& status) {
    std::lock_guard lock(mu_);
    if (!status.ok() && !pending_.empty()) {
      // Publish errors after dispatched callbacks to avoid concurrent completion of the same event.
      worker_->Schedule([this, status] { FailPending(status); });
    }
    worker_ = nullptr;
  }

 private:
  void FailPending(const absl::Status& status) {
    std::map<uint64_t, BufferSequencingEventRef> pending;
    {
      std::lock_guard lock(mu_);
      pending.swap(pending_);
    }
    // Drain the same stream in record order; already-run callbacks may await earlier events.
    for (const auto& [sequence, event] : pending) {
      if (!event.IsAvailable()) {
        event->DisableEventReuse();
        PublishCompletion(event, nullptr, status);
      }
    }
  }

  std::mutex mu_;
  WorkerThread* worker_;
  std::map<uint64_t, BufferSequencingEventRef> pending_;
};

struct LocalDeviceState::CallbackWorkers {
  explicit CallbackWorkers(const tsl::ThreadOptions& options)
      : callbacks(tsl::Env::Default(), options, "py_xla_callback") {}

  WorkerThread callbacks;
  // Keep blocking waits off the normal callback thread. It can hold work
  // required to unblock the compute stream.
  std::unique_ptr<WorkerThread> compute_waiter;
  std::unique_ptr<se::Stream> copy_stream;
  std::unique_ptr<WorkerThread> copy_submitter;
};

se::Stream* LocalDeviceState::small_write_stream() const {
  if (!callbacks_->compute_waiter) return nullptr;
  if (callbacks_->copy_stream) return callbacks_->copy_stream.get();
  return compute_stream();
}

void LocalDeviceState::SubmitSmallWrite(absl::AnyInvocable<void() &&> fn) {
  if (callbacks_->copy_submitter) {
    callbacks_->copy_submitter->Schedule(std::move(fn));
  } else {
    std::move(fn)();
  }
}

void LocalDeviceState::DrainSmallWrites() {
  if (callbacks_->copy_submitter) callbacks_->copy_submitter->Drain();
}

LocalDeviceState::LocalDeviceState(se::StreamExecutor* executor,
                                   LocalClient* client,
                                   AllocationModel allocation_model,
                                   std::optional<int> max_inflight_computations,
                                   bool allow_event_reuse,
                                   bool use_callback_stream, int device_ordinal,
                                   std::optional<StreamOptions> stream_options,
                                   bool schedule_async)
    : is_rocm_(executor->GetPlatform()->id() == se::rocm::kROCmPlatformId),
      allocation_model_(allocation_model),
      event_pool_(allow_event_reuse),
      executor_(executor),
      client_(client) {
  if (max_inflight_computations.has_value()) {
    compute_semaphore_.emplace(*max_inflight_computations);
  }

  // Setting XLA_PJRT_GPU_ALLOW_DELETE_BEFORE_FULFILL to false will:
  // 1. disallow the host to schedule `create buffer -> use -> delete ->
  // fulfill`, which is a use case unit tested in
  // StreamExecutorGpuClientTest.DeleteBufferThenFulfillBufferNoDeadLock.
  // 2. potentially reduce spikes in HBM usage because the host will wait for
  // buffer fulfillment to be scheduled before destructing it.
  absl::Status status =
      tsl::ReadBoolFromEnvVar("XLA_PJRT_GPU_ALLOW_DELETE_BEFORE_FULFILL", true,
                              &allow_delete_before_fulfill_);
  if (!status.ok()) {
    LOG(ERROR) << "Failed to read XLA_PJRT_GPU_ALLOW_DELETE_BEFORE_FULFILL: "
               << status;
  }

  local_hardware_id_ = executor_->device_ordinal();
  local_device_id_ =
      device_ordinal != -1 ? device_ordinal : executor_->device_ordinal();

  int num_device_to_host_streams =
      stream_options.has_value() ? stream_options->num_device_to_host_streams
                                 : kNumDeviceToHostStreams;
  int num_device_to_device_streams =
      stream_options.has_value() ? stream_options->num_device_to_device_streams
                                 : kNumDeviceToDeviceStreams;

  auto create_stream =
      [executor, &stream_options](
          const std::string& name,
          std::optional<se::StreamPriority> stream_priority_override =
              std::nullopt) {
        std::unique_ptr<stream_executor::Stream> stream;
        if (stream_priority_override.has_value()) {
          stream = executor->CreateStream(*stream_priority_override).value();
        } else if (stream_options.has_value()) {
          stream = executor->CreateStream(stream_options->priority).value();
        } else {
          stream = executor->CreateStream().value();
        }
        if (stream) {
          stream->SetName(name);
        }
        return stream;
      };
  compute_stream_ = create_stream("Compute");
  host_to_device_stream_ = create_stream("Host-to-device");
  if (use_callback_stream) {
    callback_stream_map_ =
        absl::flat_hash_map<se::Stream*, std::unique_ptr<se::Stream>>();
  }
  device_to_host_streams_.reserve(num_device_to_host_streams);
  for (int i = 0; i < num_device_to_host_streams; ++i) {
    device_to_host_streams_.emplace_back(
        create_stream(absl::StrFormat("Device-to-host #%d", i)));
  }
  device_to_device_streams_.reserve(num_device_to_device_streams);
  // TODO(intel-tf): Allow non-zero (non-default) stream priority for SYCL
  // streams once the underlying implementation is available.
  se::StreamPriority d2d_priority =
      executor->GetPlatform()->id() == stream_executor::sycl::kSyclPlatformId
          ? se::StreamPriority::Default
          : se::StreamPriority::Highest;
  for (int i = 0; i < num_device_to_device_streams; ++i) {
    device_to_device_streams_.emplace_back(create_stream(
        absl::StrFormat("Device-to-device #%d", i), d2d_priority));
  }
  fixed_size_pool_usage_streams_.reserve(kNumFixedSizePoolUsageStreams);
  for (int i = 0; i < kNumFixedSizePoolUsageStreams; ++i) {
    fixed_size_pool_usage_streams_.emplace_back(
        create_stream(absl::StrFormat("Fixed size pool #%d", i)));
  }
  external_ready_event_streams_.reserve(kNumExternalReadyEventStreams);
  for (int i = 0; i < kNumExternalReadyEventStreams; ++i) {
    external_ready_event_streams_.emplace_back(
        create_stream(absl::StrFormat("External ready event #%d", i)));
  }
  tsl::ThreadOptions thread_options;
  thread_options.numa_node = executor->numa_node();
  execute_thread_ = std::make_unique<WorkerThread>(
      tsl::Env::Default(), thread_options, "py_xla_execute");
  if (schedule_async) {
    async_dispatch_thread_ = std::make_unique<WorkerThread>(
        tsl::Env::Default(), thread_options, "py_xla_dispatch");
  }
  callbacks_ = std::make_unique<CallbackWorkers>(thread_options);
  bool use_compute_events = false;
  if (use_callback_stream && allocation_model_ == kComputeSynchronized &&
      is_rocm_ &&
      tsl::ReadBoolFromEnvVar("XLA_PJRT_ROCM_COMPUTE_EVENTS", false,
                              &use_compute_events).ok() &&
      use_compute_events) {
    callbacks_->compute_waiter = std::make_unique<WorkerThread>(
        tsl::Env::Default(), thread_options, "py_xla_compute_events");
  }
  // Keep the dispatch queue free to process other work. The execution
  // worker may be waiting for this copy to publish its event.
  if (callbacks_->compute_waiter && async_dispatch_thread_) {
    callbacks_->copy_stream = create_stream("Small host writes");
    callbacks_->copy_submitter = std::make_unique<WorkerThread>(
        tsl::Env::Default(), thread_options, "py_xla_copy_submit");
  }
  cleanup_thread_ = std::make_unique<WorkerThread>(
      tsl::Env::Default(), thread_options, "py_xla_cleanup");
  if (is_rocm_) {
    rocm_callback_dispatch_ =
        std::make_shared<RocmCallbackDispatch>(&callbacks_->callbacks);
    std::string mode;
    const absl::Status mode_status =
        tsl::ReadStringFromEnvVar("XLA_ROCM_COMPLETION_MODE", "p1", &mode);
    const bool p1 = mode_status.ok() && absl::EqualsIgnoreCase(mode, "p1");
    reuse_definition_event_ =
        p1 || (mode_status.ok() && absl::EqualsIgnoreCase(mode, "p0"));
    if (p1) {
      completion_poller_ = std::make_unique<RocmEventCompletionPoller>(
          executor_, &callbacks_->callbacks, thread_options);
    }
    if (!reuse_definition_event_ &&
        (!mode_status.ok() || !absl::EqualsIgnoreCase(mode, "legacy"))) {
      LOG(WARNING) << "Invalid XLA_ROCM_COMPLETION_MODE, using legacy: "
                   << mode;
    }
  }
}

LocalDeviceState::~LocalDeviceState() {
  DrainSmallWrites();
  absl::Status status = SynchronizeAllActivity();
  execute_thread_.reset();
  async_dispatch_thread_.reset();
  const auto stop_workers = [this] {
    callbacks_.reset();
    cleanup_thread_.reset();
  };
  // A scheduling thread could have submitted work during the first sync.
  if (is_rocm_) {
    const absl::Status drained = SynchronizeAllActivity();
    status.Update(drained);
    if (completion_poller_) {
      completion_poller_->Stop(drained);
      completion_poller_.reset();
    }
    rocm_callback_dispatch_->Detach(drained);
    stop_workers();
  } else {
    // Drain the compute-event and callback workers before touching
    // compute_events_. After SynchronizeAllActivity() above, all GPU host
    // callbacks have been invoked, but the closures they scheduled (e.g. the
    // AndThen that pops compute_events_) may still be queued. compute_events_
    // is declared after callbacks_ in the class, so destroying it first would
    // race with those closures.
    if (callbacks_->compute_waiter) callbacks_->compute_waiter->Drain();
    callbacks_->callbacks.Drain();
  }
  if (!status.ok()) {
    LOG(ERROR) << "Error when closing device: " << status;
  }

  external_ready_event_streams_.clear();
  fixed_size_pool_usage_streams_.clear();
  device_to_device_streams_.clear();
  device_to_host_streams_.clear();
  {
    absl::MutexLock lock(stream_pool_mu_);
    usage_stream_pool_ = {};
  }
  {
    absl::MutexLock lock(callback_stream_map_mu_);
    if (callback_stream_map_.has_value()) {
      callback_stream_map_.reset();
    }
  }
  if (!is_rocm_) {
    callbacks_->copy_stream.reset();
  }
  host_to_device_stream_.reset();
  compute_stream_.reset();

  if (!is_rocm_) {
    stop_workers();
  }

  compute_events_.clear();
}

absl::Status LocalDeviceState::SynchronizeAllActivity() {
  absl::Status status;
  // TODO(phawkins): in theory the call to SynchronizeAllActivity below should
  // suffice. However on the Host platform SynchronizeAllActivity is a dummy
  // implementation that doesn't actually block. To make sure activity has
  // stopped, also block on the compute stream. If SynchronizeAllActivity is
  // fixed, we could remove the BlockHostUntilDone call.
  status.Update(compute_stream_->BlockHostUntilDone());
  if (callback_stream_map_.has_value()) {
    absl::MutexLock lock(callback_stream_map_mu_);
    for (auto& callback_stream : callback_stream_map_.value()) {
      status.Update(callback_stream.second->BlockHostUntilDone());
    }
  }
  for (auto& stream : device_to_host_streams_) {
    status.Update(stream->BlockHostUntilDone());
  }
  bool ok = compute_stream_->parent()->SynchronizeAllActivity();
  if (!ok) {
    status.Update(Unknown("SynchronizeAllActivity failed."));
  }
  return status;
}

absl::Status LocalDeviceState::ThenMemcpyDeviceToDevice(
    se::Stream* transfer_stream, se::Stream* dst_stream,
    se::DeviceAddressBase src_buffer, se::DeviceAddressBase dst_buffer) {
  // The default implementation simply calls MemcpyD2D, and assumes that
  // the buffer addresses identify the devices. This does not work
  // on all platforms; this method is virtual so it can be overridden.
  return transfer_stream->MemcpyD2D(&dst_buffer, src_buffer, dst_buffer.size());
}

absl::Status LocalDeviceState::ThenExecuteCallback(
    se::Stream* stream, absl::AnyInvocable<void() &&> callback,
    absl::AnyInvocable<void(absl::Status) &&> error_cb, absl::string_view tag) {
  return ThenExecuteCallbackOnEvent(stream, nullptr, std::move(callback),
                                    std::move(error_cb), tag);
}

absl::Status LocalDeviceState::ThenExecuteCallbackOnEvent(
    se::Stream* stream, se::Event* recorded_event,
    absl::AnyInvocable<void() &&> callback,
    absl::AnyInvocable<void(absl::Status) &&> error_cb, absl::string_view tag) {
  tsl::profiler::TraceMe traceme([&] {
    return tag.empty() ? "ThenExecuteCallback"
                       : absl::StrCat("ThenExecuteCallback:", tag);
  });
  if (callback_stream_map_.has_value()) {
    se::Stream* callback_exec_stream = nullptr;
    {
      // Prevent concurrent updates to the callback stream map.
      absl::MutexLock lock(callback_stream_map_mu_);
      auto it = callback_stream_map_->find(stream);
      if (it == callback_stream_map_->end()) {
        tsl::profiler::TraceMe traceme_create("CreateCallbackStream");
        ABSL_ASSIGN_OR_RETURN(auto new_stream, executor_->CreateStream());
        new_stream->SetName(
            absl::StrFormat("Callback for %s", stream->GetName()));
        it =
            callback_stream_map_->insert({stream, std::move(new_stream)}).first;
      }
      callback_exec_stream = it->second.get();
    }
    tsl::profiler::TraceMe traceme_create("LocalDeviceState::WaitFor");
    ABSL_RETURN_IF_ERROR(recorded_event
                             ? callback_exec_stream->WaitFor(recorded_event)
                             : callback_exec_stream->WaitFor(stream));
    stream = callback_exec_stream;
  }
  if (is_rocm_) {
    if (error_cb) {
      error_cb = [dispatch = rocm_callback_dispatch_,
                  cb = std::move(error_cb)](absl::Status status) mutable {
        dispatch->Schedule(
            [cb = std::move(cb), status]() mutable { std::move(cb)(status); });
      };
    }
    return stream->DoHostCallback(
        [dispatch = rocm_callback_dispatch_,
         cb = std::move(callback)]() mutable {
          dispatch->Schedule(std::move(cb));
        },
        std::move(error_cb));
  }
  if (error_cb) {
    error_cb = [cb = std::move(error_cb),
                worker = &callbacks_->callbacks](absl::Status status) mutable {
      worker->Schedule(
          [cb = std::move(cb), status]() mutable { std::move(cb)(status); });
    };
  }
  return stream->DoHostCallback(
      [worker = &callbacks_->callbacks,
       callback{std::move(callback)}]() mutable {
        worker->Schedule(std::move(callback));
      },
      std::move(error_cb));
}

se::Stream* LocalDeviceState::GetDeviceToHostStream() {
  absl::MutexLock lock(mu_);
  int i = next_device_to_host_stream_;
  next_device_to_host_stream_ =
      (next_device_to_host_stream_ + 1) % device_to_host_streams_.size();
  return device_to_host_streams_.at(i).get();
}

se::Stream* LocalDeviceState::GetDeviceToDeviceStream() {
  absl::MutexLock lock(mu_);
  int i = next_device_to_device_stream_;
  next_device_to_device_stream_ =
      (next_device_to_device_stream_ + 1) % device_to_device_streams_.size();
  return device_to_device_streams_.at(i).get();
}

se::Stream* LocalDeviceState::GetFixedSizePoolUsageStream() {
  absl::MutexLock lock(mu_);
  int i = next_fixed_size_pool_usage_stream_;
  next_fixed_size_pool_usage_stream_ =
      (next_fixed_size_pool_usage_stream_ + 1) %
      fixed_size_pool_usage_streams_.size();
  return fixed_size_pool_usage_streams_.at(i).get();
}

se::Stream* LocalDeviceState::GetExternalReadyEventStream() {
  absl::MutexLock lock(mu_);
  int i = next_external_ready_event_stream_;
  next_external_ready_event_stream_ = (next_external_ready_event_stream_ + 1) %
                                      external_ready_event_streams_.size();
  return external_ready_event_streams_.at(i).get();
}

absl::StatusOr<se::Stream*> LocalDeviceState::GetStreamFromExternalStream(
    std::intptr_t stream) {
  // TODO(skyewm): replace with map lookup if performance is an issue (currently
  // it just iterates over 4 streams).
  for (const std::unique_ptr<se::Stream>& se_stream :
       external_ready_event_streams_) {
    if (absl::bit_cast<std::intptr_t>(
            se_stream->platform_specific_handle().stream) == stream) {
      return se_stream.get();
    }
  }
  return NotFound(
      "GetStreamFromExternalStream failed to find stream. Only GPU streams "
      "used for dlpack imports are supported.");
}

std::vector<se::Stream*> LocalDeviceState::GetDeviceToDeviceStreams() {
  absl::MutexLock lock(mu_);
  std::vector<se::Stream*> result;
  result.reserve(device_to_device_streams_.size());
  for (const auto& stream : device_to_device_streams_) {
    result.push_back(stream.get());
  }
  return result;
}

std::unique_ptr<se::Stream> LocalDeviceState::BorrowStreamFromPool() {
  {
    absl::MutexLock lock(stream_pool_mu_);
    if (!usage_stream_pool_.empty()) {
      std::unique_ptr<se::Stream> stream = std::move(usage_stream_pool_.top());
      usage_stream_pool_.pop();
      auto status = stream->RefreshStatus();  // Can return error::Unimplemented
      // Stream may fail with "ABORTED: Bad connection".
      if (status.code() != tsl::error::ABORTED) {
        CHECK(stream->ok()) << status;
      }
      return stream;
    }
  }

  // The stream pool is empty, create a new stream.
  absl::StatusOr<std::unique_ptr<se::Stream>> stream =
      compute_stream_->parent()->CreateStream();
  CHECK_OK(stream);
  (*stream)->SetName("Pool stream");
  return std::move(*stream);
}

void LocalDeviceState::ReturnStreamToPool(std::unique_ptr<se::Stream> stream) {
  auto status = stream->RefreshStatus();  // Can return error::Unimplemented
  // Stream may fail with "ABORTED: Bad connection".
  if (status.code() != tsl::error::ABORTED) {
    CHECK(stream->ok()) << status;
  }
  absl::MutexLock lock(stream_pool_mu_);
  usage_stream_pool_.push(std::move(stream));
}


absl::Status LocalDeviceState::AllocateAndRecordEvent(
    AsyncWorkRunner* async_work_runner, BufferSequencingEventRef event,
    se::Stream* stream, absl::string_view tag,
    absl::AnyInvocable<void() &&> cleanup) {
  absl::StatusOr<EventPool::Handle> device_event =
      event_pool().AllocateEvent(async_work_runner, stream->parent());
  if (device_event.ok()) {
    return RecordEventAndNotify(std::move(event), stream,
                                *std::move(device_event), tag,
                                std::move(cleanup));
  }
  if (is_rocm_) {
    RecoverRocmCompletion(stream, &cleanup);
  }
  event->SetDefinedStatus(device_event.status());
  PublishCompletion(event, std::move(cleanup), device_event.status());
  return device_event.status();
}

absl::Status LocalDeviceState::RecordEventAndNotify(
    BufferSequencingEventRef event, se::Stream* stream,
    EventPool::Handle device_event, absl::string_view tag,
    CompletionCleanup cleanup) {
  std::unique_lock submit_lock(completion_submit_mu_, std::defer_lock);
  if (reuse_definition_event_) {
    submit_lock.lock();
  }
  absl::Status status = event_pool().ThenRecordEvent(stream, device_event);
  if (!status.ok()) {
    if (submit_lock.owns_lock()) {
      submit_lock.unlock();
    }
    if (is_rocm_) {
      RecoverRocmCompletion(stream, &cleanup);
    }
    event->SetDefinedStatus(status);
    PublishCompletion(event, std::move(cleanup), status);
    return status;
  }
  se::Event* recorded_event = device_event.event();
  event->SetSequencingEvent(std::move(device_event), stream);

  BufferSequencingEventRef before;
  if (completion_poller_ &&
      completion_poller_->TryEnqueue(stream, recorded_event, event, cleanup,
                                     before)) {
    return absl::OkStatus();
  }

  if (is_rocm_) {
    rocm_callback_dispatch_->TrackFallback(event);
  }
  // Retain a copy of the owner and any staging allocation until callback registration succeeds, or until error recovery has synchronized the GPU.
  std::shared_ptr<CompletionCleanup> retained;
  if (cleanup) {
    retained = std::make_shared<CompletionCleanup>(std::move(cleanup));
  }
  auto complete = [event, before, retained](absl::Status status) mutable {
    if (!event.IsAvailable()) {
      PublishAfter(std::move(before), event,
                   retained ? std::move(*retained) : CompletionCleanup(),
                   std::move(status));
    }
  };
  status = ThenExecuteCallbackOnEvent(
      stream, reuse_definition_event_ ? recorded_event : nullptr,
      [complete]() mutable { complete(absl::OkStatus()); },
      is_rocm_ ? absl::AnyInvocable<void(absl::Status) &&>() : complete, tag);
  if (submit_lock.owns_lock()) {
    submit_lock.unlock();
  }
  if (!status.ok()) {
    event->DisableEventReuse();
    if (is_rocm_) {
      if (retained) {
        cleanup = std::move(*retained);
      }
      RecoverRocmCompletion(stream, &cleanup);
      if (retained) {
        *retained = std::move(cleanup);
      }
    }
    // Other backends may also invoke error_cb for a failed registration.
    callbacks_->callbacks.Schedule([complete = std::move(complete),
                                    status]() mutable { complete(status); });
  }
  return status;
}

absl::StatusOr<BufferSequencingEventRef>
LocalDeviceState::GetEventForComputeStreamSyncPoint(
    size_t sync_point, AsyncWorkRunner* async_work_runner,
    bool nullptr_if_past) {
  absl::MutexLock submit(compute_sync_point_mu_);
  mu_.lock();
  size_t cur_sync_point = next_compute_stream_sync_point_.load();
  if (sync_point < base_compute_event_sequence_id_ + compute_events_.size()) {
    BufferSequencingEventRef event;
    if (sync_point < base_compute_event_sequence_id_) {
      if (!nullptr_if_past) {
        DCHECK_GT(compute_events_.size(), 0);
        event = compute_events_.front();
      }
    } else {
      event = compute_events_[sync_point - base_compute_event_sequence_id_];
    }
    mu_.unlock();
    return event;
  }
  next_compute_stream_sync_point_.store(cur_sync_point + 1);
  mu_.unlock();
  auto event = BufferSequencingEvent::Create(async_work_runner);
  auto status =
      AllocateAndRecordEvent(async_work_runner, event, compute_stream(),
                             "GetEventForComputeStreamSyncPoint");
  if (!status.ok()) {
    return status;
  }
  mu_.lock();
  while (!(cur_sync_point - base_compute_event_sequence_id_ <
           compute_events_.size())) {
    // Pad for any failed event allocations.
    compute_events_.push_back(event);
  }
  mu_.unlock();
  event.AndThen([this, cur_sync_point]() {
    absl::MutexLock l(mu_);
    while (base_compute_event_sequence_id_ < cur_sync_point) {
      compute_events_.pop_front();
      ++base_compute_event_sequence_id_;
    }
  });
  return event;
}

}  // namespace xla
