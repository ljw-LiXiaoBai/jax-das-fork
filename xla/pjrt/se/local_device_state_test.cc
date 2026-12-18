// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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

#if defined(__linux__)
#include <sys/prctl.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/semaphore.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace {

using absl_testing::IsOk;
using ::testing::_;
using ::testing::A;
using ::testing::NiceMock;

constexpr char kMode[] = "XLA_ROCM_COMPLETION_MODE";
constexpr size_t kPollerCapacity = 256;
const absl::Status kRecordError = absl::ResourceExhaustedError("record");
const absl::Status kWaitError = absl::InvalidArgumentError("wait");
const absl::Status kCallbackError = absl::UnavailableError("callback");
const absl::Status kQueryError = absl::AbortedError("query");

class FakeRocmPlatform : public se::Platform {
 public:
  se::PlatformId id() const override { return se::rocm::kROCmPlatformId; }
  const std::string& Name() const override { return name_; }
  int VisibleDeviceCount() const override { return 1; }

  absl::StatusOr<std::unique_ptr<se::DeviceDescription>> DescriptionForDevice(
      int ordinal) const override {
    return absl::UnimplementedError("fake");
  }
  absl::StatusOr<se::StreamExecutor*> ExecutorForDevice(int ordinal) override {
    return absl::UnimplementedError("fake");
  }

 private:
  const std::string name_ = "ROCM";
};

class FakeEvent : public se::Event {
 public:
  explicit FakeEvent(std::atomic<int>& query_count, std::atomic<int>& destroyed)
      : query_count_(query_count), destroyed_(destroyed) {}
  ~FakeEvent() override { ++destroyed_; }

  absl::StatusOr<bool> QueryCompletion() override {
    ++query_count_;
    const int value = result.load();
    if (value < 0) {
      return kQueryError;
    }
    return value > 0;
  }

  absl::Status Synchronize() override {
    result = 1;
    return absl::OkStatus();
  }

  std::atomic<int> result{0};

 private:
  std::atomic<int>& query_count_;
  std::atomic<int>& destroyed_;
};

class FakeStream : public NiceMock<se::MockStream> {
 public:
  explicit FakeStream(se::StreamExecutor* executor) {
    ON_CALL(*this, parent).WillByDefault([executor] { return executor; });
    ON_CALL(*this, GetName).WillByDefault([this]() -> const std::string& {
      return name_;
    });
    ON_CALL(*this, SetName).WillByDefault([this](std::string name) {
      name_ = std::move(name);
    });
    ON_CALL(*this, RecordEvent).WillByDefault([this](se::Event* event) {
      recorded.push_back(static_cast<FakeEvent*>(event));
      return record_status;
    });
    ON_CALL(*this, WaitFor(A<se::Event*>()))
        .WillByDefault([this](se::Event* event) {
          waited.push_back(event);
          return wait_status;
        });
    ON_CALL(*this, WaitFor(A<se::Stream*>())).WillByDefault([](se::Stream*) {
      ADD_FAILURE() << "Unexpected stream-level wait";
      return absl::OkStatus();
    });
    ON_CALL(*this, DoHostCallbackWithStatus)
        .WillByDefault([this](absl::AnyInvocable<absl::Status() &&> callback) {
          if (callback_status.ok()) {
            callbacks.push_back(std::move(callback));
          }
          return callback_status;
        });
    ON_CALL(*this, BlockHostUntilDone).WillByDefault([this] {
      ++synchronizations;
      RunCallbacks();
      return absl::OkStatus();
    });
  }

  void RunCallbacks() {
    for (auto& callback : std::exchange(callbacks, {})) {
      EXPECT_THAT(std::move(callback)(), IsOk());
    }
  }

  std::vector<FakeEvent*> recorded;
  std::vector<se::Event*> waited;
  std::vector<absl::AnyInvocable<absl::Status() &&>> callbacks;
  absl::Status record_status;
  absl::Status wait_status;
  absl::Status callback_status;
  std::atomic<int> synchronizations{0};

 private:
  std::string name_;
};

class LocalDeviceStateTest : public testing::Test {
 protected:
  void SetUp() override {
    if (const char* mode = std::getenv(kMode)) {
      original_mode_ = mode;
    }
    ON_CALL(executor_, GetPlatform).WillByDefault([this] {
      return &platform_;
    });
    ON_CALL(executor_, numa_node).WillByDefault([] { return -1; });
    ON_CALL(executor_, SynchronizeAllActivity).WillByDefault([] {
      return true;
    });
    ON_CALL(executor_, Activate).WillByDefault([this] {
      activated_.Notify();
      return std::unique_ptr<se::ActivateContext>();
    });
    ON_CALL(executor_, CreateStream).WillByDefault([this](auto) {
      auto stream = std::make_unique<FakeStream>(&executor_);
      streams_.push_back(stream.get());
      return absl::StatusOr<std::unique_ptr<se::Stream>>(std::move(stream));
    });
    ON_CALL(executor_, CreateEvent).WillByDefault([this] {
      ++allocated_;
      return absl::StatusOr<std::unique_ptr<se::Event>>(
          std::make_unique<FakeEvent>(queries_, destroyed_));
    });
  }

  void TearDown() override {
    device_.reset();
    if (original_mode_) {
      tsl::setenv(kMode, original_mode_->c_str(), 1);
    } else {
      tsl::unsetenv(kMode);
    }
  }

  void Start(const char* mode, bool reuse = false) {
    if (mode) {
      tsl::setenv(kMode, mode, 1);
    } else {
      tsl::unsetenv(kMode);
    }
    device_ = std::make_unique<LocalDeviceState>(
        &executor_, nullptr, LocalDeviceState::kComputeSynchronized, 16, reuse,
        /*use_callback_stream=*/true);
  }

  FakeStream* compute() {
    return static_cast<FakeStream*>(device_->compute_stream());
  }

  absl::Status Record(const BufferSequencingEventRef& event,
                      FakeStream* stream = nullptr,
                      absl::AnyInvocable<void() &&> cleanup = {}) {
    return device_->AllocateAndRecordEvent(nullptr, event,
                                           stream ? stream : compute(), "test",
                                           std::move(cleanup));
  }

  static BufferSequencingEventRef Event() {
    return BufferSequencingEvent::Create(nullptr);
  }

  static bool Await(const BufferSequencingEventRef& event) {
    auto notification = std::make_shared<absl::Notification>();
    event.AndThen([notification] { notification->Notify(); });
    return notification->WaitForNotificationWithTimeout(absl::Seconds(3));
  }

  FakeRocmPlatform platform_;
  NiceMock<se::MockStreamExecutor> executor_;
  std::vector<FakeStream*> streams_;
  std::atomic<int> allocated_{0};
  std::atomic<int> queries_{0};
  std::atomic<int> destroyed_{0};
  absl::Notification activated_;
  std::optional<std::string> original_mode_;
  std::unique_ptr<LocalDeviceState> device_;
};

TEST_F(LocalDeviceStateTest, P0WaitsOnDefinitionEventAndReusesAfterCleanup) {
  Start("p0", /*reuse=*/true);
  auto event = Event();
  std::atomic<int> cleaned{0};
  ASSERT_THAT(Record(event, nullptr, [&] { ++cleaned; }), IsOk());
  ASSERT_EQ(compute()->recorded.size(), 1);
  auto* recorded = compute()->recorded.front();
  auto* callback_stream = streams_.back();
  ASSERT_EQ(callback_stream->waited.size(), 1);
  EXPECT_EQ(callback_stream->waited.front(), recorded);
  ASSERT_EQ(callback_stream->callbacks.size(), 1);
  EXPECT_FALSE(event.IsAvailable());
  EXPECT_EQ(cleaned, 0);
  EXPECT_EQ(destroyed_, 0);

  event.reset();
  auto other = Event();
  ASSERT_THAT(Record(other), IsOk());
  EXPECT_EQ(allocated_, 2);
  callback_stream->RunCallbacks();
  ASSERT_TRUE(Await(other));
  EXPECT_EQ(cleaned, 1);
  auto reused = Event();
  ASSERT_THAT(Record(reused), IsOk());
  EXPECT_EQ(allocated_, 2);
  EXPECT_EQ(compute()->recorded.back(), recorded);
  callback_stream->RunCallbacks();
  ASSERT_TRUE(Await(reused));
}

TEST_F(LocalDeviceStateTest, P0RecordErrorSettlesDefinitionAndTerminal) {
  Start("P0");
  compute()->record_status = kRecordError;
  auto event = Event();
  std::atomic<int> cleaned{0};
  std::atomic<int> terminal{0};
  event.AndThen([&] { ++terminal; });
  EXPECT_EQ(Record(event, nullptr,
                   [&] {
                     EXPECT_EQ(compute()->synchronizations, 1);
                     ++cleaned;
                   }),
            kRecordError);
  ASSERT_TRUE(Await(event));
  EXPECT_EQ(event.GetError(), kRecordError);
  EXPECT_EQ(event->GetDefinedStatus(), kRecordError);
  EXPECT_EQ(event->IsPredeterminedError(), true);
  EXPECT_EQ(cleaned, 1);
  EXPECT_EQ(terminal, 1);
  EXPECT_EQ(destroyed_, 1);
}

TEST_F(LocalDeviceStateTest, P0WaitAndCallbackFailuresRecoverBeforeCleanup) {
  Start("p0");
  auto first = Event();
  ASSERT_THAT(Record(first), IsOk());
  auto* callback_stream = streams_.back();
  callback_stream->RunCallbacks();
  ASSERT_TRUE(Await(first));

  std::atomic<int> cleaned{0};
  std::atomic<int> terminal{0};
  auto verify_error = [&](const absl::Status& status) {
    auto event = Event();
    const int syncs = compute()->synchronizations;
    auto finished = std::make_shared<absl::Notification>();
    event.AndThen([&terminal, finished] {
      ++terminal;
      finished->Notify();
    });
    EXPECT_EQ(Record(event, nullptr,
                     [&, syncs] {
                       EXPECT_GT(compute()->synchronizations.load(), syncs);
                       ++cleaned;
                     }),
              status);
    ASSERT_TRUE(finished->WaitForNotificationWithTimeout(absl::Seconds(3)));
    EXPECT_EQ(event.GetError(), status);
    EXPECT_TRUE(callback_stream->callbacks.empty());
  };

  callback_stream->wait_status = kWaitError;
  verify_error(kWaitError);
  callback_stream->wait_status = absl::OkStatus();
  callback_stream->callback_status = kCallbackError;
  verify_error(kCallbackError);
  EXPECT_EQ(cleaned, 2);
  EXPECT_EQ(terminal, 2);
}

#if defined(__linux__)
TEST_F(LocalDeviceStateTest, P1PollerSetsOneMicrosecondTimerSlack) {
  EXPECT_CALL(executor_, Activate).WillOnce([this] {
    EXPECT_EQ(prctl(PR_GET_TIMERSLACK, 0L, 0L, 0L, 0L), 1000);
    activated_.Notify();
    return std::unique_ptr<se::ActivateContext>();
  });
  Start("p1");
  ASSERT_TRUE(activated_.WaitForNotificationWithTimeout(absl::Seconds(3)));
}
#endif

TEST_F(LocalDeviceStateTest, P1IdleWakeFifoCrossStreamAndError) {
  Start("p1");
  ASSERT_TRUE(activated_.WaitForNotificationWithTimeout(absl::Seconds(3)));
  EXPECT_EQ(queries_, 0);
  auto* second_stream =
      static_cast<FakeStream*>(device_->host_to_device_stream());
  auto first = Event();
  auto second = Event();
  auto independent = Event();
  first->AddErrorContext("executable_name", "test-executable");
  Semaphore& semaphore = *device_->compute_semaphore();
  first.AndThen([reservation = semaphore.ScopedAcquire(1)] {});
  std::atomic<int> first_cleaned{0};
  std::atomic<int> second_cleaned{0};
  ASSERT_THAT(Record(first, nullptr, [&] { ++first_cleaned; }), IsOk());
  ASSERT_THAT(Record(second, nullptr,
                     [&] {
                       EXPECT_EQ(first_cleaned, 1);
                       ++second_cleaned;
                     }),
              IsOk());
  ASSERT_THAT(Record(independent, second_stream), IsOk());

  compute()->recorded.at(1)->result = 1;
  second_stream->recorded.front()->result = 1;
  ASSERT_TRUE(Await(independent));
  EXPECT_FALSE(first.IsAvailable());
  EXPECT_FALSE(second.IsAvailable());
  EXPECT_EQ(first_cleaned, 0);
  EXPECT_GT(queries_, 0);
  EXPECT_EQ(semaphore.value(), 15);

  compute()->recorded.front()->result = -1;
  ASSERT_TRUE(Await(second));
  ASSERT_TRUE(Await(first));
  EXPECT_EQ(first.GetError().code(), kQueryError.code());
  EXPECT_EQ(first.GetError().message(), kQueryError.message());
  EXPECT_EQ(first.GetError().GetPayload("executable_name"),
            absl::Cord("test-executable"));
  EXPECT_FALSE(second.IsError());
  EXPECT_EQ(first_cleaned, 1);
  EXPECT_EQ(second_cleaned, 1);
  EXPECT_EQ(semaphore.value(), semaphore.capacity());
}

TEST_F(LocalDeviceStateTest, P1ConcurrentProducersSettleExactlyOnce) {
  Start("p1");
  constexpr int kProducers = 4;
  constexpr int kPerProducer = 20;
  std::atomic<int> cleaned{0};
  std::vector<BufferSequencingEventRef> events;
  for (int i = 0; i < kProducers * kPerProducer; ++i) {
    events.push_back(Event());
  }
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      for (int i = p * kPerProducer; i < (p + 1) * kPerProducer; ++i) {
        EXPECT_THAT(Record(events[i], nullptr, [&] { ++cleaned; }), IsOk());
      }
    });
  }
  for (auto& producer : producers) {
    producer.join();
  }
  for (auto* recorded : compute()->recorded) {
    recorded->result = 1;
  }
  for (const auto& event : events) {
    ASSERT_TRUE(Await(event));
    EXPECT_FALSE(event.IsError());
  }
  EXPECT_EQ(cleaned, kProducers * kPerProducer);
}

TEST_F(LocalDeviceStateTest, P1CapacityFallbackKeepsSameStreamOrder) {
  Start("p1");
  auto cleaned = std::make_shared<std::atomic<size_t>>(0);
  std::vector<BufferSequencingEventRef> events;
  for (size_t i = 0; i < kPollerCapacity + 2; ++i) {
    events.push_back(Event());
    ASSERT_THAT(Record(events.back(), nullptr,
                       [cleaned, i] { EXPECT_EQ(cleaned->fetch_add(1), i); }),
                IsOk());
  }
  auto* callback_stream = streams_.back();
  ASSERT_EQ(callback_stream->waited.size(), 2);
  ASSERT_EQ(callback_stream->callbacks.size(), 2);
  EXPECT_EQ(callback_stream->waited[0], compute()->recorded[kPollerCapacity]);
  EXPECT_EQ(callback_stream->waited[1],
            compute()->recorded[kPollerCapacity + 1]);
  callback_stream->RunCallbacks();
  EXPECT_FALSE(events.back().IsAvailable());

  for (FakeEvent* recorded : compute()->recorded) {
    recorded->result = 1;
  }
  ASSERT_TRUE(Await(events.back()));
  EXPECT_EQ(cleaned->load(), events.size());
}

TEST_F(LocalDeviceStateTest, P1TeardownDrainsPendingReadyAndErrorEvents) {
  Start("p1");
  auto pending = device_->GetEventForComputeStreamSyncPoint(
      device_->GetNextComputeStreamSyncPoint(), nullptr);
  ASSERT_THAT(pending, IsOk());
  auto complete = Event();
  auto error = Event();
  std::atomic<int> cleaned{0};
  ASSERT_THAT(Record(complete, nullptr, [&] { ++cleaned; }), IsOk());
  ASSERT_THAT(Record(error, nullptr, [&] { ++cleaned; }), IsOk());
  compute()->recorded[1]->result = 1;
  compute()->recorded[2]->result = -1;
  device_.reset();
  EXPECT_TRUE(pending->IsConcrete());
  EXPECT_TRUE(complete.IsConcrete());
  EXPECT_TRUE(error.IsError());
  EXPECT_EQ(cleaned, 2);
}

TEST_F(LocalDeviceStateTest, P1TeardownPropagatesSynchronizationError) {
  Start("p1");
  ON_CALL(*compute(), BlockHostUntilDone).WillByDefault([] {
    return absl::DataLossError("shutdown synchronization");
  });
  auto pending = Event();
  ASSERT_THAT(Record(pending), IsOk());
  device_.reset();
  ASSERT_TRUE(pending.IsError());
  EXPECT_EQ(pending.GetError(),
            absl::DataLossError("shutdown synchronization"));
}

TEST_F(LocalDeviceStateTest, QuarantinesLateHostCallbackAfterFailedRocmTeardown) {
  Start("p1", /*reuse=*/true);
  for (int i = 0; i < kPollerCapacity; ++i) {
    ASSERT_THAT(Record(Event()), IsOk());
  }
  auto cleaned = std::make_shared<std::atomic<int>>(0);
  auto first = Event();
  auto last = Event();
  ASSERT_THAT(Record(first, nullptr, [cleaned] { ++*cleaned; }), IsOk());
  ASSERT_THAT(Record(last, nullptr, [cleaned] { ++*cleaned; }), IsOk());
  FakeStream* callback_stream = streams_.back();
  ON_CALL(executor_, SynchronizeAllActivity).WillByDefault([] { return false; });
  const absl::Status error =
      absl::DataLossError("stream synchronization failed");
  ON_CALL(*callback_stream, BlockHostUntilDone).WillByDefault([error] {
    return error;
  });
  ASSERT_EQ(callback_stream->callbacks.size(), 2);
  auto late_callbacks = std::move(callback_stream->callbacks);
  callback_stream->callbacks.clear();

  for (FakeEvent* recorded : compute()->recorded) {
    recorded->result = 1;
  }
  device_.reset();
  ASSERT_TRUE(first.IsAvailable());
  ASSERT_TRUE(last.IsAvailable());
  ASSERT_TRUE(first.IsError());
  ASSERT_TRUE(last.IsError());
  EXPECT_EQ(first.GetError(), error);
  EXPECT_EQ(last.GetError(), error);

  const int destroyed_before_callback = destroyed_;
  EXPECT_GT(destroyed_before_callback, 0);
  for (auto& callback : late_callbacks) {
    EXPECT_THAT(std::move(callback)(), IsOk());
  }
  first.reset();
  last.reset();
  EXPECT_EQ(cleaned->load(), 0);
  EXPECT_EQ(destroyed_, destroyed_before_callback);
}

}  // namespace
}  // namespace xla
