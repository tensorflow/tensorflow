/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/pjrt/distributed/coordination/coordination_service_agent.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/pjrt/distributed/coordination/coordination_client.h"
#include "xla/pjrt/distributed/coordination/coordination_service.h"
#include "xla/pjrt/distributed/coordination/coordination_service.pb.h"
#include "xla/pjrt/distributed/coordination/coordination_service_error_util.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/distributed_runtime/call_options.h"
#include "xla/tsl/framework/cancellation.h"
#include "xla/tsl/lib/monitoring/gauge.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/protobuf/coordination_config.pb.h"
#include "xla/util.h"

namespace xla {

using xla::coordination::KeyValueEntry;
using xla::coordination::TaskState;

namespace {

auto* enabled_usage_metric = tsl::monitoring::Gauge<bool, 0>::New(
    "/coordination_service/v2/agent/enabled",
    "Tracks usage of coordination service.");

constexpr char kHeartbeatThread[] = "CoordinationServiceHeartbeatLoop";

// How long the heartbeat thread waits after the error polling RPC fails before
// it checks, with a heartbeat, that the service is reachable again. The delay
// gives a dropped connection time to recover and limits how often error
// polling is restarted.
constexpr absl::Duration kErrorPollingResumeDelay = absl::Seconds(1);

// Returns true if `status` says that the RPC itself failed (for example because
// the connection to the coordination service was lost), as opposed to an error
// that the coordination service reported.
bool IsRpcUnavailableError(const absl::Status& status) {
  return absl::IsUnavailable(status) &&
         !status.GetPayload(CoordinationErrorPayloadKey()).has_value();
}

}  // namespace

/*static*/ absl::StatusOr<std::unique_ptr<CoordinationServiceAgent>>
CoordinationServiceAgent::Create(
    tsl::Env* env, int task_id, const Config& config,
    std::unique_ptr<CoordinationClient> leader_client,
    tsl::StatusCallback error_fn) {
  // Validate arguments.
  if (leader_client == nullptr) {
    return MakeCoordinationError(InvalidArgument(
        "CoordinationServiceAgent must have a valid leader client."));
  }

  // Record coordination service agent metric.
  enabled_usage_metric->GetCell()->Set(true);

  // The CoordinationServiceAgent constructor is private, so we can't call
  // std::make_unique.
  return absl::WrapUnique(new CoordinationServiceAgent(
      env, task_id, config, error_fn, std::move(leader_client)));
}

bool CoordinationServiceAgent::IsConnected() {
  absl::MutexLock l(state_mu_);
  return state_ == TaskState::CONNECTED;
}

bool CoordinationServiceAgent::IsError() {
  absl::MutexLock l(state_mu_);
  return state_ == TaskState::ERROR;
}

void CoordinationServiceAgent::StopHeartbeat() {
  {
    absl::MutexLock l(shutdown_mu_);
    shutting_down_ = true;
  }
  heartbeat_thread_ = nullptr;
}

void CoordinationServiceAgent::StopErrorPolling() {
  // Cancel pending error polling RPC call.
  error_polling_cancellation_manager_->StartCancel();
}

void CoordinationServiceAgent::ResetCancellationManager() {
  error_polling_cancellation_manager_ =
      std::make_unique<tsl::CancellationManager>();
}

absl::Status CoordinationServiceAgent::Connect() {
  VLOG(3) << "Agent has started trying to Connect().";
  {
    absl::MutexLock l(state_mu_);
    if (state_ != TaskState::DISCONNECTED) {
      return MakeCoordinationError(FailedPrecondition(
          "Coordination service agent is not in DISCONNECTED state."));
    }
  }
  absl::Status connect_status = Unknown("Connection not attempted yet.");
  RegisterTaskRequest request;
  request.set_source_task_id(task_id_);
  request.set_incarnation(incarnation_id_.value());
  RegisterTaskResponse response;

  const absl::Time deadline = absl::Now() + config_.cluster_register_timeout +
                              config_.extra_error_propagation_time;
  int attempt = 0;
  std::default_random_engine generator;
  std::uniform_real_distribution<double> distribution(0.0, 1.0);

  do {
    ++attempt;
    tsl::CallOptions call_opts;
    call_opts.SetTimeout(absl::ToInt64Milliseconds(deadline - absl::Now()));
    absl::Notification n;
    leader_client_->RegisterTaskAsync(
        &call_opts, &request, &response, [&](const absl::Status& s) {
          if (s.ok()) {
            service_incarnation_ = response.service_incarnation();
            {
              absl::MutexLock l(state_mu_);
              state_ = TaskState::CONNECTED;
            }
          }
          connect_status = s;
          n.Notify();
        });
    n.WaitForNotification();

    if (!connect_status.ok()) {
      // Exponential backoff with jitter. Note we will retry for
      // `init_timeout` time in total; the `14` here corresponds to an ~16s
      // maximum interval between connection attempts.
      const int backoff = 1 << std::min(14, attempt);
      absl::Duration backoff_duration =
          absl::Milliseconds(backoff) * distribution(generator);
      LOG(INFO) << absl::Substitute(
          "Coordination service agent failed to register with the leader "
          "(attempt #$0, will try again after $1, deadline is $2, now is $3,"
          "total timeout is $4). Error status: $5",
          attempt, absl::FormatDuration(backoff_duration), deadline,
          absl::Now(), absl::FormatDuration(config_.cluster_register_timeout),
          connect_status.ToString());
      absl::SleepFor(backoff_duration);
    }
  } while (!connect_status.ok() && absl::Now() < deadline &&
           // Retries are attempted for:
           // 1. RPC errors.
           // 2. aborted duplicate task registration error - this means that
           // this task restarted and is trying to reconnect but the service
           // has not restarted yet.
           // 3. service has not been enabled - this could happen in the single
           // client scenario, where the server has been started but the service
           // cannot be used yet (nullptr). Presumably the service is in the
           // process of being enabled.
           (connect_status.GetPayload(CoordinationErrorPayloadKey()) ==
                std::nullopt ||
            absl::IsAborted(connect_status) ||
            absl::IsInternal(connect_status)));
  if (!connect_status.ok()) {
    SetError(connect_status);
    return connect_status;
  }

  LOG(INFO) << "Coordination agent has successfully connected.";
  heartbeat_thread_.reset(env_->StartThread(
      tsl::ThreadOptions(), kHeartbeatThread,
      std::bind_front(&CoordinationServiceAgent::StartSendingHeartbeats,
                      this)));
  if (config_.poll_for_error_from_service_at_startup) {
    StartPollingForError();
  }
  return absl::OkStatus();
}

void CoordinationServiceAgent::StartSendingHeartbeats() {
  HeartbeatRequest request;
  request.set_source_task_id(task_id_);
  request.set_incarnation(incarnation_id_.value());
  xla::coordination::Incarnations* incarnations =
      request.mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  HeartbeatResponse response;
  const absl::Duration heartbeat_interval = config_.heartbeat_timeout / 2;
  tsl::CallOptions call_opts;
  call_opts.SetTimeout(absl::ToInt64Milliseconds(heartbeat_interval));

  while (true) {
    // Send next heartbeat after an interval, or sooner if error polling was
    // interrupted and is waiting for a heartbeat to confirm that the service
    // is reachable.
    bool resume_error_polling = false;
    {
      absl::MutexLock l(shutdown_mu_);
      const absl::Time heartbeat_deadline = absl::Now() + heartbeat_interval;
      shutdown_mu_.AwaitWithDeadline(
          absl::Condition(this,
                          &CoordinationServiceAgent::ShouldSendHeartbeatNow),
          heartbeat_deadline);
      if (shutting_down_) {
        return;
      }
      if (error_polling_interrupted_) {
        // Bound the resume delay by `heartbeat_deadline` so short
        // `heartbeat_timeout` configs or late interruptions do not delay the
        // next heartbeat past `heartbeat_interval`.
        const absl::Time resume_deadline = std::min(
            heartbeat_deadline, absl::Now() + kErrorPollingResumeDelay);
        shutdown_mu_.AwaitWithDeadline(absl::Condition(&shutting_down_),
                                       resume_deadline);
        if (shutting_down_) {
          return;
        }
        error_polling_interrupted_ = false;
        resume_error_polling = true;
      }
    }

    absl::Status status;
    absl::Notification n;
    // Heartbeat RPC implementation automatically retries to tolerate
    // transient network failures.
    VLOG(10) << "HeartbeatRequest: " << request.DebugString();
    leader_client_->HeartbeatAsync(
        &call_opts, &request, &response, [&](const absl::Status& s) {
          if (GetServiceMismatchError(s).has_value()) {
            SetError(s);
          }

          status = s;
          n.Notify();
        });
    n.WaitForNotification();
    VLOG(10) << "HeartbeatResponse: " << status;
    if (!status.ok()) {
      // Ignore heartbeat errors and exit thread if shutting down. For
      // example, the agent may send a heartbeat right after Shutdown()
      // started, but before StopHeartbeat() and end of Shutdown(). This
      // results in an unexpected heartbeat error.
      // Waiting for a second allows us to identify if errors are due to
      // inflight heartbeats sent during shutdown and can be ignored.
      absl::SleepFor(absl::Seconds(1));
      {
        absl::MutexLock l(shutdown_mu_);

        if (shutting_down_) {
          return;
        }
      }
      SetError(status);
    } else if (response.service_incarnation() != service_incarnation_) {
      SetError(MakeCoordinationError(Aborted(
          "Leader incarnation ID mismatch: the coordination  leader "
          "(usually slice 0 task 0) has restarted. Check for earlier "
          "errors or any scheduler events (e.g. preemption, eviction) to "
          "debug further.")));
    } else if (resume_error_polling) {
      {
        absl::MutexLock l(shutdown_mu_);
        if (shutting_down_) {
          return;
        }
      }
      if (!IsError()) {
        LOG(INFO) << "Coordination service answered a heartbeat. Resuming "
                     "error polling.";
        StartPollingForError();
      }
    }
  }
}

bool CoordinationServiceAgent::ShouldSendHeartbeatNow() const {
  return shutting_down_ || error_polling_interrupted_;
}

void CoordinationServiceAgent::StartPollingForError() {
  LOG(INFO) << "Polling for error from coordination service. This is a "
               "long-running RPC that will return only if an error is "
               "encountered or cancelled (e.g. due to shutdown).";
  PollForErrorAsync([&](const absl::Status& status) {
    CHECK(!status.ok()) << "PollForError returned OK status. Should "
                           "always return an error.";
    if (absl::IsCancelled(status)) {
      LOG(INFO)
          << "Cancelling error polling because the service or the agent is "
             "shutting down.";
      // Return early and there is no need to set error.
      return;
    }
    if (IsRpcUnavailableError(status)) {
      // The polling RPC itself failed, for example because the connection to
      // the service was lost. The service did not report an error, so do not
      // fail the agent here. The heartbeat thread checks whether the service
      // is still reachable: if it is, polling resumes; if it is not, the
      // heartbeat fails and sets the error.
      LOG(WARNING) << "Error polling RPC failed. Polling will resume after "
                      "the next successful heartbeat. Status: "
                   << status;
      absl::MutexLock l(shutdown_mu_);
      error_polling_interrupted_ = true;
      return;
    }
    LOG(ERROR) << "Polled an error from coordination service (this can be "
                  "an error from this or another task).";
    SetError(status);
  });
}

void CoordinationServiceAgent::PollForErrorAsync(tsl::StatusCallback done) {
  auto call_opts = std::make_shared<tsl::CallOptions>();
  call_opts->SetTimeout(absl::ToInt64Milliseconds(absl::InfiniteDuration()));

  absl::Status agent_running_status =
      ValidateRunningAgent(/*allow_disconnected=*/true);
  if (!agent_running_status.ok()) {
    done(agent_running_status);
    return;
  }
  auto request = std::make_shared<PollForErrorRequest>();
  auto response = std::make_shared<PollForErrorResponse>();
  request->set_source_task_id(task_id_);
  xla::coordination::Incarnations* incarnations =
      request->mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "PollForErrorRequest: " << request->DebugString();

  const tsl::CancellationToken token =
      error_polling_cancellation_manager_->get_cancellation_token();
  const bool already_cancelled =
      !error_polling_cancellation_manager_->RegisterCallback(
          token, [call_opts]() { call_opts->StartCancel(); });
  if (already_cancelled) {
    done(Cancelled("PollForErrorAsync() was cancelled."));
    return;
  }

  leader_client_->PollForErrorAsync(
      call_opts.get(), request.get(), response.get(),
      [this, call_opts, request, response, done = std::move(done),
       &cm = error_polling_cancellation_manager_,
       token](const absl::Status& s) {
        // RPC call has completed (no longer needs to be cancelled if agent is
        // destroyed).
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }
        cm->TryDeregisterCallback(token);
        done(s);
      });
}

std::shared_ptr<tsl::CallOptions> CoordinationServiceAgent::WatchTasksAsync(
    std::optional<int64_t> version_number,
    std::function<void(absl::StatusOr<xla::coordination::WatchTasksResponse>)>
        callback) {
  auto request = std::make_shared<WatchTasksRequest>();
  auto response = std::make_shared<WatchTasksResponse>();
  auto call_opts = std::make_shared<tsl::CallOptions>();
  call_opts->SetTimeout(absl::ToInt64Milliseconds(absl::InfiniteDuration()));
  WatchTasksRequest* request_ptr = request.get();
  WatchTasksResponse* response_ptr = response.get();
  request->set_version_number(version_number.value_or(-1));
  xla::coordination::Incarnations* incarnations =
      request->mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());

  leader_client_->WatchTasksAsync(
      call_opts.get(), request_ptr, response_ptr,
      [this, call_opts, request = std::move(request),
       response = std::move(response),
       callback = std::move(callback)](const absl::Status& s) mutable {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }
        if (s.ok()) {
          callback(*std::move(response));
        } else {
          callback(s);
        }
      });
  return call_opts;
}

absl::StatusOr<xla::coordination::WatchTasksResponse>
CoordinationServiceAgent::WatchTasks(std::optional<int64_t> version_number) {
  absl::StatusOr<xla::coordination::WatchTasksResponse> response;
  absl::Notification done;
  WatchTasksAsync(version_number,
                  [&response, &done](
                      absl::StatusOr<xla::coordination::WatchTasksResponse> r) {
                    response = std::move(r);
                    done.Notify();
                  });
  done.WaitForNotification();
  return response;
}

absl::Status CoordinationServiceAgent::Shutdown() {
  absl::Status status = absl::OkStatus();
  bool is_connected = false;
  {
    absl::MutexLock l(state_mu_);
    is_connected = state_ == TaskState::CONNECTED;
  }
  // Disconnect agent from service.
  if (!config_.agent_destruction_without_shutdown && is_connected) {
    LOG(INFO) << "Coordination agent has initiated Shutdown().";
    ShutdownTaskRequest request;
    request.set_source_task_id(task_id_);
    xla::coordination::Incarnations* incarnations =
        request.mutable_incarnations();
    incarnations->set_task_incarnation(incarnation_id_.value());
    incarnations->set_service_incarnation(service_incarnation_.value());
    ShutdownTaskResponse response;
    tsl::CallOptions call_opts;
    const int64_t shutdown_timeout =
        absl::ToInt64Milliseconds(config_.shutdown_barrier_timeout +
                                  config_.extra_error_propagation_time);
    call_opts.SetTimeout(shutdown_timeout);

    absl::Notification n;
    leader_client_->ShutdownTaskAsync(
        &call_opts, &request, &response,
        [this, &status, &n](const absl::Status& s) {
          if (GetServiceMismatchError(s).has_value()) {
            SetError(s);
          }
          status = s;
          n.Notify();
        });
    n.WaitForNotification();
    if (status.ok()) {
      LOG(INFO) << "Coordination agent has successfully shut down.";
    } else {
      status = MakeCoordinationError(absl::Status(
          status.code(),
          absl::StrCat(
              "Failed to disconnect from coordination service with "
              "status: ",
              TrimCoordinationErrorMessage(status).ToString(),
              "Proceeding with agent shutdown anyway. This is usually caused "
              "by an "
              "earlier error during execution. Check the logs of (a) this "
              "task, "
              "(b) the leader (usually slice 0 task 0) and (c) the scheduler "
              "(e.g. "
              "preemption, eviction) for an earlier error to debug further.")));
      SetError(status);
    }
  }

  // Tear down agent.
  StopHeartbeat();
  StopErrorPolling();
  {
    absl::MutexLock l(state_mu_);
    if (status.ok() && state_ == TaskState::ERROR) {
      const std::string status_message = absl::StrCat(
          "Shutdown() was called while coordination agent is in error state, "
          "implying that distributed execution failed. Note: agent will "
          "still shutdown anyway. Agent status: %s",
          status_.ToString(),
          "\nThis is usually caused by an earlier error during execution. "
          "Check the logs of (a) this task, (b) the leader (usually slice 0 "
          "task 0) and (c) the scheduler (e.g. preemption, eviction) for an "
          "earlier error to debug further.");
      status = MakeCoordinationError(FailedPrecondition("%s", status_message));
      LOG(ERROR) << status_message;
    }
    state_ = TaskState::DISCONNECTED;
  }

  // Cancel all pending GetKeyValue() and WaitAtBarrier() RPC calls.
  cancellation_manager_.StartCancel();

  return status;
}

absl::StatusOr<std::string> CoordinationServiceAgent::GetKeyValue(
    absl::string_view key) {
  return GetKeyValue(key, /*timeout=*/absl::InfiniteDuration());
}

absl::StatusOr<std::string> CoordinationServiceAgent::GetKeyValue(
    absl::string_view key, absl::Duration timeout) {
  auto n = std::make_shared<absl::Notification>();
  auto result = std::make_shared<absl::StatusOr<std::string>>();
  GetKeyValueAsync(
      key, [n, result](const absl::StatusOr<std::string>& status_or_value) {
        *result = status_or_value;
        n->Notify();
      });
  bool call_completed_before_timeout =
      n->WaitForNotificationWithTimeout(timeout);
  if (!call_completed_before_timeout) {
    VLOG(3) << "GetKeyValue(" << key << ") timed out after " << timeout;
    return MakeCoordinationError(DeadlineExceeded(
        "GetKeyValue() timed out with key: %s and duration: %s", key,
        absl::FormatDuration(timeout)));
  }
  return *result;
}

std::shared_ptr<tsl::CallOptions> CoordinationServiceAgent::GetKeyValueAsync(
    absl::string_view key, StatusOrValueCallback done) {
  auto request = std::make_shared<GetKeyValueRequest>();
  request->set_key(key.data(), key.size());
  xla::coordination::Incarnations* incarnations =
      request->mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "GetKeyValueRequest: " << request->DebugString();
  auto response = std::make_shared<GetKeyValueResponse>();
  auto call_opts = std::make_shared<tsl::CallOptions>();
  call_opts->SetTimeout(absl::ToInt64Milliseconds(absl::InfiniteDuration()));

  const tsl::CancellationToken token =
      cancellation_manager_.get_cancellation_token();
  const bool already_cancelled = !cancellation_manager_.RegisterCallback(
      token, [call_opts]() { call_opts->StartCancel(); });
  if (already_cancelled) {
    done(Cancelled("GetKeyValueAsync() was cancelled."));
    return call_opts;
  }
  leader_client_->GetKeyValueAsync(
      call_opts.get(), request.get(), response.get(),
      [this, call_opts, request, response, done = std::move(done),
       &cm = cancellation_manager_, token](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        // RPC call has completed (no longer needs to be cancelled if agent is
        // destroyed).
        cm.TryDeregisterCallback(token);

        // Retrieve server response.
        if (!s.ok()) {
          done(s);
          VLOG(3) << "GetKeyValueResponse: " << s;
        } else {
          done(response->kv().value());
          VLOG(3) << "GetKeyValueResponse: " << response->DebugString();
        }
      });
  return call_opts;
}

absl::StatusOr<std::string> CoordinationServiceAgent::TryGetKeyValue(
    absl::string_view key) {
  absl::Notification n;
  absl::StatusOr<std::string> result;
  TryGetKeyValueRequest request;
  request.set_key(key.data(), key.size());
  xla::coordination::Incarnations* incarnations =
      request.mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "TryGetKeyValueRequest: " << request.DebugString();
  TryGetKeyValueResponse response;
  leader_client_->TryGetKeyValueAsync(
      &request, &response, [&](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        if (s.ok()) {
          result = response.kv().value();
          VLOG(3) << "TryGetKeyValueResponse: " << result.value();
        } else {
          result = s;
          VLOG(3) << "TryGetKeyValueResponse: " << s;
        }
        n.Notify();
      });
  n.WaitForNotification();

  return result;
}

absl::StatusOr<int64_t> CoordinationServiceAgent::IncrementKeyValue(
    absl::string_view key, int64_t increment) {
  absl::Notification n;
  absl::StatusOr<int64_t> result;
  IncrementKeyValueRequest request;
  request.set_key(key.data(), key.size());
  request.set_increment(increment);
  xla::coordination::Incarnations* incarnations =
      request.mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "IncrementKeyValueRequest: " << request.DebugString();
  IncrementKeyValueResponse response;
  leader_client_->IncrementKeyValueAsync(
      &request, &response, [&](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        if (s.ok()) {
          int64_t result_value;
          if (!absl::SimpleAtoi(response.kv().value(), &result_value)) {
            result =
                Internal("Failed to parse increment key value: %s for key: %s",
                         response.kv().value(), key);
          } else {
            result = result_value;
            VLOG(3) << "IncrementKeyValueResponse: " << result.value();
          }
        } else {
          result = s;
          VLOG(3) << "IncrementKeyValueResponse: " << s;
        }
        n.Notify();
      });
  n.WaitForNotification();
  return result;
}

absl::StatusOr<std::vector<KeyValueEntry>>
CoordinationServiceAgent::GetKeyValueDir(absl::string_view key) {
  absl::Notification n;
  absl::StatusOr<std::vector<KeyValueEntry>> result;
  GetKeyValueDirAsync(
      key, [&n, &result](
               absl::StatusOr<std::vector<KeyValueEntry>> status_or_value) {
        result = std::move(status_or_value);
        n.Notify();
      });

  n.WaitForNotification();
  return result;
}

void CoordinationServiceAgent::GetKeyValueDirAsync(
    absl::string_view key, StatusOrValueDirCallback done) {
  auto request = std::make_shared<GetKeyValueDirRequest>();
  request->set_directory_key(key.data(), key.size());
  xla::coordination::Incarnations* incarnations =
      request->mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "GetKeyValueDirRequest: " << request->DebugString();
  auto response = std::make_shared<GetKeyValueDirResponse>();
  leader_client_->GetKeyValueDirAsync(
      request.get(), response.get(),
      [this, request, response, done = std::move(done)](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        if (!s.ok()) {
          done(s);
          VLOG(3) << "GetKeyValueDirResponse: " << s;
        } else {
          VLOG(3) << "GetKeyValueDirResponse: " << response->DebugString();
          std::vector<KeyValueEntry> kv_in_directory = {
              std::make_move_iterator(response->kv().begin()),
              std::make_move_iterator(response->kv().end())};
          done(kv_in_directory);
        }
      });
}

absl::Status CoordinationServiceAgent::InsertKeyValue(absl::string_view key,
                                                      absl::string_view value) {
  return InsertKeyValue(key, value, /*allow_overwrite=*/false);
}

absl::Status CoordinationServiceAgent::InsertKeyValue(absl::string_view key,
                                                      absl::string_view value,
                                                      bool allow_overwrite) {
  InsertKeyValueRequest request;
  request.mutable_kv()->set_key(key.data(), key.size());
  request.mutable_kv()->set_value(value.data(), value.size());
  request.set_allow_overwrite(allow_overwrite);
  xla::coordination::Incarnations* incarnations =
      request.mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "InsertKeyValueRequest: " << request.DebugString();
  InsertKeyValueResponse response;

  absl::Status status;
  absl::Notification n;
  leader_client_->InsertKeyValueAsync(
      &request, &response, [&](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        status = s;
        n.Notify();
      });
  n.WaitForNotification();
  VLOG(3) << "InsertKeyValueResponse: " << status;
  return status;
}

absl::Status CoordinationServiceAgent::DeleteKeyValue(absl::string_view key) {
  DeleteKeyValueRequest request;
  request.set_key(key.data(), key.size());
  request.set_is_directory(true);
  xla::coordination::Incarnations* incarnations =
      request.mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "DeleteKeyValueRequest: " << request.DebugString();
  DeleteKeyValueResponse response;

  absl::Status status;
  absl::Notification n;
  leader_client_->DeleteKeyValueAsync(
      &request, &response, [&](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        status = s;
        n.Notify();
      });
  n.WaitForNotification();
  VLOG(3) << "DeleteKeyValueResponse " << status;
  return status;
}

absl::Status CoordinationServiceAgent::UpdateKeyValue(absl::string_view key,
                                                      absl::string_view value) {
  return MakeCoordinationError(Unimplemented(
      "CoordinationServiceAgent::UpdateKeyValue is not implemented."));
}

absl::Status CoordinationServiceAgent::StartWatchKey(
    absl::string_view key,
    CoordinationServiceAgent::ChangedKeyValuesCallback on_change) {
  return MakeCoordinationError(Unimplemented(
      "CoordinationServiceAgent::StartWatchKey is not implemented."));
}

absl::Status CoordinationServiceAgent::StopWatchKey(absl::string_view key) {
  return MakeCoordinationError(Unimplemented(
      "CoordinationServiceAgent::StopWatchKey is not implemented."));
}

void CoordinationServiceAgent::SetError(const absl::Status& error) {
  CHECK(!error.ok());
  absl::MutexLock l(state_mu_);
  if (state_ == TaskState::ERROR) {
    return;
  }
  absl::Status trimmed_error = TrimCoordinationErrorMessage(error);

  state_ = TaskState::ERROR;
  status_ = trimmed_error;
  error_fn_(trimmed_error);
}

absl::Status CoordinationServiceAgent::ActivateWatch(
    absl::string_view key, const std::map<std::string, std::string>& kvs) {
  return MakeCoordinationError(Unimplemented(
      "CoordinationServiceAgent::ActivateWatch is not implemented."));
}

absl::Status CoordinationServiceAgent::WaitAtBarrier(
    absl::string_view barrier_id, absl::Duration timeout,
    const std::vector<CoordinationService::TaskId>& tasks) {
  absl::Status status;
  absl::Notification n;
  WaitAtBarrierAsync(barrier_id, timeout, tasks, [&](const absl::Status& s) {
    status = s;
    n.Notify();
  });
  n.WaitForNotification();
  return status;
}

void CoordinationServiceAgent::WaitAtBarrierAsync(
    absl::string_view barrier_id, absl::Duration timeout,
    const std::vector<CoordinationService::TaskId>& tasks,
    tsl::StatusCallback done) {
  absl::Status agent_running_status =
      ValidateRunningAgent(/*allow_disconnected=*/true);
  if (!agent_running_status.ok()) {
    done(agent_running_status);
    return;
  }
  auto request = std::make_shared<BarrierRequest>();
  auto response = std::make_shared<BarrierResponse>();
  {
    absl::MutexLock l(state_mu_);

    // Prevent multiple concurrent invocations with the same id.
    // This usually indicates a bug in the user code. They should wait till the
    // previous call completes before starting a new one.
    if (ongoing_barriers_.contains(barrier_id)) {
      done(MakeCoordinationError(
          FailedPrecondition("Barrier %s is already ongoing.", barrier_id)));
      return;
    }
    ongoing_barriers_.insert(std::string(barrier_id));

    request->set_barrier_id(std::string(barrier_id));
    request->set_barrier_timeout_in_ms(timeout / absl::Milliseconds(1));
    request->set_source_task_id(task_id_);
    for (const CoordinationService::TaskId task : tasks) {
      request->add_task_ids(task);
    }

    // Counter is incremented for each unique id's WaitAtBarrier() call.
    // Design note: we need agent-side state to fail attempts by restarted tasks
    // using the same barrier id (but not the same barrier).
    // Consider adding the counter to the barrier response.
    if (!barrier_counter_.contains(barrier_id)) {
      barrier_counter_[barrier_id] = -1;
    }
    request->set_counter(barrier_counter_[barrier_id] + 1);
    xla::coordination::Incarnations* incarnations =
        request->mutable_incarnations();
    incarnations->set_task_incarnation(incarnation_id_.value());
    incarnations->set_service_incarnation(service_incarnation_.value());
    VLOG(3) << "WaitAtBarrierRequest: " << request->DebugString();
  }

  auto call_opts = std::make_shared<tsl::CallOptions>();
  call_opts->SetTimeout(absl::ToInt64Milliseconds(absl::InfiniteDuration()));

  const tsl::CancellationToken token =
      cancellation_manager_.get_cancellation_token();
  const bool already_cancelled = !cancellation_manager_.RegisterCallback(
      token, [call_opts]() { call_opts->StartCancel(); });
  if (already_cancelled) {
    done(Cancelled("WaitAtBarrierAsync() was cancelled."));
    return;
  }

  leader_client_->BarrierAsync(
      call_opts.get(), request.get(), response.get(),
      [call_opts, request, response, done = std::move(done), barrier_id, this,
       &cm = cancellation_manager_, token](const absl::Status& s) mutable {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        absl::MutexLock l(state_mu_);
        // Allow the same barrier id to be invoked after this counter's
        // completion.
        ongoing_barriers_.erase(barrier_id);
        // Track completed/errored barrier counters.
        if (s.ok()) {
          // This would correspond to the request counter.
          barrier_counter_[barrier_id] = response->counter();
        } else if (s.GetPayload(BarrierErrorPayloadKey()).has_value()) {
          // Note that response is discarded if an error is returned, so we need
          // to parse from the error message.
          barrier_counter_[barrier_id] = GetBarrierCounterFromError(s);
        }
        // RPC call has completed (no longer needs to be cancelled if agent is
        // destroyed).
        cm.TryDeregisterCallback(token);
        auto status = TrimCoordinationErrorMessage(s);
        done(status);
        VLOG(3) << "WaitAtBarrierResponse: " << status;
      });
}

absl::Status CoordinationServiceAgent::CancelBarrier(
    absl::string_view barrier_id) {
  absl::Status status;
  absl::Notification n;
  CancelBarrierAsync(barrier_id, [&](const absl::Status& s) {
    status = s;
    n.Notify();
  });
  n.WaitForNotification();
  return status;
}

void CoordinationServiceAgent::CancelBarrierAsync(absl::string_view barrier_id,
                                                  tsl::StatusCallback done) {
  absl::Status agent_running_status =
      ValidateRunningAgent(/*allow_disconnected=*/true);
  if (!agent_running_status.ok()) {
    done(agent_running_status);
    return;
  }
  absl::MutexLock l(state_mu_);
  if (!barrier_counter_.contains(barrier_id)) {
    done(MakeCoordinationError(FailedPrecondition(
        "Tried to cancel non-existent barrier %s.", barrier_id)));
    return;
  }
  if (!ongoing_barriers_.contains(barrier_id)) {
    done(MakeCoordinationError(FailedPrecondition(
        "Tried to cancel barrier %s that is not ongoing.", barrier_id)));
    return;
  }

  auto request = std::make_shared<CancelBarrierRequest>();
  auto response = std::make_shared<CancelBarrierResponse>();
  request->set_barrier_id(std::string(barrier_id));
  request->set_source_task_id(task_id_);
  xla::coordination::Incarnations* incarnations =
      request->mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(3) << "CancelBarrierRequest: " << request->DebugString();
  leader_client_->CancelBarrierAsync(
      request.get(), response.get(),
      [this, request, response, done = std::move(done)](const absl::Status& s) {
        if (GetServiceMismatchError(s).has_value()) {
          SetError(s);
        }

        // Note: barrier state will be cleaned up the original barrier RPC.
        done(s);
        VLOG(3) << "CancelBarrierResponse: " << s;
      });
}

absl::StatusOr<std::vector<CoordinationServiceAgent::AliveTask>>
CoordinationServiceAgent::GetAliveTasks(
    const std::vector<CoordinationService::TaskId>& tasks) {
  // Validate the agent.
  if (absl::Status s = ValidateRunningAgent(/*allow_disconnected=*/true);
      !s.ok()) {
    return s;
  }

  // Form the request and response.
  auto request = std::make_shared<GetAliveTasksRequest>();
  auto response = std::make_shared<GetAliveTasksResponse>();
  request->set_requesting_task_id(task_id_);
  xla::coordination::Incarnations* incarnations =
      request->mutable_incarnations();
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  for (const CoordinationService::TaskId task : tasks) {
    request->add_task_ids(task);
  }

  // Issue the request and wait for it to finish.
  absl::Status status;
  absl::Notification n;
  auto done = [this, &status, &n](const absl::Status& s) {
    if (GetServiceMismatchError(s).has_value()) {
      SetError(s);
    }
    status = s;
    n.Notify();
  };
  leader_client_->GetAliveTasksAsync(request.get(), response.get(), done);
  n.WaitForNotification();
  if (!status.ok()) {
    return status;
  }

  // Parse the response.
  absl::MutexLock lock(incarnations_mu_);
  incarnations_.clear();
  std::vector<AliveTask> alive_tasks;
  for (int i = 0; i < response->alive_task_ids_size(); ++i) {
    int task_id = response->alive_task_ids(i);
    IncarnationId incarnation_id(response->incarnations(i));

    alive_tasks.push_back(AliveTask{task_id, incarnation_id});
    incarnations_[task_id] = incarnation_id;
  }
  return alive_tasks;
}

// Returns an error if agent is not running.
absl::Status CoordinationServiceAgent::ValidateRunningAgent(
    bool allow_disconnected) {
  absl::MutexLock l(state_mu_);
  switch (state_) {
    case xla::coordination::TaskState::CONNECTED:
      return absl::OkStatus();

    case xla::coordination::TaskState::UNINITIALIZED:
      return MakeCoordinationError(FailedPrecondition(
          "Agent must be in CONNECTED state. It is currently UNINITIALIZED."));

    case xla::coordination::TaskState::DISCONNECTED:
      if (allow_disconnected) {
        return absl::OkStatus();
      }
      return MakeCoordinationError(FailedPrecondition(
          "Agent must be in CONNECTED state. It is currently DISCONNECTED."));

    case xla::coordination::TaskState::ERROR:
      return MakeCoordinationError(FailedPrecondition(
          "Agent must be in CONNECTED state. It is currently in ERROR."));

    default:
      return MakeCoordinationError(FailedPrecondition(
          "Agent is not in CONNECTED state. Current state: %v", state_));
  }
}

absl::StatusOr<tsl::Env*> CoordinationServiceAgent::GetEnv() {
  if (env_ == nullptr) {
    return MakeCoordinationError(
        FailedPrecondition("Coordination service agent was not "
                           "initialized with a valid tsl::Env* object."));
  }
  return env_;
}

absl::Status CoordinationServiceAgent::ReportError(const absl::Status& error) {
  {
    absl::MutexLock l(state_mu_);
    if (state_ == xla::coordination::TaskState::UNINITIALIZED) {
      return MakeCoordinationError(FailedPrecondition(
          "Coordination service agent must be initialized first before "
          "reporting error."));
    }
    if (state_ == xla::coordination::TaskState::ERROR) {
      return MakeCoordinationError(FailedPrecondition(
          "Coordination service agent is already in error state."));
    }
  }
  SetError(MakeCoordinationError(error, task_id_, /*is_reported_error=*/true));
  VLOG(5) << "Reporting error to coordination service: " << error;

  ReportErrorToServiceRequest request;
  request.set_error_code(error.raw_code());
  request.set_error_message(std::string(error.message()));
  request.set_source_task_id(task_id_);
  xla::coordination::Incarnations* incarnations =
      request.mutable_incarnations();
  incarnations->set_task_id(task_id_);
  incarnations->set_task_incarnation(incarnation_id_.value());
  incarnations->set_service_incarnation(service_incarnation_.value());
  VLOG(5) << "ReportErrorToServiceRequest: " << request.DebugString();
  ReportErrorToServiceResponse response;

  absl::Notification n;
  leader_client_->ReportErrorToServiceAsync(
      &request, &response, [&](const absl::Status& s) {
        VLOG(5) << "ReportErrorToServiceResponse: " << s;
        if (!s.ok()) {
          LOG(ERROR)
              << "Encountered another error when reporting error to "
                 "coordination service: "
              << s
              << "\nThis is usually caused by an earlier error during "
                 "execution. Check the logs of (a) this task, (b) the "
                 "leader (usually slice 0 task 0) and (c) the scheduler "
                 "(e.g. preemption, eviction) for an earlier error to debug "
                 "further.";
        }
        n.Notify();
      });
  n.WaitForNotification();
  return absl::OkStatus();
}

}  // namespace xla
