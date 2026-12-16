/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_CORE_COLLECTIVES_COMMUNICATOR_H_
#define XLA_CORE_COLLECTIVES_COMMUNICATOR_H_

#include <array>
#include <cstddef>
#include <optional>
#include <ostream>
#include <string>

#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/future.h"
#include "xla/stream_executor/device_address.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Collective communicator defines the set of communicating XLA processes.
//
// Returned async value signals that the communicator has successfully
// launched the operation on the underlying executor.
// Completion of the operation depends on the backend implementation. i.e. on
// GPU the async value becomes available when the operation is scheduled on the
// device stream, and on CPU it becomes available when the operation is
// completed.
class Communicator {
 public:
  virtual ~Communicator() = default;

  // An executor is an abstraction for the underlying resource where collective
  // operations are executed. For example on GPU backend it could be a device
  // stream, and on CPU backend it could be a thread pool.
  class Executor {
   public:
    virtual ~Executor() = default;
  };

  // Backend-specific descriptor used to identify a signal. It must outlive any
  // operation that uses it; communicators do not take ownership.
  class SignalDesc {
   public:
    virtual ~SignalDesc() = default;
  };

  // Describes a counted wait for signals from a peer. `signal_desc` is not
  // owned and must remain valid until the Future returned by WaitSignals
  // becomes ready.
  struct PeerWaitDesc {
    RankId peer;
    int op_cnt;
    const SignalDesc& signal_desc;
  };

  // Register `buffer_range` once for efficient collective operations (i.e. on
  // NCCL backend it registers the buffer for zero-copy collective operations).
  //

  // Abort any uncompleted operations and destroys the underlying communicator
  // object. It is undefined behavior to use the communicator after calling
  // this method.
  virtual absl::Status Abort() {
    return Unimplemented("Aborting communicator is not implemented");
  }

  // Checks the health of the communicator. It might return an error from the
  // previously launched asynchronous collective operations, and it does not
  // have to wait for the completion of scheduled operations.
  virtual absl::Status HealthCheck() const { return absl::OkStatus(); }

  // This is a barrier operation that blocks all participating
  // ranks from proceeding.
  virtual absl::Status Barrier(const Executor& executor) {
    return Unimplemented("Barrier is not implemented");
  }

  // Reduce buffers of length `count` in `send_buff` using `reduction_kind`
  // reduction and leaves identical copies of the result on each `recv_buff`.
  virtual Future<> AllReduce(stream_executor::DeviceAddressBase send_buffer,
                             stream_executor::DeviceAddressBase recv_buffer,
                             PrimitiveType dtype, size_t count,
                             ReductionKind reduction_kind,
                             const Executor& executor) = 0;

  struct AllReduceBuffer {
    se::DeviceAddressBase send_buffer;
    se::DeviceAddressBase recv_buffer;
    size_t count;
  };

  // Elementwise reductions of independent buffers sharing dtype, with identical
  // counts and ordering on every rank. Implementations may coalesce buffers.
  // Descriptors are consumed before returning; the underlying storage has the
  // same lifetime requirements as AllReduce.
  virtual Future<> AllReduceMany(absl::Span<const AllReduceBuffer> buffers,
                                 PrimitiveType dtype,
                                 ReductionKind reduction_kind,
                                 const Executor& executor) {
    absl::InlinedVector<Future<>, 4> futures;
    futures.reserve(buffers.size());
    for (const AllReduceBuffer& buffer : buffers) {
      futures.push_back(AllReduce(buffer.send_buffer, buffer.recv_buffer, dtype,
                                  buffer.count, reduction_kind, executor));
    }
    return JoinFutures(futures);
  }

  // Copy data in `send_buff` from the root device to the `recv_buff` on
  // all other devices.
  virtual Future<> Broadcast(se::DeviceAddressBase send_buffer,
                             se::DeviceAddressBase recv_buffer,
                             PrimitiveType dtype, size_t count, RankId root,
                             const Executor& executor) = 0;

  // Reduce data in `send_buffer` from all devices using the `reduction_kind`
  // operation and leave the reduced result scattered over the devices so that
  // the `recv_buffer` on rank `i` will contain the i-th block of `count`
  // elements. `send_buffer` contains `count * num_ranks` elements and
  // `recv_buffer` contains `count` elements.
  virtual Future<> ReduceScatter(se::DeviceAddressBase send_buffer,
                                 se::DeviceAddressBase recv_buffer,
                                 PrimitiveType dtype, size_t count,
                                 ReductionKind reduction_kind,
                                 const Executor& executor) = 0;

  // Gather `count` values from all devices into `recv_buffer`, receiving data
  // from rank `i` at offset `i * sendcount`.
  virtual Future<> AllGather(se::DeviceAddressBase send_buffer,
                             se::DeviceAddressBase recv_buffer,
                             PrimitiveType dtype, size_t count,
                             const Executor& executor) = 0;

  struct AllGatherBuffer {
    se::DeviceAddressBase send_buffer;
    se::DeviceAddressBase recv_buffer;
    PrimitiveType dtype;
    size_t count;
  };

  // Independent buffers in identical order on all ranks. Descriptors are
  // consumed before returning; buffers remain live until completion.
  virtual Future<> AllGatherMany(absl::Span<const AllGatherBuffer> buffers,
                                 const Executor& executor) {
    absl::InlinedVector<Future<>, 4> futures;
    futures.reserve(buffers.size());
    for (const auto& buffer : buffers) {
      futures.push_back(AllGather(buffer.send_buffer, buffer.recv_buffer,
                                  buffer.dtype, buffer.count, executor));
    }
    return JoinFutures(futures);
  }

  // Sends data from `send_buffer` to `target_ranks` and receives data from
  // `source_rank` into `recv_buffer`. If `source_rank` is not specified, the
  // output is filled with zeros.
  virtual Future<> CollectivePermute(se::DeviceAddressBase send_buffer,
                                     se::DeviceAddressBase recv_buffer,
                                     PrimitiveType dtype, size_t count,
                                     std::optional<RankId> source_rank,
                                     absl::Span<const RankId> target_ranks,
                                     const Executor& executor) = 0;

  // Sends `count` values from `send_buffers` to other ranks and receives data
  // from other ranks into `recv_buffers`.
  virtual Future<> AllToAll(
      absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers,
      absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers,
      PrimitiveType dtype, size_t count, const Executor& executor) = 0;

  // Send data from `send_buff` to rank `peer`.
  virtual Future<> Send(se::DeviceAddressBase send_buffer, PrimitiveType dtype,
                        size_t count, RankId peer,
                        const Executor& executor) = 0;

  // Receive data from rank `peer` into `recv_buff`.
  virtual Future<> Recv(se::DeviceAddressBase recv_buffer, PrimitiveType dtype,
                        size_t count, RankId peer,
                        const Executor& executor) = 0;

  // Send data from `send_buff` to rank `recv_buff` (one-way send).
  virtual Future<> Send(se::DeviceAddressBase recv_buffer,
                        se::DeviceAddressBase send_buffer, PrimitiveType dtype,
                        size_t count, RankId peer, const Executor& executor) {
    return Unimplemented("One-way send is not implemented");
  }

  // Receive data from rank `peer` into `recv_buff` (one-way recv).
  virtual Future<> Recv(se::DeviceAddressBase recv_buffer,
                        se::DeviceAddressBase send_buffer, PrimitiveType dtype,
                        size_t count, RankId peer, const Executor& executor) {
    return Unimplemented("One-way recv is not implemented");
  }

  // One-sided write: copies data from send_buffer to the peer's symmetric
  // memory at recv_buffer + offset (count bytes). Used for RMA patterns such as
  // ragged all-to-all. Does not send signal metadata; use Signal for that.
  virtual Future<> Put(se::DeviceAddressBase send_buffer,
                       SymmetricMemory* recv_buffer, size_t offset,
                       size_t count, RankId peer, const Executor& executor) {
    return Unimplemented("Put is not implemented");
  }

  // Sends a signal to peer without transferring data. Can be used as a barrier
  // or to notify peer that prior Puts (and Signals) to the same descriptor have
  // completed. signal_desc carries backend-specific signal identity (e.g.
  // sigIdx, ctx).
  virtual Future<> Signal(RankId peer, const SignalDesc& signal_desc,
                          const Executor& executor) {
    return Unimplemented("Signal is not implemented");
  }

  // Enqueues a counted wait that blocks subsequent work on the executor until
  // this rank has received op_cnt signals from peer that match signal_desc
  // (e.g. same sigIdx/ctx). Used to synchronize after Put/Signal; the backend
  // uses signal_desc to match which signals to wait for.
  // `signal_desc` must remain valid until the returned Future becomes ready.
  virtual Future<> WaitSignal(RankId peer, int op_cnt,
                              const SignalDesc& signal_desc,
                              const Executor& executor) {
    return Unimplemented("WaitSignal is not implemented");
  }

  // Enqueues counted waits that block subsequent work on the executor until
  // every wait in `peer_wait_descs` has received the requested number of
  // matching signals. The descriptor array is consumed before this method
  // returns; the SignalDesc objects it references must remain valid until the
  // returned Future becomes ready.
  virtual Future<> WaitSignals(absl::Span<const PeerWaitDesc> peer_wait_descs,
                               const Executor& executor) {
    return Unimplemented("WaitSignals is not implemented");
  }

  // Returns the number of ranks in the communicator.
  virtual absl::StatusOr<size_t> NumRanks() const = 0;

  // Returns the current rank number in the communicator.
  virtual absl::StatusOr<size_t> CurrentRank() {
    return Unimplemented("CurrentRank is not implemented");
  }

  // Returns a human-readable description of the communicator.
  virtual std::string ToString() const = 0;

  // Guarantees completion of all operations on symmetric data objects which
  // makes the updates visible to all other PEs.
  virtual absl::Status Quiet(const Executor& executor) {
    return Unimplemented("Quiet is not implemented");
  }

  // Guarantees ordering of delivery of all previous operations on symmetric
  // data objects.
  virtual absl::Status Fence() {
    return Unimplemented("Fence is not implemented");
  }
};

inline std::ostream& operator<<(std::ostream& os, const Communicator& comm) {
  return os << comm.ToString();
}

}  // namespace xla

#endif  // XLA_CORE_COLLECTIVES_COMMUNICATOR_H_
