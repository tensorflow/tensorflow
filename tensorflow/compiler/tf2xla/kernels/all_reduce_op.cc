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

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "tensorflow/compiler/tf2xla/xla_context.h"
#include "tensorflow/compiler/tf2xla/xla_helpers.h"
#include "tensorflow/compiler/tf2xla/xla_op_kernel.h"
#include "tensorflow/compiler/tf2xla/xla_op_registry.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/literal.h"
#include "xla/xla_data.pb.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.pb.h"

namespace tensorflow {

class CollectiveReduceV2Op : public XlaOpKernel {
 public:
  explicit CollectiveReduceV2Op(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("T", &dtype_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("merge_op", &merge_op_name_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("final_op", &final_op_name_));
    OP_REQUIRES_OK(ctx,
                   ctx->GetAttr("communication_hint", &communication_hint_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    int64_t group_key, group_size;
    OP_REQUIRES_OK(ctx, ctx->ConstantInputAsIntScalar("group_key", &group_key));
    OP_REQUIRES_OK(ctx,
                   ctx->ConstantInputAsIntScalar("group_size", &group_size));
    OP_REQUIRES(ctx,
                communication_hint_ == "nccl" || communication_hint_ == "auto",
                absl::InvalidArgumentError(absl::StrCat(
                    "Only compiling NCCL/auto collective is supported, got: ",
                    communication_hint_)));

    // Store all traversed collective configurations, and generate channel_id
    // for the collective.
    absl::StatusOr<int64_t> channel_id =
        ctx->xla_context()->RecordCollectiveInfo(group_key, group_size);
    OP_REQUIRES_OK(ctx, channel_id.status());

    DataType dtype = XlaHelpers::SumAccumulationType(ctx->input_type(0));
    OP_REQUIRES(ctx, merge_op_name_ == "Add" || merge_op_name_ == "Mul",
                absl::InvalidArgumentError(
                    absl::StrCat("Only Add and Mul reduction supported "
                                 "for tf2xla all-reduce lowering, got: ",
                                 merge_op_name_)));
    const xla::XlaComputation* reducer = [&] {
      if (merge_op_name_ == "Add") {
        return ctx->GetOrCreateAdd(dtype);
      }
      CHECK_EQ(merge_op_name_, "Mul");
      return ctx->GetOrCreateMul(dtype);
    }();

    OP_REQUIRES(ctx, final_op_name_ == "Id",
                absl::InvalidArgumentError(
                    "Only 'Id' is supported as a final operation "
                    "for all-reduce tf2xla lowering"));
    VLOG(2) << "Emitting xla::AllReduce on channel " << *channel_id
            << " for Op " << ctx->op_kernel().name()
            << " group_size=" << group_size << " group_key=" << group_key;
    xla::ChannelHandle channel_handle;
    channel_handle.set_type(xla::ChannelHandle::DEVICE_TO_DEVICE);
    channel_handle.set_handle(*channel_id);
    std::vector<xla::ReplicaGroup> replica_groups(1);
    for (int64_t i = 0; i < group_size; i++) {
      replica_groups[0].add_replica_ids(i);
    }
    ctx->SetOutput(0, xla::AllReduce(ctx->Input(0), *reducer, replica_groups,
                                     channel_handle));
  }

 private:
  DataType dtype_ = DT_INVALID;
  std::string merge_op_name_;
  std::string final_op_name_;
  std::string communication_hint_;

  CollectiveReduceV2Op(const CollectiveReduceV2Op&) = delete;
  void operator=(const CollectiveReduceV2Op&) = delete;
};

REGISTER_XLA_OP(Name("CollectiveReduceV2")
                    .CompileTimeConstantInput("group_key")
                    .CompileTimeConstantInput("group_size"),
                CollectiveReduceV2Op);

namespace {

absl::Status ParseReplicaGroups(XlaOpKernelContext* ctx,
                                std::vector<xla::ReplicaGroup>* replica_groups,
                                int64_t* group_width, int64_t* total_replicas) {
  xla::Literal group_assignment;
  auto status =
      ctx->ConstantInputAsInt64Literal("group_assignment", &group_assignment);
  if (!status.ok()) {
    return status;
  }
  if (group_assignment.shape().dimensions_size() != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("group_assignment must have rank 2, got rank ",
                     group_assignment.shape().dimensions_size()));
  }
  const int64_t num_groups = group_assignment.shape().dimensions(0);
  const int64_t width = group_assignment.shape().dimensions(1);
  replica_groups->clear();
  replica_groups->resize(num_groups);
  for (int64_t g = 0; g < num_groups; ++g) {
    for (int64_t r = 0; r < width; ++r) {
      (*replica_groups)[g].add_replica_ids(
          group_assignment.Get<int64_t>({g, r}));
    }
  }
  *group_width = width;
  *total_replicas = num_groups * width;
  return absl::OkStatus();
}

const xla::XlaComputation* GetCollectiveReducer(XlaOpKernelContext* ctx,
                                                DataType dtype,
                                                absl::string_view reduce_op) {
  if (reduce_op == "Add" || reduce_op == "Mean") {
    return ctx->GetOrCreateAdd(dtype);
  }
  if (reduce_op == "Mul") {
    return ctx->GetOrCreateMul(dtype);
  }
  if (reduce_op == "Min") {
    return ctx->GetOrCreateMin(dtype);
  }
  if (reduce_op == "Max") {
    return ctx->GetOrCreateMax(dtype);
  }
  return nullptr;
}

class CollectiveAssignGroupV2Op : public XlaOpKernel {
 public:
  explicit CollectiveAssignGroupV2Op(OpKernelConstruction* ctx)
      : XlaOpKernel(ctx) {}

  void Compile(XlaOpKernelContext* ctx) override {
    std::vector<xla::ReplicaGroup> replica_groups;
    int64_t group_width = 0;
    int64_t total_replicas = 0;
    OP_REQUIRES_OK(ctx, ParseReplicaGroups(ctx, &replica_groups, &group_width,
                                           &total_replicas));
    OP_REQUIRES(ctx, total_replicas <= std::numeric_limits<int32_t>::max(),
                absl::InvalidArgumentError(absl::StrCat(
                    "Replica count exceeds int32 range: ", total_replicas)));

    Tensor size_tensor(DT_INT32, TensorShape({}));
    size_tensor.scalar<int32_t>()() = static_cast<int32_t>(total_replicas);
    Tensor key_tensor(DT_INT32, TensorShape({}));
    key_tensor.scalar<int32_t>()() = 0;
    ctx->SetConstantOutput(0, size_tensor);
    ctx->SetConstantOutput(1, key_tensor);
  }
};

class XlaReduceScatterOp : public XlaOpKernel {
 public:
  explicit XlaReduceScatterOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("reduce_op", &reduce_op_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    std::vector<xla::ReplicaGroup> replica_groups;
    int64_t group_width = 0;
    int64_t total_replicas = 0;
    OP_REQUIRES_OK(ctx, ParseReplicaGroups(ctx, &replica_groups, &group_width,
                                           &total_replicas));

    int64_t scatter_dimension = 0;
    OP_REQUIRES_OK(ctx, ctx->ConstantInputAsIntScalar("scatter_dimension",
                                                      &scatter_dimension));

    const DataType dtype = ctx->input_type(0);
    const xla::XlaComputation* reducer =
        GetCollectiveReducer(ctx, dtype, reduce_op_);
    OP_REQUIRES(ctx, reducer != nullptr,
                absl::InvalidArgumentError(
                    absl::StrCat("Invalid reduce_op: ", reduce_op_)));
    OP_REQUIRES(ctx, group_width > 0 || reduce_op_ != "Mean",
                absl::InvalidArgumentError(
                    "Mean reduce_op requires non-empty replica_groups"));

    xla::XlaOp reduced =
        xla::ReduceScatter(ctx->Input("input"), *reducer, scatter_dimension,
                           group_width, replica_groups);
    if (reduce_op_ == "Mean") {
      reduced = xla::Div(reduced, xla::ScalarLike(reduced, group_width));
    }
    ctx->SetOutput(0, reduced);
  }

 private:
  std::string reduce_op_;
};

class XlaAllReduceOp : public XlaOpKernel {
 public:
  explicit XlaAllReduceOp(OpKernelConstruction* ctx) : XlaOpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("reduce_op", &reduce_op_));
    OP_REQUIRES_OK(ctx, ctx->GetAttr("mode", &mode_));
  }

  void Compile(XlaOpKernelContext* ctx) override {
    std::vector<xla::ReplicaGroup> replica_groups;
    int64_t group_width = 0;
    int64_t total_replicas = 0;
    OP_REQUIRES_OK(ctx, ParseReplicaGroups(ctx, &replica_groups, &group_width,
                                           &total_replicas));

    const DataType dtype = ctx->input_type(0);
    const xla::XlaComputation* reducer =
        GetCollectiveReducer(ctx, dtype, reduce_op_);
    OP_REQUIRES(ctx, reducer != nullptr,
                absl::InvalidArgumentError(
                    absl::StrCat("Invalid reduce_op: ", reduce_op_)));
    OP_REQUIRES(ctx, group_width > 0 || reduce_op_ != "Mean",
                absl::InvalidArgumentError(
                    "Mean reduce_op requires non-empty replica_groups"));
    OP_REQUIRES(ctx,
                mode_ == "CrossReplica" || mode_ == "CrossReplicaAndPartition",
                absl::InvalidArgumentError(
                    absl::StrCat("Invalid XlaAllReduce mode: ", mode_)));

    std::optional<xla::ChannelHandle> channel_handle;
    if (ctx->compiler() != nullptr) {
      OP_REQUIRES_VALUE(int64_t channel_id, ctx,
                        ctx->xla_context()->RecordCollectiveInfo(
                            /*group_key=*/0, total_replicas));
      if (mode_ == "CrossReplicaAndPartition") {
        xla::ChannelHandle handle;
        handle.set_type(xla::ChannelHandle::DEVICE_TO_DEVICE);
        handle.set_handle(channel_id);
        channel_handle = handle;
      }
    } else if (mode_ == "CrossReplicaAndPartition") {
      xla::ChannelHandle handle;
      handle.set_type(xla::ChannelHandle::DEVICE_TO_DEVICE);
      handle.set_handle(1);
      channel_handle = handle;
    }

    xla::XlaOp reduced = xla::AllReduce(ctx->Input("input"), *reducer,
                                        replica_groups, channel_handle);
    if (reduce_op_ == "Mean") {
      reduced = xla::Div(reduced, xla::ScalarLike(reduced, group_width));
    }
    ctx->SetOutput(0, reduced);
  }

 private:
  std::string reduce_op_;
  std::string mode_;
};

}  // namespace

REGISTER_XLA_OP(Name("CollectiveAssignGroupV2")
                    .CompileTimeConstantInput("group_assignment"),
                CollectiveAssignGroupV2Op);

REGISTER_XLA_OP(Name("XlaReduceScatter")
                    .CompileTimeConstantInput("group_assignment")
                    .CompileTimeConstantInput("scatter_dimension"),
                XlaReduceScatterOp);

REGISTER_XLA_OP(
    Name("XlaAllReduce").CompileTimeConstantInput("group_assignment"),
    XlaAllReduceOp);

}  // namespace tensorflow
