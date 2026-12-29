/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/thunk_proto_deserialization.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/nullability.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/async_thunk.h"
#include "xla/backends/gpu/runtime/collective_kernel_thunk.h"
#include "xla/backends/gpu/runtime/collective_kernel_thunk.pb.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/conditional_thunk.h"
#include "xla/backends/gpu/runtime/copy_thunk.h"
#include "xla/backends/gpu/runtime/custom_call_thunk.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/device_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/device_to_host_copy_thunk.h"
#include "xla/backends/gpu/runtime/dynamic_slice_fusion_v2_thunk.h"
#include "xla/backends/gpu/runtime/execution_stream_id.h"
#include "xla/backends/gpu/runtime/host_execute_thunk.h"
#include "xla/backends/gpu/runtime/host_send_recv_thunk.h"
#include "xla/backends/gpu/runtime/host_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/recv_thunk.h"
#include "xla/backends/gpu/runtime/rng_get_and_update_state_thunk.h"
#include "xla/backends/gpu/runtime/send_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/tsl/util/safe_reinterpret_cast.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

GpuTopology SingleDeviceGpuTopology() {
  return GpuTopology(/*platform_version=*/"", /*num_partitions=*/1,
                     /*num_hosts_per_partition=*/1,
                     /*num_devices_per_host=*/1);
}

absl::StatusOr<std::unique_ptr<Thunk>> DeserializeThunkProto(
    const ThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    const HloModule* absl_nullable hlo_module, absl::string_view platform_name,
    const se::TargetGpuComputeCapability& target_compute_capability,
    const std::optional<stream_executor::KernelLoaderSpec::SymbolResolver>&
        symbol_resolver = std::nullopt,
    const DebugOptions& runtime_debug_options = DebugOptions()) {
  ThunkSequenceProto thunk_sequence_proto;
  *thunk_sequence_proto.add_thunks() = thunk_proto;
  ABSL_ASSIGN_OR_RETURN(
      ThunkSequence sequence,
      DeserializeThunkSequenceProto(
          thunk_sequence_proto, buffer_allocations, hlo_module, platform_name,
          target_compute_capability, SingleDeviceGpuTopology(),
          runtime_debug_options, symbol_resolver));
  return std::move(sequence.front());
}

using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::Pointer;
using ::testing::Property;
using ::testing::WhenDynamicCastTo;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using Kind = Thunk::Kind;

constexpr absl::string_view kTestPlatformName = "TEST_PLATFORM";

TEST(ThunkProtoDeserializationTest, SequentialThunkChain) {
  constexpr absl::string_view kProfileAnnotation = "profile_annotation";

  Thunk::ThunkInfo thunk_info{};
  thunk_info.profile_annotation = kProfileAnnotation;

  // This constructs the following thunk tree:
  // `SequentialThunk{SequentialThunk{}}`
  std::unique_ptr<Thunk> inner_thunk =
      std::make_unique<SequentialThunk>(thunk_info, ThunkSequence{});
  ThunkSequence thunk_sequence;
  thunk_sequence.push_back(std::move(inner_thunk));
  SequentialThunk outer_thunk(thunk_info, std::move(thunk_sequence));

  ASSERT_OK_AND_ASSIGN(ThunkProto proto, outer_thunk.ToProto());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> new_thunk,
      DeserializeThunkProto(proto, /*buffer_allocations=*/{},
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  EXPECT_THAT(new_thunk.get(),
              WhenDynamicCastTo<const SequentialThunk*>(Property(
                  &SequentialThunk::thunks,
                  ElementsAre(Pointer(WhenDynamicCastTo<const SequentialThunk*>(
                      Property(&SequentialThunk::thunks, IsEmpty())))))));
}

TEST(ThunkProtoDeserializationTest, CopyThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        copy_thunk {
          source_buffer {
            slice { offset: 128 size: 384 buffer_allocation_index: 0 }
            shape {
              dimensions: 64
              element_type: S32
              is_dynamic_dimension: false
              layout { minor_to_major: 0 tail_padding_alignment_in_elements: 1 }
            }
          }
          destination_buffer {
            slice { offset: 0 size: 256 buffer_allocation_index: 1 }
            shape {
              dimensions: 64
              element_type: S32
              is_dynamic_dimension: false
              layout { minor_to_major: 0 tail_padding_alignment_in_elements: 1 }
            }
          }
          mem_size: 256
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* copy_thunk = dynamic_cast<CopyThunk*>(thunk.get());
  ASSERT_NE(copy_thunk, nullptr);  // Check the cast succeeded
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, copy_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, DeviceToHostCopyThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        device_to_host_copy_thunk {
          copy_thunk {
            source_buffer {
              slice { offset: 128 size: 384 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 1 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            mem_size: 256
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* copy_thunk = dynamic_cast<DeviceToHostCopyThunk*>(thunk.get());
  ASSERT_NE(copy_thunk, nullptr);  // Check the cast succeeded
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, copy_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, HostToDeviceCopyThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        host_to_device_copy_thunk {
          copy_thunk {
            source_buffer {
              slice { offset: 128 size: 384 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 1 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            mem_size: 256
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* copy_thunk = dynamic_cast<HostToDeviceCopyThunk*>(thunk.get());
  ASSERT_NE(copy_thunk, nullptr);  // Check the cast succeeded
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, copy_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, DeviceToDeviceCopyThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        device_to_device_copy_thunk {
          copy_thunk {
            source_buffer {
              slice { offset: 128 size: 384 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 1 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            mem_size: 256
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* copy_thunk = dynamic_cast<DeviceToDeviceCopyThunk*>(thunk.get());
  ASSERT_NE(copy_thunk, nullptr);  // Check the cast succeeded
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, copy_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, DynamicSliceFusionThunk) {
  constexpr int64_t kBufferSize = 1024;
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        dynamic_slice_fusion_thunk {
          parameters {
            parameter_number: 0
            parameter_shape {
              dimensions: 256
              element_type: F32
              is_dynamic_dimension: false
              layout { minor_to_major: 0 tail_padding_alignment_in_elements: 1 }
            }
            slice_shape {
              dimensions: 256
              element_type: F32
              is_dynamic_dimension: false
              layout { minor_to_major: 0 tail_padding_alignment_in_elements: 1 }
            }
          }
          results {
            result_number: 0
            result_shape {
              dimensions: 256
              element_type: F32
              is_dynamic_dimension: false
              layout { minor_to_major: 0 tail_padding_alignment_in_elements: 1 }
            }
            update_shape {
              dimensions: 256
              element_type: F32
              is_dynamic_dimension: false
              layout { minor_to_major: 0 tail_padding_alignment_in_elements: 1 }
            }
          }
          parameter_buffers {
            buffer_allocation_index: 0
            size: 1024
            element_type: F32
          }
          result_buffers {
            buffer_allocation_index: 1
            size: 1024
            element_type: F32
          }
          slice_allocations { index: 0 size: 1024 color: 0 }
          embedded_thunks {
            thunks {
              thunk_info { profile_annotation: "embedded" }
              memzero_thunk {
                dest_buffer {
                  slice {
                    buffer_allocation_index: 0
                    size: 1024
                    element_type: F32
                  }
                  shape {
                    dimensions: 256
                    element_type: F32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/kBufferSize, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/kBufferSize, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  EXPECT_EQ(thunk->kind(), Kind::kDynamicSliceFusion);
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_TRUE(round_trip_proto.has_dynamic_slice_fusion_thunk());
  EXPECT_EQ(round_trip_proto.dynamic_slice_fusion_thunk()
                .embedded_thunks()
                .thunks()
                .size(),
            1);
}

TEST(ThunkProtoDeserializationTest, WhileThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        while_thunk {
          condition_result_buffer_index {
            buffer_allocation_index: 5
            offset: 16
            size: 256
          }
          condition_thunk_sequence {
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 128 size: 384 buffer_allocation_index: 0 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 0 size: 256 buffer_allocation_index: 1 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
          }
          body_thunk_sequence {
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 128 size: 384 buffer_allocation_index: 2 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 0 size: 256 buffer_allocation_index: 3 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 128 size: 384 buffer_allocation_index: 3 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 0 size: 256 buffer_allocation_index: 4 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
          }
          trip_count: 10
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/2, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/3, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/4, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/5, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> athunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* thunk = dynamic_cast<WhileThunk*>(athunk.get());
  ASSERT_NE(thunk, nullptr);
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, ConditionalThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        conditional_thunk {
          branch_index_buffer {
            slice { offset: 8 size: 1 buffer_allocation_index: 5 }
            shape { element_type: PRED }
          }
          branch_thunks {
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 0 size: 256 buffer_allocation_index: 0 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 1 size: 257 buffer_allocation_index: 1 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 2 size: 258 buffer_allocation_index: 1 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 3 size: 259 buffer_allocation_index: 2 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
          }
          branch_thunks {
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 4 size: 260 buffer_allocation_index: 3 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 5 size: 261 buffer_allocation_index: 3 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
            thunks {
              thunk_info { profile_annotation: "profile_annotation" }
              copy_thunk {
                source_buffer {
                  slice { offset: 6 size: 262 buffer_allocation_index: 3 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
                destination_buffer {
                  slice { offset: 7 size: 263 buffer_allocation_index: 4 }
                  shape {
                    dimensions: 64
                    element_type: S32
                    is_dynamic_dimension: false
                    layout {
                      minor_to_major: 0
                      tail_padding_alignment_in_elements: 1
                    }
                  }
                }
              }
            }
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/2, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/3, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/4, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/5, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> athunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* thunk = dynamic_cast<ConditionalThunk*>(athunk.get());
  ASSERT_NE(thunk, nullptr);
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, CudnnThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        cudnn_thunk {
          fingerprint: "fingerprint"
          args {
            slice { buffer_allocation_index: 0 }
            shape { element_type: U8 }
          }
          args {
            slice { buffer_allocation_index: 1 }
            shape { element_type: U8 }
          }
          target_device { core_count: 96 serialized_device_properties: "{}" }
        }
      )pb");
  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0),
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, CublasLtMatmulThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "custom-call.4" }
        cublas_lt_matmul_thunk {
          gemm_config {
            lhs_layout {
              order: ORDER_ROW_MAJOR
              num_rows: 101
              num_cols: 407
              batch_size: 1
              leading_dim_stride: 407
              dtype: F32
            }
            rhs_layout {
              order: ORDER_ROW_MAJOR
              num_rows: 407
              num_cols: 400
              batch_size: 1
              leading_dim_stride: 400
              dtype: F32
            }
            c_layout {
              order: ORDER_ROW_MAJOR
              num_rows: 101
              num_cols: 400
              batch_size: 1
              leading_dim_stride: 400
              dtype: F32
            }
            output_layout {
              order: ORDER_ROW_MAJOR
              num_rows: 101
              num_cols: 400
              batch_size: 1
              leading_dim_stride: 400
              dtype: F32
            }
            alpha_real: 1
            algorithm: -1
          }
          epilogue: EPILOGUE_DEFAULT
          canonical_hlo: "(f32[101,400]{1,0}, s8[33554432]{0}) custom-call(f32[101,407]{1,0}, f32[407,400]{1,0}), custom_call_target=\"__cublas$lt$matmul\", backend_config={\"operation_queue_id\":\"0\",\"gemm_backend_config\":{\"alpha_real\":1,\"beta\":0,\"dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"1\"],\"rhs_contracting_dimensions\":[\"0\"],\"lhs_batch_dimensions\":[],\"rhs_batch_dimensions\":[]},\"alpha_imag\":0,\"precision_config\":{\"operand_precision\":[\"DEFAULT\",\"DEFAULT\"],\"algorithm\":\"ALG_UNSET\"},\"epilogue\":\"DEFAULT\",\"lhs_stride\":\"41107\",\"rhs_stride\":\"162800\",\"grad_x\":false,\"grad_y\":false,\"damax_output\":false},\"force_earliest_schedule\":false,\"reification_cost\":[]}"
          a {
            slice { size: 164428 buffer_allocation_index: 3 }
            shape {
              element_type: F32
              dimensions: 101
              dimensions: 407
              is_dynamic_dimension: false
              is_dynamic_dimension: false
            }
          }
          b {
            slice { size: 651200 buffer_allocation_index: 4 }
            shape {
              element_type: F32
              dimensions: 407
              dimensions: 400
              is_dynamic_dimension: false
              is_dynamic_dimension: false
            }
          }
          c {
            slice { size: 161600 buffer_allocation_index: 5 }
            shape {
              element_type: F32
              dimensions: 101
              dimensions: 400
              is_dynamic_dimension: false
              is_dynamic_dimension: false
            }
          }
          d {
            slice { size: 161600 buffer_allocation_index: 5 }
            shape {
              element_type: F32
              dimensions: 101
              dimensions: 400
              is_dynamic_dimension: false
              is_dynamic_dimension: false
            }
          }
          algorithm_proto {
            library_version: 120800
            cublaslt {
              algo_id: 21
              tile_id: 15
              stages_id: 23
              split_k: 1
              reduction_scheme: 0
              cta_swizzling: 0
              custom_option: 0
              inner_shape_id: 0
              cluster_shape_id: 0
              numerical_impl_flags: 1
            }
          }
          require_exact_algorithm: true
        }
      )pb");

  std::vector<BufferAllocation> allocations = {
      BufferAllocation(/*index=*/0, /*size=*/4, /*color=*/0),  // UNUSED
      BufferAllocation(/*index=*/1, /*size=*/4, /*color=*/0),  // UNUSED
      BufferAllocation(/*index=*/2, /*size=*/4, /*color=*/0),  // UNUSED
      BufferAllocation(/*index=*/3, /*size=*/164428, /*color=*/0),
      BufferAllocation(/*index=*/4, /*size=*/651200, /*color=*/0),
      BufferAllocation(/*index=*/5, /*size=*/161600, /*color=*/0),
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));

  ThunkProto proto_without_require_exact = proto;
  proto_without_require_exact.mutable_cublas_lt_matmul_thunk()
      ->set_require_exact_algorithm(false);

  // Override false -> true via runtime DebugOptions.
  DebugOptions enable_exact_options;
  enable_exact_options.set_xla_gpu_require_exact_blas_lt_algorithm(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk_with_enable_override,
      DeserializeThunkProto(proto_without_require_exact, allocations,
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability(),
                            /*symbol_resolver=*/std::nullopt,
                            enable_exact_options));
  ASSERT_OK_AND_ASSIGN(ThunkProto enable_override_round_trip_proto,
                       thunk_with_enable_override->ToProto());
  EXPECT_THAT(enable_override_round_trip_proto, EqualsProto(proto));

  // Override true -> false via runtime DebugOptions.
  DebugOptions disable_exact_options;
  disable_exact_options.set_xla_gpu_require_exact_blas_lt_algorithm(false);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk_with_disable_override,
      DeserializeThunkProto(proto, allocations,
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability(),
                            /*symbol_resolver=*/std::nullopt,
                            disable_exact_options));
  ASSERT_OK_AND_ASSIGN(ThunkProto disable_override_round_trip_proto,
                       thunk_with_disable_override->ToProto());
  EXPECT_THAT(disable_override_round_trip_proto,
              EqualsProto(proto_without_require_exact));
}

XLA_FFI_DEFINE_HANDLER(kSimpleCustomCall, []() { return absl::OkStatus(); },
                       ffi::Ffi::Bind(), {ffi::Traits::kCmdBufferCompatible});

constexpr absl::string_view kSimpleCustomCallName =
    "__xla_test$$simple_custom_call";

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), kSimpleCustomCallName,
                         "TEST_PLATFORM", kSimpleCustomCall);

TEST(ThunkProtoDeserializationTest, CustomCallThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        custom_call_thunk {
          target_name: "__xla_test$$simple_custom_call"
          operands {
            shaped_slice {
              slice { buffer_allocation_index: 0 }
              shape {
                dimensions: 42
                element_type: S32
                is_dynamic_dimension: false
              }
            }
          }
          operands {
            shaped_slice {
              slice { buffer_allocation_index: 1 }
              shape {
                dimensions: 42
                element_type: S32
                is_dynamic_dimension: false
              }
            }
          }
          results {
            shaped_slice {
              slice { buffer_allocation_index: 2 }
              shape {
                dimensions: 42
                element_type: S32
                is_dynamic_dimension: false
              }
            }
          }
          results {
            shaped_slice {
              slice { buffer_allocation_index: 3 }
              shape {
                dimensions: 42
                element_type: S32
                is_dynamic_dimension: false
              }
            }
          }
          api_version: API_VERSION_TYPED_FFI
          attributes {
            attrs {
              key: "my_attribute"
              value { scalar { i32: 42 } }
            }
          }
          called_computation: "called_computation"
          execution_state {}
        }
      )pb");
  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/2, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/3, /*size=*/1024, /*color=*/0),
  };

  HloModuleConfig config;
  HloModule hlo_module("test_module", config);
  HloComputation::Builder builder("called_computation");
  // This instruction is pretty arbitrary, we just need a non-empty computation.
  builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(U32, {42}), "parameter"));
  hlo_module.AddEntryComputation(builder.Build());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Thunk> thunk,
                       DeserializeThunkProto(proto, buffer_allocations,
                                             &hlo_module, kTestPlatformName,
                                             se::TargetGpuComputeCapability()));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, CublasLtGroupedMatmulThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "custom-call.4" }
        cublas_lt_matmul_thunk {
          grouped_gemm_config {
            m: 101
            n: 400
            k: 407
            batch_count: 1
            group_count: 1
            lhs_leading_dim_stride: 407
            rhs_leading_dim_stride: 400
            c_leading_dim_stride: 400
            output_leading_dim_stride: 400
            trans_a: BLAS_TRANSPOSE
            trans_b: BLAS_TRANSPOSE
            must_swap_operands: True
            alpha_real: 1
            type_a: F32
            type_b: F32
            type_c: F32
            type_d: F32
            stride_ragged_dim: 407
            stride_group_dim: 400
            output_stride_ragged_dim: 400
            ragged_mode: RAGGED_NON_CONTRACTING
          }
          epilogue: EPILOGUE_DEFAULT
          canonical_hlo: "(f32[101,400]{1,0}, s8[33554432]{0}) custom-call(f32[101,407]{1,0}, f32[2, 407,400]{1,0}, s32[2]{0}), custom_call_target=\"__cublas$lt$groupedMatmul backend_config={\"operation_queue_id\":\"0\", \"force_earliest_schedule\":false,\"reification_cost\":[], \"device_type\":\"DEVICE_TYPE_INVALID\", \"grouped_gemm_backend_config\":{\"gemm_backend_config\":{\"alpha_real\":1,\"beta\":0,\"dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"1\"],\"rhs_contracting_dimensions\":[\"1\"],\"lhs_batch_dimensions\":[],\"rhs_batch_dimensions\":[]},\"alpha_imag\":0,\"epilogue\":\"DEFAULT\",\"grad_x\":false,\"grad_y\":false,\"damax_output\":false},\"ragged_dot_dimension_numbers\":{\"dot_dimension_numbers\":{\"lhs_contracting_dimensions\":[\"1\"],\"rhs_contracting_dimensions\":[\"1\"],\"lhs_batch_dimensions\":[],\"rhs_batch_dimensions\":[]},\"lhs_ragged_dimensions\":[\"0\"],\"rhs_group_dimensions\":[\"0\"]}}})"
          a {
            slice { size: 164428 buffer_allocation_index: 3 }
            shape { element_type: F32 }
          }
          b {
            slice { size: 1302400 buffer_allocation_index: 4 }
            shape { element_type: F32 }
          }
          c {
            slice { size: 161600 buffer_allocation_index: 5 }
            shape { element_type: F32 }
          }
          d {
            slice { size: 161600 buffer_allocation_index: 5 }
            shape { element_type: F32 }
          }
          group_sizes {
            slice { size: 8 buffer_allocation_index: 6 }
            shape { element_type: S32 }
          }
        }
      )pb");

  // Allocation #4 must cover the grouped-matmul B operand f32[2,407,400]
  // (2 * 407 * 400 * sizeof(float) = 1302400), not the non-grouped 651200 size.
  std::vector<BufferAllocation> allocations = {
      BufferAllocation(/*index=*/0, /*size=*/4, /*color=*/0),  // UNUSED
      BufferAllocation(/*index=*/1, /*size=*/4, /*color=*/0),  // UNUSED
      BufferAllocation(/*index=*/2, /*size=*/4, /*color=*/0),  // UNUSED
      BufferAllocation(/*index=*/3, /*size=*/164428, /*color=*/0),
      BufferAllocation(/*index=*/4, /*size=*/1302400, /*color=*/0),
      BufferAllocation(/*index=*/5, /*size=*/161600, /*color=*/0),
      BufferAllocation(/*index=*/6, /*size=*/8, /*color=*/0),
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, EmptyThunkImplReturnsAnError) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
      )pb");

  EXPECT_THAT(DeserializeThunkProto(proto, /*buffer_allocations=*/{},
                                    /*hlo_module=*/nullptr, kTestPlatformName,
                                    se::TargetGpuComputeCapability()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ThunkProtoDeserializationTest, HostSendRecvThunksRoundTrip) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        sequential_thunk {
          thunks {
            thunk_info {}
            host_send_thunk {
              shape {
                element_type: F32
                dimensions: [ 10 ]
                is_dynamic_dimension: false
              }
              buffer { buffer_allocation_index: 0 }
              channel_id: 123
            }
          }
          thunks {
            thunk_info {}
            host_send_done_thunk { channel_id: 123 }
          }
          thunks {
            thunk_info {}
            host_recv_thunk {
              shape {
                element_type: F32
                dimensions: [ 10 ]
                is_dynamic_dimension: false

              }
              buffer { buffer_allocation_index: 0 }
              channel_id: 456
            }
          }
          thunks {
            thunk_info {}
            host_recv_done_thunk { channel_id: 456 }
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations,
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());

  const auto* sequential_thunk = dynamic_cast<SequentialThunk*>(thunk.get());
  ASSERT_NE(sequential_thunk, nullptr);
  ASSERT_EQ(sequential_thunk->thunks().size(), 4);

  const auto* send_thunk =
      dynamic_cast<HostSendThunk*>(sequential_thunk->thunks()[0].get());
  ASSERT_NE(send_thunk, nullptr);

  const auto* send_done_thunk =
      dynamic_cast<HostSendDoneThunk*>(sequential_thunk->thunks()[1].get());
  ASSERT_NE(send_done_thunk, nullptr);

  const auto* recv_thunk =
      dynamic_cast<HostRecvThunk*>(sequential_thunk->thunks()[2].get());
  ASSERT_NE(recv_thunk, nullptr);

  const auto* recv_done_thunk =
      dynamic_cast<HostRecvDoneThunk*>(sequential_thunk->thunks()[3].get());
  ASSERT_NE(recv_done_thunk, nullptr);

  EXPECT_NE(send_thunk->async_events(), nullptr);
  EXPECT_EQ(send_thunk->async_events(), send_done_thunk->async_events());
  EXPECT_EQ(send_thunk->async_events(), recv_thunk->async_events());
  EXPECT_EQ(send_thunk->async_events(), recv_done_thunk->async_events());

  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, HostExecuteThunksRoundTrip) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        sequential_thunk {
          thunks {
            thunk_info { thunk_id: 1 }
            host_execute_start_thunk {
              executable_proto { executable_type: EXECUTABLE_TYPE_NANORT }
              async_events_unique_id: 139716164221072  # 0x7f1234567890
            }
          }
          thunks {
            thunk_info { thunk_id: 2 }
            host_execute_done_thunk { async_events_unique_id: 139716164221072 }
          }
        }
      )pb");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, /*buffer_allocations=*/{},
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  const auto* sequential_thunk = dynamic_cast<SequentialThunk*>(thunk.get());
  ASSERT_NE(sequential_thunk, nullptr);
  ASSERT_EQ(sequential_thunk->thunks().size(), 2);

  const auto* start_thunk =
      dynamic_cast<HostExecuteStartThunk*>(sequential_thunk->thunks()[0].get());
  ASSERT_NE(start_thunk, nullptr);

  const auto* done_thunk =
      dynamic_cast<HostExecuteDoneThunk*>(sequential_thunk->thunks()[1].get());
  ASSERT_NE(done_thunk, nullptr);

  ASSERT_NE(start_thunk->async_events(), nullptr);
  EXPECT_EQ(start_thunk->async_events(), done_thunk->async_events());
  EXPECT_EQ(start_thunk->async_events()->unique_id(),
            HostExecuteAsyncEvents::UniqueId(0x7f1234567890));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, HostExecuteThunksTwoPairsRoundTrip) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(R"pb(
    thunk_info {}
    sequential_thunk {
      thunks {
        thunk_info { thunk_id: 7 }
        host_execute_start_thunk {
          executable_proto { executable_type: EXECUTABLE_TYPE_NANORT }
          async_events_unique_id: 7
        }
      }
      thunks {
        thunk_info { thunk_id: 10 }
        host_execute_done_thunk { async_events_unique_id: 9 }
      }
      thunks {
        thunk_info { thunk_id: 9 }
        host_execute_start_thunk {
          executable_proto { executable_type: EXECUTABLE_TYPE_NANORT }
          async_events_unique_id: 9
        }
      }
      thunks {
        thunk_info { thunk_id: 8 }
        host_execute_done_thunk { async_events_unique_id: 7 }
      }
    }
  )pb");

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, /*buffer_allocations=*/{},
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  const auto* sequential_thunk = dynamic_cast<SequentialThunk*>(thunk.get());
  ASSERT_NE(sequential_thunk, nullptr);
  ASSERT_EQ(sequential_thunk->thunks().size(), 4);

  const auto* start1 =
      dynamic_cast<HostExecuteStartThunk*>(sequential_thunk->thunks()[0].get());
  const auto* done2 =
      dynamic_cast<HostExecuteDoneThunk*>(sequential_thunk->thunks()[1].get());
  const auto* start2 =
      dynamic_cast<HostExecuteStartThunk*>(sequential_thunk->thunks()[2].get());
  const auto* done1 =
      dynamic_cast<HostExecuteDoneThunk*>(sequential_thunk->thunks()[3].get());
  ASSERT_NE(start1, nullptr);
  ASSERT_NE(done2, nullptr);
  ASSERT_NE(start2, nullptr);
  ASSERT_NE(done1, nullptr);

  EXPECT_NE(start1->async_events(), nullptr);
  EXPECT_NE(start2->async_events(), nullptr);
  EXPECT_NE(start1->async_events(), start2->async_events());
  EXPECT_EQ(done1->async_events(), start1->async_events());
  EXPECT_EQ(done2->async_events(), start2->async_events());

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, CustomKernelThunkRoundTrip) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        custom_kernel_thunk {
          custom_kernel {
            kernel_spec {
              ptx { data: "PTX" }
              arity: 1
            }
            spec {
              name: "test_kernel"
              launch_dimensions {
                block_counts { coordinates { x: 1, y: 1, z: 1 } }
                thread_counts_per_block { coordinates { x: 1, y: 1, z: 1 } }
              }
              kernel_arguments {}
              scratch_bytes: 42
            }
          }
          args {
            slice { buffer_allocation_index: 0 }
            shape {
              element_type: F32
              dimensions: 22
              is_dynamic_dimension: false
            }
          }
          written: true
          tma_metadata {}
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

// A test symbol that we can resolve to.
void test_kernel(void* args) {}

TEST(ThunkProtoDeserializationTest, CustomKernelThunkSymbolResolvingWorks) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        custom_kernel_thunk {
          custom_kernel {
            name: "test_kernel"
            kernel_spec {
              in_process_symbol { persistent_name: "test_kernel" }
              arity: 1
            }
            block_dims { coordinates { x: 1, y: 1, z: 1 } }
            thread_dims { coordinates { x: 1, y: 1, z: 1 } }
            shared_memory_bytes: 42
          }
          args {
            slice { buffer_allocation_index: 0 }
            shape {
              element_type: F32
              dimensions: 22
              is_dynamic_dimension: false
            }
          }
          written: true
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0)};

  auto symbol_resolver =
      [&](absl::string_view persistent_name) -> absl::StatusOr<void*> {
    if (persistent_name == "test_kernel") {
      return tsl::safe_reinterpret_cast<void*>(&test_kernel);
    }
    return absl::NotFoundError("Symbol not found");
  };

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(
          proto, buffer_allocations, /*hlo_module=*/nullptr, kTestPlatformName,
          stream_executor::TargetGpuComputeCapability(), symbol_resolver));

  auto custom_kernel_thunk = dynamic_cast<CustomKernelThunk*>(thunk.get());
  ASSERT_NE(custom_kernel_thunk, nullptr);
  EXPECT_THAT(
      custom_kernel_thunk->custom_kernel().kernel_spec().in_process_symbol(),
      Optional(Field(&stream_executor::InProcessSymbol::symbol,
                     tsl::safe_reinterpret_cast<void*>(&test_kernel))));
}

TEST(ThunkProtoDeserializationTest, HostToDeviceCopyThunkRoundTrip) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {}
        host_to_device_copy_thunk {
          copy_thunk {
            source_buffer {
              slice { offset: 0 size: 1024 buffer_allocation_index: 0 }
              shape {
                dimensions: 256
                element_type: F32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 1024 buffer_allocation_index: 1 }
              shape {
                dimensions: 256
                element_type: F32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            mem_size: 1024
          }
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations,
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            se::TargetGpuComputeCapability()));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());

  const auto* h2d_thunk = dynamic_cast<HostToDeviceCopyThunk*>(thunk.get());
  ASSERT_NE(h2d_thunk, nullptr);
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, AsyncStartAndDoneThunk) {
  // Serialize an AsyncStartThunk with an empty nested thunk sequence and a
  // corresponding AsyncDoneThunk, then deserialize them and verify the
  // round-trip.
  Thunk::ThunkInfo start_info;
  start_info.profile_annotation = "async_start";

  AsyncStartThunk start_thunk(start_info, ComputationStreamId(0),
                              ThunkSequence{}, /*devices_per_host=*/1);

  AsyncDoneThunk done_thunk(Thunk::ThunkInfo(), start_thunk.async_execution());

  ASSERT_OK_AND_ASSIGN(ThunkProto start_proto, start_thunk.ToProto());
  ASSERT_OK_AND_ASSIGN(ThunkProto done_proto, done_thunk.ToProto());

  // Deserialize both thunks together so the AsyncExecutionMap connects them.
  ThunkSequenceProto thunk_protos;
  *thunk_protos.add_thunks() = start_proto;
  *thunk_protos.add_thunks() = done_proto;
  ASSERT_OK_AND_ASSIGN(
      ThunkSequence sequence,
      DeserializeThunkSequenceProto(thunk_protos, /*buffer_allocations=*/{},
                                    /*hlo_module=*/nullptr, kTestPlatformName,
                                    se::TargetGpuComputeCapability(),
                                    SingleDeviceGpuTopology(), DebugOptions()));

  ASSERT_EQ(sequence.size(), 2);
  EXPECT_EQ(sequence[0]->kind(), Kind::kAsyncStart);
  EXPECT_EQ(sequence[1]->kind(), Kind::kAsyncDone);

  // Both thunks share the same AsyncExecution instance.
  auto* deserialized_start = dynamic_cast<AsyncStartThunk*>(sequence[0].get());
  auto* deserialized_done = dynamic_cast<AsyncDoneThunk*>(sequence[1].get());
  ASSERT_NE(deserialized_start, nullptr);
  ASSERT_NE(deserialized_done, nullptr);
  EXPECT_EQ(deserialized_start->async_execution().get(),
            deserialized_done->async_execution().get());

  // Verify the round-trip by re-serializing and comparing protos.
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_start,
                       deserialized_start->ToProto());
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_done,
                       deserialized_done->ToProto());

  EXPECT_THAT(round_trip_start, EqualsProto(start_proto));
  EXPECT_THAT(round_trip_done, EqualsProto(done_proto));
}

TEST(ThunkProtoDeserializationTest, AsyncStartThunkMemcpyStreamRoundTrip) {
  // Verify that AsyncStartThunk with kMemcpyD2HStreamId and kMemcpyH2DStreamId
  // round-trips correctly through proto serialization.
  for (MemcpyStreamId stream_id : {kMemcpyD2HStreamId, kMemcpyH2DStreamId}) {
    Thunk::ThunkInfo start_info;
    start_info.profile_annotation = "memcpy_async_start";

    AsyncStartThunk start_thunk(start_info, stream_id, ThunkSequence{},
                                /*devices_per_host=*/1);
    AsyncDoneThunk done_thunk(Thunk::ThunkInfo(),
                              start_thunk.async_execution());

    ASSERT_OK_AND_ASSIGN(ThunkProto start_proto, start_thunk.ToProto());
    ASSERT_OK_AND_ASSIGN(ThunkProto done_proto, done_thunk.ToProto());

    // The proto must have used the memcpy_stream_id field.
    EXPECT_EQ(start_proto.async_start_thunk().execution_stream_id_case(),
              AsyncStartThunkProto::kMemcpyStreamId);
    EXPECT_EQ(start_proto.async_start_thunk().memcpy_stream_id(),
              stream_id.value());

    ThunkSequenceProto thunk_protos;
    *thunk_protos.add_thunks() = start_proto;
    *thunk_protos.add_thunks() = done_proto;
    ASSERT_OK_AND_ASSIGN(ThunkSequence sequence,
                         DeserializeThunkSequenceProto(
                             thunk_protos, /*buffer_allocations=*/{},
                             /*hlo_module=*/nullptr, kTestPlatformName,
                             se::TargetGpuComputeCapability(),
                             SingleDeviceGpuTopology(), DebugOptions()));

    ASSERT_EQ(sequence.size(), 2);
    auto* deserialized_start =
        dynamic_cast<AsyncStartThunk*>(sequence[0].get());
    ASSERT_NE(deserialized_start, nullptr);
    EXPECT_TRUE(deserialized_start->execution_stream_id().is_memcpy());
    EXPECT_EQ(deserialized_start->execution_stream_id().memcpy_id(), stream_id);

    ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_start,
                         deserialized_start->ToProto());
    EXPECT_THAT(round_trip_start, EqualsProto(start_proto));
  }
}

TEST(ThunkProtoDeserializationTest,
     AsyncStartThunkLocalityDomainStreamRoundTrip) {
  // Verify that AsyncStartThunk with a LocalityDomainStreamId round-trips
  // correctly through proto serialization.
  constexpr LocalityDomainStreamId kStreamId(7);
  Thunk::ThunkInfo start_info;
  start_info.profile_annotation = "locality_domain_async_start";

  AsyncStartThunk start_thunk(start_info, kStreamId, ThunkSequence{},
                              /*devices_per_host=*/1);
  AsyncDoneThunk done_thunk(Thunk::ThunkInfo(), start_thunk.async_execution());

  ASSERT_OK_AND_ASSIGN(ThunkProto start_proto, start_thunk.ToProto());
  ASSERT_OK_AND_ASSIGN(ThunkProto done_proto, done_thunk.ToProto());

  // The proto must have used the locality_domain_stream_id field.
  EXPECT_EQ(start_proto.async_start_thunk().execution_stream_id_case(),
            AsyncStartThunkProto::kLocalityDomainStreamId);
  EXPECT_EQ(start_proto.async_start_thunk().locality_domain_stream_id(),
            kStreamId.value());

  ThunkSequenceProto thunk_protos;
  *thunk_protos.add_thunks() = start_proto;
  *thunk_protos.add_thunks() = done_proto;
  ASSERT_OK_AND_ASSIGN(
      ThunkSequence sequence,
      DeserializeThunkSequenceProto(thunk_protos, /*buffer_allocations=*/{},
                                    /*hlo_module=*/nullptr, kTestPlatformName,
                                    se::TargetGpuComputeCapability(),
                                    SingleDeviceGpuTopology(), DebugOptions()));

  ASSERT_EQ(sequence.size(), 2);
  auto* deserialized_start = dynamic_cast<AsyncStartThunk*>(sequence[0].get());
  ASSERT_NE(deserialized_start, nullptr);
  EXPECT_TRUE(deserialized_start->execution_stream_id().is_locality_domain());
  EXPECT_EQ(deserialized_start->execution_stream_id().locality_domain_id(),
            kStreamId);

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_start,
                       deserialized_start->ToProto());
  EXPECT_THAT(round_trip_start, EqualsProto(start_proto));
}

TEST(ThunkProtoDeserializationTest, SendThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        send_thunk {
          buffer {
            element_count: 64
            source_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 1 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
          }
          collective_config {
            operand_element_type: S32
            replica_groups { replica_ids: 0 replica_ids: 1 }
            group_mode: COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA
          }
          source_target_pairs { source: 0 target: 1 }
          instruction_name: "send"
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* send_thunk = dynamic_cast<SendThunk*>(thunk.get());
  ASSERT_NE(send_thunk, nullptr);
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, send_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, RecvThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        recv_thunk {
          buffer {
            element_count: 64
            source_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 1 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
          }
          collective_config {
            operand_element_type: S32
            replica_groups { replica_ids: 0 replica_ids: 1 }
            group_mode: COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA
          }
          source_target_pairs { source: 0 target: 1 }
          instruction_name: "recv"
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* recv_thunk = dynamic_cast<RecvThunk*>(thunk.get());
  ASSERT_NE(recv_thunk, nullptr);
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, recv_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

TEST(ThunkProtoDeserializationTest, CollectiveKernelThunk) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        collective_kernel_thunk {
          collective_config {
            operand_element_type: S32
            replica_groups { replica_ids: 0 replica_ids: 1 }
            group_mode: COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA
          }
          kernel_spec {
            input_buffer_specs {
              requires_multimem: false
              symmetric_memory_type: SYMMETRIC_MEMORY_TYPE_NONE
            }
            output_buffer_specs {
              requires_multimem: false
              symmetric_memory_type: SYMMETRIC_MEMORY_TYPE_NONE
            }
            scratch_buffers {
              size_bytes: 1024
              requires_multimem: false
              symmetric_memory_type: SYMMETRIC_MEMORY_TYPE_XLA_RENDEZVOUS
              should_memzero: true
              should_double_buffer: true
            }
            scratch_buffers {
              size_bytes: 1024
              requires_multimem: false
              symmetric_memory_type: SYMMETRIC_MEMORY_TYPE_XLA_RENDEZVOUS
              should_memzero: false
              should_double_buffer: true
            }
            # `type` is the old off-by-one field; `named_type` is the real type.
            argument_descriptors {
              named_type: KERNEL_ARG_TYPE_INPUT_BUFFER
              index: 0
            }
            argument_descriptors {
              type: KERNEL_ARG_TYPE_INPUT_BUFFER
              named_type: KERNEL_ARG_TYPE_OUTPUT_BUFFER
              index: 0
            }
            argument_descriptors {
              type: KERNEL_ARG_TYPE_INVOCATION_COUNT
              named_type: KERNEL_ARG_TYPE_SCRATCH_BUFFER
              index: 0
            }
            argument_descriptors {
              type: KERNEL_ARG_TYPE_INVOCATION_COUNT
              named_type: KERNEL_ARG_TYPE_SCRATCH_BUFFER
              index: 1
            }
            invocation_count_increment: 1
          }
          buffers {
            element_count: 64
            source_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            destination_buffer {
              slice { offset: 0 size: 256 buffer_allocation_index: 0 }
              shape {
                dimensions: 64
                element_type: S32
                is_dynamic_dimension: false
                layout {
                  minor_to_major: 0
                  tail_padding_alignment_in_elements: 1
                }
              }
            }
            source_memory_space: 0
            destination_memory_space: 0
          }
          collective_kernel_enabled: true
          kernel_name: "my_kernel"
          launch_dimensions {
            block_counts { coordinates { x: 1 y: 2 z: 3 } }
            thread_counts_per_block { coordinates { x: 4 y: 5 z: 6 } }
          }
          shmem_bytes: 1024
          cubin: "my_cubin"
          use_pdl: false
        }
      )pb");

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/1024, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1024, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  auto* kernel_thunk = dynamic_cast<CollectiveKernelThunk*>(thunk.get());
  ASSERT_NE(kernel_thunk, nullptr);
  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, kernel_thunk->ToProto());
  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

// Returns a legacy `CollectiveKernelThunkProto` without a `kernel_spec` for an
// S32 all-reduce of `input_size_bytes` across `num_devices` replicas.
ThunkProto LegacyCollectiveKernelThunkProto(int64_t input_size_bytes,
                                            int64_t num_devices) {
  ThunkProto proto = ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "profile_annotation" }
        collective_kernel_thunk {
          collective_config {
            operand_element_type: S32
            replica_groups {}
            group_mode: COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA
          }
          buffers {
            source_buffer {
              slice { offset: 0 buffer_allocation_index: 0 }
              shape {
                element_type: S32
                layout { minor_to_major: 0 }
              }
            }
            destination_buffer {
              slice { offset: 0 buffer_allocation_index: 1 }
              shape {
                element_type: S32
                layout { minor_to_major: 0 }
              }
            }
          }
          collective_kernel_enabled: true
          kernel_name: "my_kernel"
          launch_dimensions {
            block_counts { coordinates { x: 1 y: 1 z: 1 } }
            thread_counts_per_block { coordinates { x: 1 y: 1 z: 1 } }
          }
          cubin: "my_cubin"
        }
      )pb");
  CollectiveKernelThunkProto* thunk_proto =
      proto.mutable_collective_kernel_thunk();
  for (int64_t i = 0; i < num_devices; ++i) {
    thunk_proto->mutable_collective_config()
        ->mutable_replica_groups(0)
        ->add_replica_ids(i);
  }
  const int64_t num_elements = input_size_bytes / sizeof(int32_t);
  CollectiveBufferProto* buffer = thunk_proto->mutable_buffers(0);
  buffer->set_element_count(num_elements);
  for (auto* operand : {buffer->mutable_source_buffer(),
                        buffer->mutable_destination_buffer()}) {
    operand->mutable_slice()->set_size(input_size_bytes);
    operand->mutable_shape()->add_dimensions(num_elements);
    operand->mutable_shape()->add_is_dynamic_dimension(false);
  }
  return proto;
}

TEST(ThunkProtoDeserializationTest,
     LegacyCollectiveKernelThunkUsesLegacyAllReduceStrategy) {
  constexpr int64_t kKiB = 1024;
  constexpr uint32_t kOneShotIncrement = 1;
  constexpr uint32_t kTwoShotIncrement = 2;
  struct TestCase {
    int64_t input_size_bytes;
    int64_t num_devices;
    uint32_t expected_increment;
  };
  // Legacy kernels were compiled as one-shot iff the input is at most 256 KiB,
  // independent of the number of devices.
  for (const TestCase& test_case : {
           TestCase{256 * kKiB, 2, kOneShotIncrement},
           TestCase{256 * kKiB, 8, kOneShotIncrement},
           TestCase{512 * kKiB, 2, kTwoShotIncrement},
           TestCase{512 * kKiB, 8, kTwoShotIncrement},
       }) {
    SCOPED_TRACE(absl::StrCat("input_size_bytes=", test_case.input_size_bytes,
                              ", num_devices=", test_case.num_devices));
    ThunkProto proto = LegacyCollectiveKernelThunkProto(
        test_case.input_size_bytes, test_case.num_devices);
    std::vector<BufferAllocation> buffer_allocations = {
        BufferAllocation(/*index=*/0, /*size=*/test_case.input_size_bytes,
                         /*color=*/0),
        BufferAllocation(/*index=*/1, /*size=*/test_case.input_size_bytes,
                         /*color=*/0)};

    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Thunk> thunk,
        DeserializeThunkProto(proto, buffer_allocations, /*hlo_module=*/nullptr,
                              kTestPlatformName,
                              se::TargetGpuComputeCapability()));
    ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());
    EXPECT_EQ(round_trip_proto.collective_kernel_thunk()
                  .kernel_spec()
                  .invocation_count_increment(),
              test_case.expected_increment);
  }
}

TEST(ThunkProtoDeserializationTest, ConcurrentRegionIdPreserved) {
  Thunk::ThunkInfo thunk_info{};
  thunk_info.profile_annotation = "profile_annotation";
  thunk_info.concurrent_region_id = 42;

  SequentialThunk thunk(thunk_info, ThunkSequence{});
  EXPECT_EQ(thunk.concurrent_region_id(), 42);

  ASSERT_OK_AND_ASSIGN(ThunkProto proto, thunk.ToProto());
  EXPECT_TRUE(proto.thunk_info().has_concurrent_region_id());
  EXPECT_EQ(proto.thunk_info().concurrent_region_id(), 42);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> deserialized,
      DeserializeThunkProto(proto, /*buffer_allocations=*/{},
                            /*hlo_module=*/nullptr, kTestPlatformName,
                            /*target_compute_capability=*/{}));

  EXPECT_TRUE(deserialized->concurrent_region_id().has_value());
  EXPECT_EQ(*deserialized->concurrent_region_id(), 42);
}

TEST(ThunkProtoDeserializationTest, RngGetAndUpdateStateThunkRoundTrip) {
  ThunkProto proto = tsl::proto_testing::ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info {
          profile_annotation: "rng_get_and_update_state"
          thunk_id: 17
        }
        rng_get_and_update_state_thunk {
          dest_buffer { offset: 16 size: 16 buffer_allocation_index: 0 }
          delta: -131072
        }
      )pb");

  std::vector<BufferAllocation> allocations = {
      BufferAllocation(/*index=*/0, /*size=*/64, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Thunk> thunk,
      DeserializeThunkProto(proto, allocations, /*hlo_module=*/nullptr,
                            kTestPlatformName,
                            se::TargetGpuComputeCapability()));
  ASSERT_EQ(thunk->kind(), Thunk::kRngGetAndUpdateState);
  const auto* rng_thunk =
      dynamic_cast<const RngGetAndUpdateStateThunk*>(thunk.get());
  ASSERT_NE(rng_thunk, nullptr);
  EXPECT_EQ(rng_thunk->delta(), -131072);
  EXPECT_EQ(rng_thunk->dest(),
            BufferAllocation::Slice(&allocations[0], 16, 16));
  EXPECT_NE(rng_thunk->rng_state(), nullptr);

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip, thunk->ToProto());
  EXPECT_THAT(round_trip, ::tsl::proto_testing::EqualsProto(proto));
}

void CheckRngGetAndUpdateStateSharingAcrossContainers(
    const std::optional<GpuTopology>& topology) {
  // Build one ThunkSequenceProto holding RngGetAndUpdateStateThunk instances at
  // top level and nested inside SequentialThunk, WhileThunk, ConditionalThunk,
  // AsyncStartThunk, CollectiveGroupThunk, and DynamicSliceFusionThunk.
  ThunkSequenceProto seq_proto = tsl::proto_testing::ParseTextProtoOrDie<
      ThunkSequenceProto>(
      R"pb(
        thunks {
          thunk_info { profile_annotation: "top_0" thunk_id: 1 }
          rng_get_and_update_state_thunk {
            dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
            delta: 10
          }
        }
        thunks {
          thunk_info { profile_annotation: "seq" thunk_id: 2 }
          sequential_thunk {
            thunks {
              thunk_info { profile_annotation: "in_seq" thunk_id: 3 }
              rng_get_and_update_state_thunk {
                dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                delta: 20
              }
            }
          }
        }
        thunks {
          thunk_info { profile_annotation: "while" thunk_id: 4 }
          while_thunk {
            condition_result_buffer_index {
              offset: 0
              size: 1
              buffer_allocation_index: 1
            }
            condition_thunk_sequence {
              thunks {
                thunk_info { profile_annotation: "in_while_cond" thunk_id: 5 }
                rng_get_and_update_state_thunk {
                  dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                  delta: 30
                }
              }
            }
            body_thunk_sequence {
              thunks {
                thunk_info { profile_annotation: "in_while_body" thunk_id: 6 }
                rng_get_and_update_state_thunk {
                  dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                  delta: 40
                }
              }
            }
          }
        }
        thunks {
          thunk_info { profile_annotation: "cond" thunk_id: 7 }
          conditional_thunk {
            branch_index_buffer {
              shape { element_type: S32 }
              slice { offset: 0 size: 4 buffer_allocation_index: 2 }
            }
            branch_thunks {
              thunks {
                thunk_info { profile_annotation: "in_cond_b0" thunk_id: 8 }
                rng_get_and_update_state_thunk {
                  dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                  delta: 50
                }
              }
            }
            branch_thunks {
              thunks {
                thunk_info { profile_annotation: "in_cond_b1" thunk_id: 9 }
                rng_get_and_update_state_thunk {
                  dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                  delta: 60
                }
              }
            }
          }
        }
        thunks {
          thunk_info { profile_annotation: "async_start" thunk_id: 10 }
          async_start_thunk {
            async_execution_id: 1
            thunks {
              thunks {
                thunk_info { profile_annotation: "in_async" thunk_id: 11 }
                rng_get_and_update_state_thunk {
                  dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                  delta: 70
                }
              }
            }
            computation_stream_id: 0
          }
        }
        thunks {
          thunk_info { profile_annotation: "async_done" thunk_id: 12 }
          async_done_thunk { async_execution_id: 1 }
        }
        thunks {
          thunk_info { profile_annotation: "group" thunk_id: 13 }
          collective_group_thunk {
            thunk_kind: THUNK_KIND_GROUP
            thunks {
              thunk_info { profile_annotation: "in_group" thunk_id: 14 }
              rng_get_and_update_state_thunk {
                dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                delta: 80
              }
            }
          }
        }
        thunks {
          thunk_info { profile_annotation: "dsf" thunk_id: 15 }
          dynamic_slice_fusion_thunk {
            embedded_thunks {
              thunks {
                thunk_info { profile_annotation: "in_dsf" thunk_id: 16 }
                rng_get_and_update_state_thunk {
                  dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
                  delta: 90
                }
              }
            }
            slice_allocations { index: 0 size: 16 color: 0 }
          }
        }
        thunks {
          thunk_info { profile_annotation: "top_last" thunk_id: 17 }
          rng_get_and_update_state_thunk {
            dest_buffer { offset: 0 size: 16 buffer_allocation_index: 0 }
            delta: 100
          }
        }
      )pb");

  std::vector<BufferAllocation> allocations = {
      BufferAllocation(/*index=*/0, /*size=*/16, /*color=*/0),
      BufferAllocation(/*index=*/1, /*size=*/1, /*color=*/0),
      BufferAllocation(/*index=*/2, /*size=*/4, /*color=*/0),
  };

  auto collect_rng_thunks = [](const ThunkSequence& seq) {
    std::vector<const RngGetAndUpdateStateThunk*> result;
    auto visit = [&](const Thunk* thunk) {
      if (thunk->kind() == Thunk::kRngGetAndUpdateState) {
        result.push_back(dynamic_cast<const RngGetAndUpdateStateThunk*>(thunk));
      }
      if (thunk->kind() == Thunk::kDynamicSliceFusion) {
        const auto* dsf = dynamic_cast<const DynamicSliceFusionV2Thunk*>(thunk);
        if (dsf != nullptr) {
          for (const std::unique_ptr<Thunk>& emb : dsf->thunks()) {
            emb->Walk([&](const Thunk* inner) {
              if (inner->kind() == Thunk::kRngGetAndUpdateState) {
                result.push_back(
                    dynamic_cast<const RngGetAndUpdateStateThunk*>(inner));
              }
            });
          }
        }
      }
    };
    for (const std::unique_ptr<Thunk>& top : seq) {
      top->Walk(visit);
    }
    return result;
  };

  ASSERT_OK_AND_ASSIGN(
      ThunkSequence seq_a,
      DeserializeThunkSequenceProto(seq_proto, allocations,
                                    /*hlo_module=*/nullptr, kTestPlatformName,
                                    se::GpuComputeCapability(), topology));
  ASSERT_OK_AND_ASSIGN(
      ThunkSequence seq_b,
      DeserializeThunkSequenceProto(seq_proto, allocations,
                                    /*hlo_module=*/nullptr, kTestPlatformName,
                                    se::GpuComputeCapability(), topology));

  std::vector<const RngGetAndUpdateStateThunk*> rng_a =
      collect_rng_thunks(seq_a);
  std::vector<const RngGetAndUpdateStateThunk*> rng_b =
      collect_rng_thunks(seq_b);
  ASSERT_EQ(rng_a.size(), 10);
  ASSERT_EQ(rng_b.size(), 10);

  std::shared_ptr<RngState> shared_a = rng_a[0]->rng_state();
  std::shared_ptr<RngState> shared_b = rng_b[0]->rng_state();
  ASSERT_NE(shared_a, nullptr);
  ASSERT_NE(shared_b, nullptr);
  EXPECT_NE(shared_a, shared_b);

  absl::uint128 expected = RngState::kInitialValue;
  for (const RngGetAndUpdateStateThunk* t : rng_a) {
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->rng_state(), shared_a);
    EXPECT_THAT(
        t->rng_state()->GetAndUpdateState(/*device_ordinal=*/0, t->delta()),
        absl_testing::IsOkAndHolds(expected));
    expected += static_cast<uint64_t>(t->delta());
  }
  // sum(10, 20, ..., 100) = 550.
  EXPECT_EQ(expected, RngState::kInitialValue + 550ULL);

  // Second deserialized sequence has an independent counter still at init.
  for (const RngGetAndUpdateStateThunk* t : rng_b) {
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->rng_state(), shared_b);
  }
  EXPECT_THAT(shared_b->GetAndUpdateState(/*device_ordinal=*/0, /*delta=*/0),
              absl_testing::IsOkAndHolds(RngState::kInitialValue));
}

TEST(ThunkProtoDeserializationTest,
     RngGetAndUpdateStateSharesStateAcrossContainersWithTopology) {
  CheckRngGetAndUpdateStateSharingAcrossContainers(SingleDeviceGpuTopology());
}

TEST(ThunkProtoDeserializationTest,
     RngGetAndUpdateStateSharesStateAcrossContainersWithoutTopology) {
  // Covers legacy AOT protos serialized before gpu_topology existed.
  CheckRngGetAndUpdateStateSharingAcrossContainers(std::nullopt);
}

}  // namespace

}  // namespace xla::gpu
