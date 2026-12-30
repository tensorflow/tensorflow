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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_IR_TRITON_XLA_ATTRS_TD_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_IR_TRITON_XLA_ATTRS_TD_

include "triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "xla/backends/gpu/codegen/triton/ir/triton_xla_dialect.td"

class TTXLA_Attr<string name, list<Trait> traits = []> :
      AttrDef<XlaTritonDialect, name, traits> {
}

def XLAGPU_SwizzleMode :
  I32EnumAttr<"SwizzleMode", "tensor map swizzle mode",
    [
      I32EnumAttrCase<"kNone", 0, "none">,
      I32EnumAttrCase<"k32b", 1, "32b">,
      I32EnumAttrCase<"k64b", 2, "64b">,
      I32EnumAttrCase<"k128b", 3, "128b">,
    ]> {
  let cppNamespace = "::mlir::triton::xla";
  let genSpecializedAttr = 0;
}

def XLAGPU_SwizzleModeAttr : EnumAttr<XlaTritonDialect, XLAGPU_SwizzleMode, "swizzle_mode"> {
  let assemblyFormat = "$value";
}

def XLAGPU_FloatOobFill :
  I32EnumAttr<"FloatOobFill", "tensor map float out-of-bounds fill mode",
    [
      I32EnumAttrCase<"kNone", 0, "none">,
      I32EnumAttrCase<"kNanRequestZeroFma", 1, "nan_request_zero_fma">,
    ]> {
  let cppNamespace = "::mlir::triton::xla";
  let genSpecializedAttr = 0;
}

def XLA_TmaDescriptorAttr : TTXLA_Attr<"TmaDescriptor"> {
  let summary = "Contains the necessary data to generate TMA descriptors.";
  let mnemonic = "tma_descriptor";
  let parameters = (ins
    ArrayRefParameter<"int64_t", "">:$global_shape,
    ArrayRefParameter<"int64_t", "">:$tile_shape,
    ArrayRefParameter<"int64_t", "">:$tile_strides,
    ArrayRefParameter<"int64_t", "">:$layout,
    "int":$element_byte_size,
    // Swizzle mode corresponds to the enum CUtensorMapSwizzle
    // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g0bc04417bd8ce2c64d204bc3cbc25b58
    OptionalParameter<"SwizzleModeAttr", "swizzle mode">:$swizzle_mode,
    // Float out-of-bounds fill corresponds to CUtensorMapFloatOOBfill.
    DefaultValuedParameter<"::mlir::triton::xla::FloatOobFill",
                           "::mlir::triton::xla::FloatOobFill::kNone",
                           "float out-of-bounds fill">:$float_oob_fill
  );
  let hasCustomAssemblyFormat = 1;
  let builders = [
      AttrBuilder<(ins
            "ArrayRef<int64_t>":$global_shape,
            "ArrayRef<int64_t>":$tile_shape,
            "ArrayRef<int64_t>":$tile_strides,
            "ArrayRef<int64_t>":$layout,
            "int":$element_byte_size,
            CArg<"::mlir::triton::xla::FloatOobFill",
                 "::mlir::triton::xla::FloatOobFill::kNone">:$float_oob_fill), [{
            // Swizzle mode is decided later in the pipeline than these TMA
            // descriptors are first created. Set it to nullptr here.
            return $_get(context, global_shape, tile_shape, tile_strides,
              layout, element_byte_size, /*swizzle_mode=*/nullptr,
              float_oob_fill);
      }]>
  ];
}

def TTXLA_ComparatorEnum : I32Enum<"Comparator",
    "A comparison operator for instructions.",
    [
      I32EnumCase<"EQ", 0, "equal_to">,
      I32EnumCase<"LT", 1, "less_than">,
      I32EnumCase<"LE", 2, "less_than_or_equal_to">,
      I32EnumCase<"GT", 3, "greater_than">,
      I32EnumCase<"GE", 4, "greater_than_or_equal_to">,
      // Extend if required.
    ]> {
  let cppNamespace = "::mlir::triton::xla";
}
def TTXLA_ComparatorAttr : EnumAttr<XlaTritonDialect, TTXLA_ComparatorEnum, ""> {
  let assemblyFormat = "$value";
}

def TTXLA_BarrierModeEnum : I32EnumAttr<"BarrierMode",
    "Synchronization mode for triton_xla.block_barrier.",
    [
      I32EnumAttrCase<"kSymmetric", 0, "symmetric">,
      I32EnumAttrCase<"kConsumerSymmetric", 1, "consumer_symmetric">,
      I32EnumAttrCase<"kProducerSymmetric", 2, "producer_symmetric">,
      I32EnumAttrCase<"kPairwiseSymmetric", 3, "pairwise_symmetric">,
    ]> {
  let cppNamespace = "::mlir::triton::xla";
  let genSpecializedAttr = 0;
}
def TTXLA_BarrierModeAttr
    : EnumAttr<XlaTritonDialect, TTXLA_BarrierModeEnum, "barrier_mode"> {
  let assemblyFormat = "`<` $value `>`";
}

#endif // XLA_BACKENDS_GPU_CODEGEN_TRITON_IR_TRITON_XLA_ATTRS_TD_
