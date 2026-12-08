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
#ifndef XLA_SERVICE_GPU_FUSIONS_MLIR_OPS
#define XLA_SERVICE_GPU_FUSIONS_MLIR_OPS

include "mlir/Dialect/GPU/IR/GPUBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/CallInterfaces.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
// Needed for TypesMatchWith traits to synthesize InferTypeOpInterface and
// result-type-inferred Op::create builders.
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_dialect.td"

class XLAGPU_Op<string mnemonic, list<Trait> traits = []> :
      Op<XlaGpuDialect, mnemonic, traits> {
}

def XLAGPU_AllocateSharedOp : XLAGPU_Op<"allocate_shared", [
      DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>
  ]> {
  let summary = "Allocates a shared memory tile.";

  let description = [{
    Allocates a shared memory tensor. The tensor is shared among all threads in
    a block.

    ```mlir
    %shared = xla_gpu.allocate_shared : tensor<32x32xf32>
    ```
  }];

  let results = (outs Res<AnyStaticShapeTensor, "", [MemAlloc]>:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

def XLAGPU_SyncThreadsOp : XLAGPU_Op<"sync_threads", [
   DestinationStyleOpInterface,
   TypesMatchWith<"result type matches type of dest",
                   "operands", "results", "$_self">,
   DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>
  ]> {
  let summary = "Synchronizes threads.";

  let description = [{
    Synchronizes threads, taking any number of distributed tensors and returning
    the synchronized state.
  }];

  let arguments = (ins
    Variadic<AnyRankedTensor>:$operands,
    DefaultValuedAttr<GPU_BarrierScopeAttr,
      "::mlir::gpu::BarrierScope::Workgroup">:$scope
  );
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let extraClassDeclaration = [{
    mlir::MutableOperandRange getDpsInitsMutable() {
      return getOperandsMutable();
    }
  }];

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "::mlir::TypeRange":$results, "::mlir::ValueRange":$operands,
               CArg<"::mlir::gpu::BarrierScope",
                    "::mlir::gpu::BarrierScope::Workgroup">:$scope), [{
      $_state.addOperands(operands);
      $_state.addTypes(results);
      $_state.getOrAddProperties<Properties>().scope =
          ::mlir::gpu::BarrierScopeAttr::get($_builder.getContext(), scope);
    }]>,
    OpBuilder<(ins "::mlir::ValueRange":$operands,
               CArg<"::mlir::gpu::BarrierScope",
                    "::mlir::gpu::BarrierScope::Workgroup">:$scope), [{
      build($_builder, $_state, ::mlir::TypeRange(operands), operands, scope);
    }]>
  ];

  let assemblyFormat = "(`scope` $scope^)? $operands attr-dict `:` type($operands)";
}

def XLAGPU_DsmemExtractOp : XLAGPU_Op<"dsmem_extract", [
    // Not Pure: guarded DSMEM reads must not be speculatively hoisted.
    NoMemoryEffect,
    TypesMatchWith<"result type matches tensor element type",
                   "tensor", "result",
                   "mlir::cast<mlir::ShapedType>($_self).getElementType()">
  ]> {
  let summary = "Extracts an element from a peer CTA's shared memory tensor.";
  let description = [{
    Reads an element at CTA-local index `$local_index` from the 1D
    shared-memory tensor `$tensor` residing in cluster CTA `$cta_rank` via
    distributed shared memory (DSMEM).

    ```mlir
    %val = xla_gpu.dsmem_extract %shared[%cta_rank, %local_idx]
        : tensor<1024xf32>
    ```
  }];

  let arguments = (ins AnyStaticShapeTensor:$tensor,
                       Index:$cta_rank,
                       Index:$local_index);
  let results = (outs AnyType:$result);

  let hasVerifier = 1;
  let assemblyFormat = [{
    $tensor `[` $cta_rank `,` $local_index `]` attr-dict `:` type($tensor)
  }];
}

def XLAGPU_DsmemInsertOp : XLAGPU_Op<"dsmem_insert", [
    // No `NoMemoryEffect`: peer-CTA writes are observable across the cluster
    // even if this CTA does not consume the returned tensor token.
    DestinationStyleOpInterface,
    TypesMatchWith<"result type matches dest type",
                   "dest", "result", "$_self">,
    TypesMatchWith<"scalar type matches dest element type",
                   "dest", "scalar",
                   "mlir::cast<mlir::ShapedType>($_self).getElementType()">
  ]> {
  let summary = "Inserts an element into a peer CTA's shared memory tensor.";
  let description = [{
    Writes `$scalar` at CTA-local index `$local_index` into the 1D
    shared-memory tensor `$dest` residing in cluster CTA `$cta_rank` via
    distributed shared memory (DSMEM), returning the updated tensor token.

    ```mlir
    %updated = xla_gpu.dsmem_insert %val into %shared[%cta_rank, %local_idx]
        : tensor<1024xf32>
    ```
  }];

  let arguments = (ins AnyType:$scalar,
                       AnyStaticShapeTensor:$dest,
                       Index:$cta_rank,
                       Index:$local_index);
  let results = (outs AnyStaticShapeTensor:$result);

  let extraClassDeclaration = [{
    mlir::MutableOperandRange getDpsInitsMutable() { return getDestMutable(); }
  }];

  let hasVerifier = 1;
  let assemblyFormat = [{
    $scalar `into` $dest `[` $cta_rank `,` $local_index `]` attr-dict `:` type($dest)
  }];
}

def XLAGPU_ShuffleReduceOp : XLAGPU_Op<"shuffle_reduce",
    [Pure,  CallOpInterface,
     TypesMatchWith<"result type matches type of operands",
                     "operands", "results", "$_self">]> {
  let summary = "Performs a full warp shuffle and reduces the values";
  let description = [{
    This op performs a full warp shuffle and reduces the results using the given
    function. The function is invoked with the operands from the low lanes,
    followed by the operands from the high lanes. For example:

    ```
    %result:2 = xla_gpu.shuffle_reduce (%in0, %in1) to 16 combiner=@argmax
    ```

    Will perform shuffles with distance 16, 8, 4, 2 and 1, and will invoke
    @argmax five times. The first invocations will be

    ```
    @argmax(%in0[i], %in1[i], %in0[16+i], %in1[16+i])
    ```
  }];
  let builders = [
    OpBuilder<(ins "mlir::func::FuncOp":$combiner, "mlir::ValueRange":$operands, "int64_t":$max_distance), [{
      $_state.addOperands(operands);
      $_state.addAttribute("combiner", mlir::SymbolRefAttr::get(combiner));
      $_state.addAttribute("max_distance",
          mlir::IntegerAttr::get(
              mlir::IntegerType::get(combiner.getContext(), 64),
              max_distance));
      $_state.addTypes(combiner.getFunctionType().getResults());
    }]>];
  let arguments = (ins FlatSymbolRefAttr:$combiner,
                   Variadic<AnyType>:$operands,
                   I64Attr:$max_distance);
  let results = (outs Variadic<AnyType>:$results);

  let extraClassDeclaration = [{
    mlir::CallInterfaceCallable getCallableForCallee() {
      return (*this)->getAttrOfType<mlir::SymbolRefAttr>("combiner");
    }
    operand_range getArgOperands() {
      return getOperands();
    }
    mlir::MutableOperandRange getArgOperandsMutable() {
      return getOperandsMutable();
    }
    void setCalleeFromCallable(mlir::CallInterfaceCallable callee) {
      (*this)->setAttr("reducer", ::llvm::cast<mlir::SymbolRefAttr>(callee));
    }
    mlir::Attribute removeArgAttrsAttr() { return nullptr; }
    mlir::Attribute removeResAttrsAttr() { return nullptr; }
    mlir::ArrayAttr getArgAttrsAttr() { return nullptr; }
    mlir::ArrayAttr getResAttrsAttr() { return nullptr; }
    void setArgAttrsAttr(mlir::ArrayAttr) { return; }
    void setResAttrsAttr(mlir::ArrayAttr) { return; }
  }];
  let hasCustomAssemblyFormat = 1;
}

def PdlWaitOp : XLAGPU_Op<"pdl_wait", []> {
  let summary = "Waits for upstream dependencies.";
}

def PdlLaunchDependentsOp : XLAGPU_Op<"pdl_launch_dependents", []> {
  let summary = "Triggers programmatic dependent launch.";
}

#endif // XLA_SERVICE_GPU_FUSIONS_MLIR_OPS
