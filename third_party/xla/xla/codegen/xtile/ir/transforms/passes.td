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

include "mlir/Pass/PassBase.td"

def VerifyLegalXTileOpsPass : Pass<"xtile-verify-legal-ops", "mlir::ModuleOp"> {
  let summary = "Verify that all ops in the module are legal";

  let description = [{
    This pass verifies that all ops in the module are legal, which is defined as
    the ops that are supported by all of the XTile backends.
  }];

}

def ConvertElementwise0DTensorToScalarPass
    : Pass<"convert-elementwise-0d-tensor-to-scalar"> {
  let summary = "Lowers 0D tensors of elementwise ops to scalars.";

  let dependentDialects = [
    "mlir::tensor::TensorDialect",
  ];
}

def LegalizeUnsignedIntegersAsSignlessPass
    : Pass<"legalize-unsigned-integers-as-signless"> {
  let summary = "Legalizes unsigned integers as signless.";
}

def StablehloLowerToArithPass : Pass<"stablehlo-lower-to-arith"> {
  let summary = "Lowers certain stablehlo ops to arith ops.";
  let description = [{
    This pass lowers stablehlo ops to arith ops.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

def ExpandXtileComplexOpsPass : Pass<"expand-xtile-complex-ops", "mlir::ModuleOp"> {
  let summary = "Expand complex ops to operate on floats.";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::memref::MemRefDialect",
    "mlir::tensor::TensorDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

def LegalizeI1StoragePass
    : Pass<"xtile-legalize-i1-storage", "mlir::ModuleOp"> {
  let summary = "Lowers i1 memref tile accesses to byte-addressed i8 storage.";
  let description = [{
    Rewrites `i1` `memref` arguments on `xtile.entry_func` and results of
    `xtile.select_buffer` to byte-addressed `i8` storage (zero for `false`,
    non-zero for `true`), and converts between `i8` storage and `i1` tile values
    at `xtile.extract` and `xtile.insert`.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "xla::xtile::XTileDialect",
  ];
}

def LowerConcatenatePass : Pass<"xtile-lower-concatenate"> {
  let summary = "Lowers xtile.concatenate to control flow over its branches.";
  let description = [{
    Replaces every `xtile.concatenate` with control flow over its branches. When
    a tile is guaranteed not to cross an internal operand boundary, emits a
    chain of nested `scf.if` ops so only the single branch containing the tile
    offset is evaluated. Otherwise emits guarded `scf.if` ops for each
    overlapping branch and combines their in-range lanes with `arith.select`.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::scf::SCFDialect",
    "mlir::stablehlo::StablehloDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def LowerBatchPass : Pass<"xtile-lower-batch", "mlir::ModuleOp"> {
  let summary = "Lowers xtile.batch regions by vectorizing ops across the batch dimension.";
  let description = [{
    Lowers `xtile.batch` regions innermost-first by prepending the batch
    dimension to dependent operations inside the body and lifting batched
    `xtile.extract` / `xtile.gather` ops into `xtile.gather`.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::stablehlo::StablehloDialect",
    "mlir::tensor::TensorDialect",
    "xla::XlaDialect",
    "xla::xtile::XTileDialect",
  ];
}
