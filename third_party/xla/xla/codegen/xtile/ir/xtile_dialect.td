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

#ifndef XLA_CODEGEN_XTILE_IR_XTILE_DIALECT
#define XLA_CODEGEN_XTILE_IR_XTILE_DIALECT

include "mlir/IR/DialectBase.td"

def XTileDialect : Dialect {
  let name = "xtile";
  let description = [{
    This dialect contains ops required for lowering HLO to LLVM.
  }];
  let cppNamespace = "::xla::xtile";

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::complex::ComplexDialect",
    "mlir::memref::MemRefDialect",
    "mlir::tensor::TensorDialect",
    "mlir::stablehlo::StablehloDialect",
    "mlir::scf::SCFDialect",
    "mlir::vector::VectorDialect",
  ];

  let useDefaultAttributePrinterParser = 1;
  let useStrictPropertiesInAssemblyFormat = 1;
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 1;
}

#endif // XLA_CODEGEN_XTILE_IR_XTILE_DIALECT
