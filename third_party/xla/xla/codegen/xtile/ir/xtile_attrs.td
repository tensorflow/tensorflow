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

#ifndef XLA_CODEGEN_XTILE_IR_XTILE_ATTRS
#define XLA_CODEGEN_XTILE_IR_XTILE_ATTRS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "xla/codegen/xtile/ir/xtile_dialect.td"

class XTile_Attr<string name, list<Trait> traits = []> :
      AttrDef<XTileDialect, name, traits> {
}

def XTile_LayoutAttr : XTile_Attr<"Layout", [
    DeclareAttrInterfaceMethods<MemRefLayoutAttrInterface>]> {
  let mnemonic = "layout";
  let parameters = (ins "::mlir::DenseI64ArrayAttr":$minor_to_major);
  let assemblyFormat = "`<` $minor_to_major `>`";
  let extraClassDeclaration = [{
    mlir::LogicalResult verifyLayout(
        mlir::ArrayRef<int64_t> shape, mlir::function_ref<mlir::InFlightDiagnostic()> emit_error) const;
    mlir::LogicalResult getStridesAndOffset(
        mlir::ArrayRef<int64_t> shape, mlir::SmallVectorImpl<int64_t>& strides, int64_t& offset) const;
  }];
}

def XTile_CollectiveStrategy : I32EnumAttr<
    "CollectiveStrategy",
    "Collective kernel emission strategy.",
    [
      I32EnumAttrCase<"kOneShot", 0, "one_shot">,
      I32EnumAttrCase<"kTwoShot", 1, "two_shot">,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::xla::xtile";
}

def XTile_CollectiveStrategyAttr :
    EnumAttr<XTileDialect, XTile_CollectiveStrategy, "collective_strategy"> {
  let assemblyFormat = "`<` $value `>`";
}

def XTile_BarrierMode : I32EnumAttr<
    "BarrierMode",
    "Which programs a barrier syncs with (see triton_xla.block_barrier).",
    [
      I32EnumAttrCase<"kSymmetric", 0, "symmetric">,
      I32EnumAttrCase<"kConsumerSymmetric", 1, "consumer_symmetric">,
      I32EnumAttrCase<"kProducerSymmetric", 2, "producer_symmetric">,
      I32EnumAttrCase<"kPairwiseSymmetric", 3, "pairwise_symmetric">,
    ]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::xla::xtile";
}

def XTile_BarrierModeAttr :
    EnumAttr<XTileDialect, XTile_BarrierMode, "barrier_mode"> {
  let assemblyFormat = "`<` $value `>`";
}

#endif // XLA_CODEGEN_XTILE_IR_XTILE_ATTRS
