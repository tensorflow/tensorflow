/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

// This is the legalization pattern definition file for TF to XLA.

include "mlir/IR/OpBase.td"
include "mlir/Dialect/Func/IR/FuncOps.td"
include "stablehlo/dialect/ChloOps.td"
include "stablehlo/dialect/StablehloOps.td"
include "tensorflow/compiler/mlir/tensorflow/ir/tf_ops.td"
include "mhlo/IR/hlo_ops.td"  // for hlo_utils.td

def GetHLOAxisFromTFAxisVariadic : NativeCodeCall<
  "GetHLOAxisFromTFAxis("
  "$0, llvm::cast<RankedTensorType>((*$1.begin()).getType()).getRank(), "
  "&$_builder)">;

def CastElementsToI64Elements : NativeCodeCall<[{
  llvm::cast<mlir::DenseIntElementsAttr>(hlo::convertElementsAttr(
    llvm::cast<ElementsAttr>($0), $_builder.getIntegerType(64)))
  }]>;

def CastElementsToI64Array : NativeCodeCall<[{
  ToDenseI64ArrayAttr(
    llvm::cast<mlir::DenseIntElementsAttr>(hlo::convertElementsAttr(
      llvm::cast<ElementsAttr>($0), $_builder.getIntegerType(64))), &$_builder)
  }]>;

def ConstDefaultResultAccuracyAttr :
  ConstantAttr<StableHLO_ResultAccuracyAttr, "::mlir::stablehlo::ResultAccuracyMode::DEFAULT">;

//===----------------------------------------------------------------------===//
// Assert op pattern.
//===----------------------------------------------------------------------===//

// HLO and XLA doesn't support Assertions.
def LowerAssert : Pattern<(TF_AssertOp $condition, $data, $summarize), []>;

//===----------------------------------------------------------------------===//
// Binary op patterns.
//===----------------------------------------------------------------------===//

class DirectBinaryPat<Op FromOp, Op ToOp>
  : Pat<(FromOp AnyTensor:$l, AnyTensor:$r),
        (ToOp $l, $r, (BinBroadcastDimensions $l, $r))>;

foreach fromToBinPair = [[TF_AddV2Op, CHLO_BroadcastAddOp],
                         [TF_ModOp, CHLO_BroadcastRemOp],
                         [TF_MulOp, CHLO_BroadcastMulOp],
                         [TF_SubOp, CHLO_BroadcastSubOp]] in
  def : DirectBinaryPat<fromToBinPair[0], fromToBinPair[1]>;

def Get2DTransposePerm: NativeCodeCall<
  "Get2DTransposePerm($0, &$_builder)">;

def : Pat<(TF_RiscAddOp $l, $r), (StableHLO_AddOp $l, $r)>;

def : Pat<(TF_RiscDotOp $a, $b, $transpose_a, $transpose_b),
          (StableHLO_DotOp
          (TF_TransposeOp $a, (TF_ConstOp (Get2DTransposePerm $transpose_a))),
          (TF_TransposeOp $b, (TF_ConstOp (Get2DTransposePerm $transpose_b))),
          /*precision_config=*/(NullArrayAttr))>;

//===----------------------------------------------------------------------===//
// Concat op patterns.
//===----------------------------------------------------------------------===//

def OneElementAttrPred
  : CPred<"llvm::cast<ElementsAttr>($_self).getShapedType().getNumElements() == 1">;

def OneElementAttr
  : ElementsAttrBase<And<[ElementsAttr.predicate, OneElementAttrPred]>,
                     "Scalar ElementsAttr">;

def HasRankedFirstOperand
  : Constraint<CPred<"llvm::isa<RankedTensorType>((*$0.begin()).getType())">>;

def : Pat<(TF_ConcatV2Op $inputs, (ConstantLikeMatcher OneElementAttr:$axis)),
          (StableHLO_ConcatenateOp $inputs,
            (GetHLOAxisFromTFAxisVariadic $axis, $inputs)),
          [(HasRankedFirstOperand $inputs)]>;

//===----------------------------------------------------------------------===//
// CrossReplicaSum op patterns.
//===----------------------------------------------------------------------===//

def : Pat<(TF_CrossReplicaSumOp $input, (ConstantLikeMatcher ElementsAttr:$group_assignment)),
          (StableHLO_CrossReplicaSumOp $input,
            (CastElementsToI64Elements $group_assignment))>;

//===----------------------------------------------------------------------===//
// Identity, ZerosLike, and OnesLike op patterns.
//===----------------------------------------------------------------------===//

foreach src = [TF_IdentityOp, TF_StopGradientOp, TF__EagerConstOp] in
  def : Pat<(src $op), (replaceWithValue $op)>;

def : Pat<(TF_ZerosLikeOp AnyTensor:$arg),
          (StableHLO_ConstantLike<"0"> $arg)>;

def : Pat<(TF_OnesLikeOp AnyTensor:$arg),
          (StableHLO_ConstantLike<"1"> $arg)>;

//===----------------------------------------------------------------------===//
// Select op patterns.
//===----------------------------------------------------------------------===//

def : Pat<(TF_SelectV2Op HLO_Tensor:$pred, HLO_Tensor:$on_true,
           HLO_Tensor:$on_false),
          (CHLO_BroadcastSelectOp $pred, $on_true, $on_false)>;

//===----------------------------------------------------------------------===//
// Unary, Cast, Transpose, and Sign op patterns.
//===----------------------------------------------------------------------===//

foreach Mapping = [
                   [TF_AbsOp, StableHLO_AbsOp],
                   [TF_LogicalNotOp, StableHLO_NotOp],
                  ] in {
  def : Pat<(Mapping[0] HLO_Tensor:$input),
            (Mapping[1] $input)>;
}

def : Pat<(TF_SqrtOp HLO_Tensor:$input),
          (StableHLO_SqrtOp $input, ConstDefaultResultAccuracyAttr)>;

def : Pat<(TF_CastOp $arg, ConstBoolAttrFalse), (StableHLO_ConvertOp $arg)>;

def : Pat<(TF_TransposeOp:$res $arg, (ConstantLikeMatcher ElementsAttr:$permutation)),
          (StableHLO_TransposeOp $arg, (CastElementsToI64Array $permutation))>;

def : Pat<(TF_SignOp $x), (StableHLO_SignOp $x)>;

def : Pat<(TF_ExpandDimsOp:$res HLO_Tensor:$arg, $ignored),
          (StableHLO_ReshapeOp $arg), [(AnyStaticShapeTensor $res)], [],
          (addBenefit 2)>;

//===----------------------------------------------------------------------===//
// PartitionedCall and LegacyCall op patterns.
//===----------------------------------------------------------------------===//

def ArgTypesMatchCallee : Constraint<
    // $0 is a resultset (possibly empty), and $_op isn't assigned. So retrieve
    // the op using the builder.
    CPred<"ArgTypesMatchCallee(&*$_builder.getInsertionPoint(), $1, $2)">>;

foreach callOp = [TF_PartitionedCallOp, TF_StatefulPartitionedCallOp] in {
  def : Pat<(callOp:$op $args,  $args_attrs, $res_attrs, FlatSymbolRefAttr:$f,
             $config, $config_proto, $executor_type),
            (CallOp $f, $args,  $args_attrs, $res_attrs,
             ConstantAttr<UnitAttr, "false">),
          [(ArgTypesMatchCallee $op, $args, $f)]>;
}

// The extra attr on this op is _disable_call_shape_inference, which we ignore
// in the bridge.
def : Pat<(TF_LegacyCallOp:$op $args, $args_attrs, $res_attrs,
           FlatSymbolRefAttr:$f, $attr),
          (CallOp $f, $args, $args_attrs, $res_attrs,
           ConstantAttr<UnitAttr, "false">),
        [(ArgTypesMatchCallee $op, $args, $f)]>;
