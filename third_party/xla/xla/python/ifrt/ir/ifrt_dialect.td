/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_PYTHON_IFRT_IR_IFRT_DIALECT_TD_
#define XLA_PYTHON_IFRT_IR_IFRT_DIALECT_TD_

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/DialectBase.td"
include "xla/python/ifrt/ir/ifrt_interfaces.td"

//===---------------------------------------------------------------------------
// Dialect
//===---------------------------------------------------------------------------

def Ifrt_Dialect : Dialect {
  let name = "ifrt";
  let summary = "IFRT dialect";
  let cppNamespace = "::xla::ifrt";
  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let hasOperationAttrVerify = 1;
  let hasRegionArgAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 1;
}

//===---------------------------------------------------------------------------
// Attributes
//===---------------------------------------------------------------------------

def Ifrt_DevicesAttr : AttrDef<Ifrt_Dialect, "IfrtDevices"> {
  let mnemonic = "devices";
  let summary = "Represents a list of logical device ids.";
  let description = [{
    Logical device ids are 0-based indices within a list of concrete devices
    an IFRT module is compiled for. These ids are logical in order to
    ensure that an IFRT IR module is hermetically specified, and thus can
    be compiled for different concrete device ids without modifications.
  }];

  let parameters = (ins ArrayRefParameter<"int">:$ids);
  let assemblyFormat = "`[` $ids `]`";

  let returnType = "::llvm::ArrayRef<int>";
  let convertFromStorage = "$_self";
  let constBuilderCall = "$_builder.getAttr<::xla::ifrt::IfrtDevicesAttr>($0)";

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    operator ::llvm::ArrayRef<int>() const;
  }];
}

def Ifrt_ShardingParameter :
    AttrOrTypeParameter<"::xla::ifrt::ShardingParam", ""> {
  let parser = "::xla::ifrt::ShardingParam::Parse($_parser)";
}

def Ifrt_ShardingParamAttr : AttrDef<Ifrt_Dialect, "IfrtShardingParam", [
    DeclareAttrInterfaceMethods<Ifrt_ShardingAttrInterface>
]> {
  let mnemonic = "sharding_param";
  let summary = "ShardingParam as an attribute.";

  let parameters = (ins Ifrt_ShardingParameter:$sharding);
  let assemblyFormat = "`<` $sharding `>`";

  let genVerifyDecl = 1;
}

def Ifrt_UnspecifiedShardingAttr : AttrDef<Ifrt_Dialect,
    "IfrtUnspecifiedSharding", [
      DeclareAttrInterfaceMethods<Ifrt_ShardingAttrInterface>
]> {
  let mnemonic = "sharding_unspecified";
  let summary = "Attribute to be used when sharding is unspecified.";

  let parameters = (ins);
  let assemblyFormat = "";

  let genVerifyDecl = 1;
}

def Ifrt_IntervalAttr : AttrDef<Ifrt_Dialect, "IfrtInterval"> {
  let mnemonic = "interval";
  let description = [{
    Half-open interval attribute using the Python slice format
    `[start:end:step]`. Reverse iteration is not supported for simplicity.
    Therefore, `start` and `end` must be zero or positive, and `step`
    must be positive.
  }];

  let parameters = (ins "int":$start, "int":$end, "int":$step);

  let assemblyFormat = "`[`$start `:` $end `:` $step`]`";

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    int size() const;
  }];
}

def Ifrt_MappingAttr : AttrDef<Ifrt_Dialect, "IfrtMapping"> {
  let mnemonic = "mapping";
  let summary = "Mapping between from shards interval to shards interval.";

  let parameters = (ins
     Ifrt_IntervalAttr:$from_shards,
     Ifrt_IntervalAttr:$to_shards);

  let assemblyFormat = "`<` $from_shards `to` $to_shards `>`";

  let genVerifyDecl = 1;
}

def Ifrt_MappingAttrArrayAttr :
  TypedArrayAttrBase<Ifrt_MappingAttr, "mappings array attribute"> {
  string cppType = "::mlir::ArrayAttr";
}

def Ifrt_ArrayMappingAttr : AttrDef<Ifrt_Dialect, "IfrtArrayMapping"> {
  let mnemonic = "array_mapping";
  let description = [{
    Mapping of shards from an input array to an output array. The shards are
    chosen from input array with index `in_array_index` and are used to assemble
    the output array with index `out_array_index`.
  }];

  let parameters = (ins
    "int32_t":$in_array_index,
    "int32_t":$out_array_index,
    Ifrt_MappingAttrArrayAttr:$mappings);

  let assemblyFormat = "`<`$in_array_index`,` $out_array_index`,` $mappings`>`";

  let genVerifyDecl = 1;
}

def Ifrt_ArrayMappingAttrArrayAttr :
  TypedArrayAttrBase<Ifrt_ArrayMappingAttr, "array mappings array attribute"> {
  let constBuilderCall = "::mlir::ArrayAttr::get($_builder.getContext(), $0)";
}

def Ifrt_IoAliasesAttr : TypedArrayAttrBase<
    ConfinedAttr<DenseI32ArrayAttr, [DenseArrayCount<2>]>,
    "Array of pairs of aliased input/output indices">;

//===---------------------------------------------------------------------------
// Types
//===---------------------------------------------------------------------------

def Ifrt_ArrayType : TypeDef<Ifrt_Dialect, "IfrtArray"> {
  let mnemonic = "array";
  let summary = [{
    An Ifrt array sharded on a set of devices.

    `sharding_attr` must be an `IfrtShardingParamAttr` or
    `IfrtUnspecifiedShardingAttr`.

    Both `memory_kind` and `layout` are optional in assembly syntax and are
    canonicalized on construction to non-null, untyped `mlir::StringAttr`
    values:
    - `memory_kind`: defaults to the IFRT default memory kind (`"device"`) when
      omitted. Empty strings are rejected.
    - `layout`: defaults to `"default"` (device default layout) when omitted.
      Allowed values are:
      - `"default"`: the device default layout is used.
      - `"auto"`: the layout will be determined by the compiler. It is only
        allowed on arrays that are input or output of an `ifrt.Call`,
        `ifrt.CallLoadedExecutable`, or `ifrt.LoadedExecutable` op.
      - A canonical user-specified XLA layout string with zero
        `dynamic_shape_metadata_prefix_bytes` (e.g., `"{0,1}"`; non-canonical
        spellings such as `"{0, 1}"` or `"{0,1:S(0)}"` are rejected).
  }];

  let parameters = (ins
    "::mlir::RankedTensorType":$shape,
    "::xla::ifrt::IfrtShardingAttrInterface":$sharding_attr,
    Ifrt_DevicesAttr:$devices_attr,
    "::mlir::StringAttr":$memory_kind_attr,
    "::mlir::StringAttr":$layout_attr);

  let skipDefaultBuilders = 1;

  let builders = [
    TypeBuilder<(ins
      "::mlir::RankedTensorType":$shape,
      "::xla::ifrt::IfrtShardingAttrInterface":$sharding_attr,
      "::xla::ifrt::IfrtDevicesAttr":$devices_attr,
      "::mlir::StringAttr":$memory_kind_attr,
      "::mlir::StringAttr":$layout_attr)>
  ];

  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    // Forwards `getChecked` calls with convertible argument types (e.g.,
    // `nullptr` or concrete `IfrtShardingAttrInterface` subclasses) through
    // canonicalization instead of `Base::getChecked`. Uses
    // copy-list-initialization so explicit constructors such as
    // `Interface(mlir::Attribute)` are rejected at compile time.
    template <typename ShapeT, typename ShardingT, typename DevicesT,
              typename MemoryKindT, typename LayoutT>
    static IfrtArrayType getChecked(
        ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
        ::mlir::MLIRContext* context, ShapeT shape, ShardingT sharding_attr,
        DevicesT devices_attr, MemoryKindT memory_kind_attr,
        LayoutT layout_attr) {
      return getChecked(emitError, context, {shape}, {sharding_attr},
                        {devices_attr}, {memory_kind_attr}, {layout_attr});
    }
    // Get logical device ids from `devices_attr`.
    ::llvm::ArrayRef<int> getDevices() const;
    // Get the memory kind from `memory_kind_attr`.
    ::xla::ifrt::MemoryKind MemoryKind() const;
    // Get the layout mode from `layout_attr`.
    ::xla::LayoutMode LayoutMode() const;
    // Computes the per-shard local shape from `shape` and `sharding_attr`.
    ::absl::StatusOr<::llvm::SmallVector<int64_t>> LocalShape() const;
    // Returns true if this array type and `other` have the same memory kind.
    bool HasSameMemoryKind(::xla::ifrt::IfrtArrayType other) const;
    // Returns true if this array type and `other` have the same canonical
    // `xla::LayoutMode`. Verified `IfrtArrayType`s reject non-canonical layout
    // strings and non-zero `dynamic_shape_metadata_prefix_bytes`, so canonical
    // attribute equality matches `xla::Layout::operator==`.
    bool HasSameLayout(::xla::ifrt::IfrtArrayType other) const;
    // Returns true if `memory_kind_attr` is the default IFRT memory kind.
    bool HasDefaultMemoryKind() const;
    // Returns true if `layout_attr` is the default layout mode (`"default"`).
    bool HasDefaultLayout() const;
  }];
}

def Ifrt_ControlType : TypeDef<Ifrt_Dialect, "IfrtControl"> {
  let mnemonic = "control";
  let summary = [{
    Represents execution dependency.

    When an op takes a control as argument, it will not be scheduled for
    execution before the op emitting the control has finished execution.
  }];
}

def Ifrt_TokenType : TypeDef<Ifrt_Dialect, "IfrtToken"> {
  let mnemonic = "token";
  let summary = [{
    Represents a dummy that can be used to create artificial data-dependencies
    between operations.
  }];
}

def Ifrt_StringType : TypeDef<Ifrt_Dialect, "IfrtString"> {
  let mnemonic = "string";
  let summary = [{
    Represents a string element type.
  }];
}

def Ifrt_BytesType : TypeDef<Ifrt_Dialect, "IfrtBytes"> {
  let mnemonic = "bytes";
  let summary = [{
    Represents an arbitrary-bytes element type.
  }];
}

#endif  // XLA_PYTHON_IFRT_IR_IFRT_DIALECT_TD_
