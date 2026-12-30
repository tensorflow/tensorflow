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

#include <optional>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/SMLoc.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpDefinition.h"  // IWYU pragma: keep
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"

namespace mlir::triton::xla {

static mlir::ParseResult parseI64ArrayAttr(mlir::AsmParser& parser,
                                           mlir::DenseI64ArrayAttr& array) {
  array = mlir::dyn_cast_or_null<mlir::DenseI64ArrayAttr>(
      mlir::DenseI64ArrayAttr::parse(parser, mlir::Type{}));
  if (!array) {
    return mlir::failure();
  }
  return mlir::success();
}

template <typename EnumT, typename SymbolizeFn>
static mlir::ParseResult parseOptionalEnumParam(mlir::AsmParser& parser,
                                                llvm::SMLoc kw_loc,
                                                llvm::StringRef name,
                                                SymbolizeFn symbolize,
                                                std::optional<EnumT>& out) {
  if (out.has_value()) {
    parser.emitError(kw_loc, "duplicate '") << name << "' parameter";
    return mlir::failure();
  }
  llvm::SMLoc val_loc = parser.getCurrentLocation();
  StringAttr value_str;
  if (parser.parseAttribute(value_str)) {
    return mlir::failure();
  }
  std::optional<EnumT> value = symbolize(value_str.getValue());
  if (!value.has_value()) {
    parser.emitError(val_loc, "invalid ") << name << ": " << value_str;
    return mlir::failure();
  }
  out = *value;
  return mlir::success();
}

Attribute TmaDescriptorAttr::parse(mlir::AsmParser& parser, mlir::Type) {
  int element_byte_size;
  DenseI64ArrayAttr global_shape, tile_shape, tile_strides, layout;

  if (parser.parseLess() || parser.parseKeyword("global_shape") ||
      parser.parseEqual() || parseI64ArrayAttr(parser, global_shape) ||
      parser.parseComma() || parser.parseKeyword("tile_shape") ||
      parser.parseEqual() || parseI64ArrayAttr(parser, tile_shape) ||
      parser.parseComma() || parser.parseKeyword("tile_strides") ||
      parser.parseEqual() || parseI64ArrayAttr(parser, tile_strides) ||
      parser.parseComma() || parser.parseKeyword("layout") ||
      parser.parseEqual() || parseI64ArrayAttr(parser, layout) ||
      parser.parseComma() || parser.parseKeyword("element_byte_size") ||
      parser.parseEqual() || parser.parseInteger(element_byte_size)) {
    return {};
  }

  std::optional<SwizzleMode> swizzle_mode;
  std::optional<FloatOobFill> float_oob_fill;
  while (mlir::succeeded(parser.parseOptionalComma())) {
    llvm::SMLoc kw_loc = parser.getCurrentLocation();
    llvm::StringRef keyword;
    if (parser.parseKeyword(&keyword) || parser.parseEqual()) {
      return {};
    }
    if (keyword == "swizzle_mode") {
      if (mlir::failed(parseOptionalEnumParam(
              parser, kw_loc, keyword,
              [](llvm::StringRef s) { return symbolizeSwizzleMode(s); },
              swizzle_mode))) {
        return {};
      }
    } else if (keyword == "float_oob_fill") {
      if (mlir::failed(parseOptionalEnumParam(
              parser, kw_loc, keyword,
              [](llvm::StringRef s) { return symbolizeFloatOobFill(s); },
              float_oob_fill))) {
        return {};
      }
    } else {
      parser.emitError(kw_loc, "unknown parameter '")
          << keyword << "' in tma_descriptor";
      return {};
    }
  }

  if (parser.parseGreater()) {
    return {};
  }

  SwizzleModeAttr swizzle_mode_attr =
      swizzle_mode ? SwizzleModeAttr::get(parser.getContext(), *swizzle_mode)
                   : nullptr;
  return TmaDescriptorAttr::get(
      parser.getContext(), global_shape.asArrayRef(), tile_shape.asArrayRef(),
      tile_strides.asArrayRef(), layout.asArrayRef(), element_byte_size,
      swizzle_mode_attr, float_oob_fill.value_or(FloatOobFill::kNone));
}

void TmaDescriptorAttr::print(mlir::AsmPrinter& printer) const {
  printer << "<global_shape = [";
  llvm::interleaveComma(getGlobalShape(), printer);
  printer << "], tile_shape = [";
  llvm::interleaveComma(getTileShape(), printer);
  printer << "], tile_strides = [";
  llvm::interleaveComma(getTileStrides(), printer);
  printer << "], layout = [";
  llvm::interleaveComma(getLayout(), printer);
  printer << "], element_byte_size = " << getElementByteSize();
  if (getSwizzleMode()) {
    printer << ", swizzle_mode = \""
            << stringifySwizzleMode(getSwizzleMode().getValue()) << "\"";
  }
  if (getFloatOobFill() != FloatOobFill::kNone) {
    printer << ", float_oob_fill = \""
            << stringifyFloatOobFill(getFloatOobFill()) << "\"";
  }
  printer << ">";
}

}  // namespace mlir::triton::xla
