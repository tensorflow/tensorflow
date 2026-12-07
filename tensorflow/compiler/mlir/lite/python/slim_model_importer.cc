/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/compiler/mlir/lite/python/slim_model_importer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#endif

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/IR/AsmState.h"  // from @llvm-project
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/IR/Location.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/IR/SymbolTable.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/Parser/Parser.h"  // from @llvm-project
#include "mlir/Pass/PassManager.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/transforms/Passes.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/stablehlo/transforms/stablehlo_passes.h"

namespace tensorflow {
namespace {

using ::mlir::ModuleOp;
using ::mlir::OwningOpRef;
using ::mlir::func::FuncOp;

// An open `params.bin`, read with positional reads (`pread` / `ReadFile`)
// straight into the destination buffers.
//
// Do not read it with an unbuffered `std::ifstream`: libc++ releases without a
// `basic_filebuf::xsgetn` override (e.g. the one linked into the TF pip wheels)
// split each large read into 4-byte `read` syscalls.
struct WeightsFile {
  int fd;                        // Owned by the caller, which closes it.
  llvm::sys::fs::file_t handle;  // Native handle for `fd`; not owned.
  uint64_t size;
};

absl::Status ReadFileSlice(const WeightsFile& file, char* dst, size_t count,
                           uint64_t offset) {
  size_t total_read = 0;
  while (total_read < count) {
    llvm::Expected<size_t> num_read = llvm::sys::fs::readNativeFileSlice(
        file.handle,
        llvm::MutableArrayRef<char>(dst + total_read, count - total_read),
        offset + total_read);
    if (!num_read) {
      return absl::InternalError(absl::StrCat(
          "Failed to read ", count - total_read,
          " bytes from weights file at offset ", offset + total_read, ": ",
          llvm::toString(num_read.takeError())));
    }
    if (*num_read == 0) {
      return absl::InternalError(absl::StrCat(
          "Unexpected end of weights file at offset ", offset + total_read));
    }
    total_read += *num_read;
  }
#if defined(__linux__)
  if (count >= (1ULL << 20)) {
    posix_fadvise(file.fd, static_cast<off_t>(offset),
                  static_cast<off_t>(count), POSIX_FADV_DONTNEED);
  }
#endif
  return absl::OkStatus();
}

absl::Status InjectMappedArg(FuncOp func, int arg_idx, size_t offset,
                             const WeightsFile& weights_file,
                             llvm::DenseMap<uint64_t, mlir::Attribute>& cache) {
  if (arg_idx < 0 || arg_idx >= (int)func.getNumArguments()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Argument index out of bounds: arg_idx=", arg_idx,
                     ", func.getNumArguments()=", func.getNumArguments(),
                     ", func=", func.getSymName().str()));
  }
  mlir::BlockArgument arg = func.getArgument(arg_idx);
  auto shaped_type = mlir::dyn_cast<mlir::ShapedType>(arg.getType());
  if (!shaped_type || !shaped_type.hasStaticShape()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Argument ", arg_idx, " in function '", func.getSymName().str(),
        "' must have a statically shaped type for weight injection."));
  }

  mlir::Attribute attr;
  auto it = cache.find(offset);
  if (it != cache.end()) {
    attr = it->second;
  } else {
    size_t num_elements = shaped_type.getNumElements();
    size_t bit_width = shaped_type.getElementTypeBitWidth();
    size_t packed_bytes = (num_elements * bit_width + 7) / 8;
    if (offset + packed_bytes > weights_file.size) {
      return absl::InvalidArgumentError("Weight offset out of bounds.");
    }

    if (num_elements > 64) {
      auto blob = mlir::HeapAsmResourceBlob::allocate(
          packed_bytes, /*align=*/64, /*dataIsMutable=*/true);
      absl::Status status =
          ReadFileSlice(weights_file, const_cast<char*>(blob.getData().data()),
                        packed_bytes, offset);
      if (!status.ok()) return status;
      std::string blob_name = absl::StrCat("dense_resource_off_", offset);
      attr = mlir::DenseResourceElementsAttr::get(shaped_type, blob_name,
                                                  std::move(blob));
    } else {
      std::vector<char> small_buf(packed_bytes);
      absl::Status status =
          ReadFileSlice(weights_file, small_buf.data(), packed_bytes, offset);
      if (!status.ok()) return status;
      attr = mlir::DenseElementsAttr::getFromRawBuffer(
          shaped_type, llvm::ArrayRef<char>(small_buf.data(), packed_bytes));
    }
    cache[offset] = attr;
  }

  mlir::OpBuilder builder(func.getContext());
  builder.setInsertionPointToStart(&func.getBody().front());
  auto constant =
      builder.create<mlir::stablehlo::ConstantOp>(func.getLoc(), attr);
  arg.replaceAllUsesWith(constant);
  return absl::OkStatus();
}

absl::Status InjectWeights(ModuleOp module, const WeightsFile& weights_file,
                           const llvm::json::Object& metadata) {
  llvm::DenseMap<uint64_t, mlir::Attribute> cache;

  const auto* signatures = metadata.getObject("signatures");
  if (!signatures) {
    return absl::InvalidArgumentError("Metadata JSON missing 'signatures'.");
  }

  for (const auto& sig : *signatures) {
    std::string sig_name = sig.first.str();
    const auto* args = sig.second.getAsArray();
    if (!args) continue;

    auto func = module.lookupSymbol<FuncOp>(sig_name);
    if (!func) {
      LOG(WARNING) << "Function " << sig_name << " not found in module.";
      continue;
    }

    std::vector<int> args_to_erase;
    for (const auto& arg_val : *args) {
      const auto* arg_obj = arg_val.getAsObject();
      if (!arg_obj) continue;

      std::optional<int> arg_index = arg_obj->getInteger("arg_index");
      std::optional<int64_t> offset = arg_obj->getInteger("offset");

      if (arg_index && offset) {
        absl::Status status =
            InjectMappedArg(func, *arg_index, static_cast<size_t>(*offset),
                            weights_file, cache);
        if (!status.ok()) return status;
        args_to_erase.push_back(*arg_index);
      }
    }

    std::sort(args_to_erase.begin(), args_to_erase.end());
    args_to_erase.erase(std::unique(args_to_erase.begin(), args_to_erase.end()),
                        args_to_erase.end());
    for (auto it = args_to_erase.rbegin(); it != args_to_erase.rend(); ++it) {
      (void)func.eraseArgument(*it);
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<OwningOpRef<ModuleOp>> LoadSlimModel(
    absl::string_view model_dir, mlir::MLIRContext* context) {
  llvm::SmallString<128> metadata_path_buf(
      llvm::StringRef(model_dir.data(), model_dir.size()));
  llvm::sys::path::append(metadata_path_buf, "weights_metadata.json");
  std::string metadata_path = std::string(metadata_path_buf.str());
  auto buffer_or_err = llvm::MemoryBuffer::getFile(metadata_path);
  if (!buffer_or_err) {
    return absl::NotFoundError(
        absl::StrCat("Failed to read metadata file: ", metadata_path));
  }
  std::string json_data = buffer_or_err.get()->getBuffer().str();
  auto json_val = llvm::json::parse(json_data);
  if (!json_val) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to parse metadata JSON: ",
                     llvm::toString(json_val.takeError())));
  }
  const auto* metadata_obj = json_val->getAsObject();
  if (!metadata_obj) {
    return absl::InvalidArgumentError("Metadata root must be a JSON object.");
  }

  OwningOpRef<ModuleOp> combined_module =
      ModuleOp::create(mlir::UnknownLoc::get(context));
  mlir::OpBuilder combined_builder(combined_module->getBodyRegion());
  combined_module.get()->setAttr("tf_saved_model.semantics",
                                 mlir::UnitAttr::get(context));

  const auto* signatures = metadata_obj->getObject("signatures");
  if (!signatures) {
    return absl::InvalidArgumentError("Metadata JSON missing 'signatures'.");
  }

  for (const auto& sig : *signatures) {
    std::string sig_name = sig.first.str();
    llvm::SmallString<128> mlirbc_path_buf(
        llvm::StringRef(model_dir.data(), model_dir.size()));
    llvm::sys::path::append(mlirbc_path_buf, absl::StrCat(sig_name, ".mlirbc"));
    std::string mlirbc_path = std::string(mlirbc_path_buf.str());

    mlir::ParserConfig config(context);
    auto module = mlir::parseSourceFile<ModuleOp>(mlirbc_path, config);
    if (!module) {
      return absl::InternalError(absl::StrCat("Failed to parse ", mlirbc_path));
    }

    mlir::PassManager pm(context);
    pm.addPass(mlir::odml::CreateDropShapeAssertionsPass());
    pm.addPass(mlir::odml::CreateLegalizeVhloQuantCustomCallsPass());
    // Upgrade VHLO to the current version, then legalize to StableHLO.
    mlir::stablehlo::createStablehloDeserializePipeline(pm);
    if (mlir::failed(pm.run(*module))) {
      return absl::InternalError("Failed to legalize VHLO to StableHLO.");
    }

    FuncOp main_func = module->lookupSymbol<FuncOp>("main");
    if (!main_func) {
      module->walk([&](FuncOp func) {
        if (func.getSymName() == "main") {
          main_func = func;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
    }

    if (!main_func) {
      return absl::InvalidArgumentError(
          absl::StrCat("Could not find 'main' function for signature '",
                       sig_name, "' in ", mlirbc_path));
    }

    mlir::SymbolTable sym_table(*module);
    llvm::SmallVector<FuncOp, 4> funcs_to_move;
    for (auto func : module->getOps<FuncOp>()) {
      funcs_to_move.push_back(func);
    }
    for (auto func : funcs_to_move) {
      if (func == main_func) {
        if (func.getSymName() != sig_name) {
          if (mlir::failed(sym_table.rename(func, sig_name))) {
            return absl::InternalError("Failed to rename main function.");
          }
        }
        func->setAttr("sym_visibility",
                      combined_builder.getStringAttr("public"));
      } else {
        std::string new_name =
            absl::StrCat(sig_name, "_", func.getSymName().str());
        if (func.getSymName() != new_name) {
          if (mlir::failed(sym_table.rename(func, new_name))) {
            return absl::InternalError("Failed to rename helper function.");
          }
        }
        func->setAttr("sym_visibility",
                      combined_builder.getStringAttr("private"));
      }
    }
    for (auto func : funcs_to_move) {
      func->remove();
      combined_module->getBody()->push_back(func);
    }
  }

  llvm::SmallString<128> weights_path_buf(
      llvm::StringRef(model_dir.data(), model_dir.size()));
  llvm::sys::path::append(weights_path_buf, "params.bin");
  std::string weights_path = std::string(weights_path_buf.str());
  int weights_fd = -1;
  if (!llvm::sys::fs::openFileForRead(weights_path, weights_fd)) {
    absl::Status status = [&]() -> absl::Status {
      llvm::sys::fs::file_status weights_status;
      if (std::error_code ec =
              llvm::sys::fs::status(weights_fd, weights_status)) {
        return absl::InternalError(
            absl::StrCat("Failed to determine size of weights file '",
                         weights_path, "': ", ec.message()));
      }
      WeightsFile weights_file{weights_fd,
                               llvm::sys::fs::convertFDToNativeFile(weights_fd),
                               weights_status.getSize()};
      return InjectWeights(*combined_module, weights_file, *metadata_obj);
    }();
#if defined(__linux__)
    posix_fadvise(weights_fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    (void)llvm::sys::Process::SafelyCloseFileDescriptor(weights_fd);
    if (!status.ok()) return status;
  }

  const auto* sig_inputs = metadata_obj->getObject("signature_inputs");
  const auto* sig_outputs = metadata_obj->getObject("signature_outputs");

  for (auto func : combined_module.get().getOps<FuncOp>()) {
    std::string sig_name = func.getName().str();
    if (!signatures || !signatures->get(sig_name)) continue;
    func->setAttr("tf_saved_model.exported_names",
                  combined_builder.getArrayAttr(
                      {combined_builder.getStringAttr(sig_name)}));

    std::vector<std::string> arg_names;
    arg_names.reserve(func.getNumArguments());
    const llvm::json::Array* custom_arg_names = nullptr;
    if (sig_inputs) custom_arg_names = sig_inputs->getArray(sig_name);

    for (int i = 0; i < func.getNumArguments(); ++i) {
      std::string arg_name;
      if (custom_arg_names && i < custom_arg_names->size()) {
        if (auto str_val = (*custom_arg_names)[i].getAsString()) {
          arg_name = str_val->str();
        }
      }
      if (arg_name.empty()) {
        arg_name = absl::StrCat("args_", i);
      }
      arg_names.push_back(arg_name);
      func.setArgAttr(i, "tf_saved_model.index_path",
                      combined_builder.getArrayAttr(
                          {combined_builder.getStringAttr(arg_name)}));
    }

    std::vector<std::string> res_names;
    res_names.reserve(func.getNumResults());
    const llvm::json::Array* custom_res_names = nullptr;
    if (sig_outputs) custom_res_names = sig_outputs->getArray(sig_name);

    for (int i = 0; i < func.getNumResults(); ++i) {
      std::string res_name;
      if (custom_res_names && i < custom_res_names->size()) {
        if (auto str_val = (*custom_res_names)[i].getAsString()) {
          res_name = str_val->str();
        }
      }
      if (res_name.empty()) {
        res_name = absl::StrCat("output_", i);
      }
      res_names.push_back(res_name);
      func.setResultAttr(i, "tf_saved_model.index_path",
                         combined_builder.getArrayAttr(
                             {combined_builder.getStringAttr(res_name)}));
    }

    std::vector<std::string> entry_input_names;
    entry_input_names.reserve(arg_names.size());
    for (const auto& arg_name : arg_names) {
      entry_input_names.push_back(absl::StrCat(sig_name, "_", arg_name));
    }
    std::vector<std::string> entry_output_names;
    entry_output_names.reserve(res_names.size());
    for (const auto& res_name : res_names) {
      entry_output_names.push_back(
          absl::StrCat(sig_name, "_", res_name, "_output"));
    }
    std::string inputs_str = absl::StrJoin(entry_input_names, ",");
    std::string outputs_str = absl::StrJoin(entry_output_names, ",");
    llvm::SmallVector<mlir::NamedAttribute, 2> entry_function_attrs;
    entry_function_attrs.push_back(combined_builder.getNamedAttr(
        "inputs", combined_builder.getStringAttr(inputs_str)));
    entry_function_attrs.push_back(combined_builder.getNamedAttr(
        "outputs", combined_builder.getStringAttr(outputs_str)));
    func->setAttr("tf.entry_function",
                  combined_builder.getDictionaryAttr(entry_function_attrs));
  }

  return combined_module;
}

}  // namespace tensorflow
