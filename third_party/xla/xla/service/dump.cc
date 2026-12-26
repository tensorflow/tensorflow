/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/service/dump.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/const_init.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Transforms/LocationSnapshot.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/text_format.h"
#include "riegeli/bytes/writer.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/runtime/large_hlo_snapshot_serialization/serialization.h"
#include "xla/service/dump_options.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_graph_dumper.h"
#include "xla/service/hlo_proto_util.h"
#include "xla/service/riegeli_file_writer_factory.h"
#include "xla/tsl/lib/io/zlib_compression_options.h"
#include "xla/tsl/lib/io/zlib_outputbuffer.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/file_system_helper.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/util/split_proto/split_hlo_writer.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/lib/scoped_annotation.h"

// BuildData isn't available in OSS.
#if !TSL_IS_IN_OSS
#include "absl/base/builddata.h"
#endif  // TSL_IS_IN_OSS

namespace xla {

static absl::Mutex mu(absl::kConstInit);

// Maps a module's unique ID to a counter indicating how many times we've dumped
// this module during the compilation pipeline.  This lets us keep the filenames
// ordered nicely.
//
// Entries added here leak forever; we have no way to GC them when a module
// dies.  But we only add an entry if dumping is enabled for this module, and
// dumping a module leaks buffer space in stdout or bytes on disk *way* faster
// than this hashtable leaks memory.
static auto& module_id_to_step_number ABSL_GUARDED_BY(mu) =
    *new absl::flat_hash_map<int64_t, int64_t>();

// Maps a module's unique ID to a timestamp indicating when we've first dumped
// this module during the compilation pipeline and when we first started
// compiling this module.  This lets us keep the filenames ordered nicely.
//
// Entries added here leak forever; we have no way to GC them when a module
// dies.  But we only add an entry if dumping is enabled for this module, and
// dumping a module leaks buffer space in stdout or bytes on disk *way* faster
// than this hashtable leaks memory.
static auto& module_id_to_timestamp ABSL_GUARDED_BY(mu) =
    *new absl::flat_hash_map<int64_t, uint64_t>();

int64_t StepNumberForModule(const HloModule& module) {
  absl::MutexLock lock(mu);
  return module_id_to_step_number[module.unique_id()]++;
}

absl::Status CreateDirIfNeeded(absl::string_view dir, tsl::Env* env) {
  static absl::Mutex dir_mu(absl::kConstInit);
  static auto& created_dirs ABSL_GUARDED_BY(dir_mu) =
      *new absl::flat_hash_set<std::string>();
  absl::MutexLock lock(&dir_mu);
  if (created_dirs.contains(dir)) {
    return absl::OkStatus();
  }
  if (!env->IsDirectory(dir).ok()) {
    absl::Status status = env->RecursivelyCreateDir(dir);
    // Another process or external writer can race to create the directory,
    // causing RecursivelyCreateDir to return an error. Check again whether
    // the directory exists.
    if (!status.ok()) {
      status = env->IsDirectory(dir);
      if (!status.ok()) {
        LOG(ERROR) << "Could not create directory: " << dir
                   << ". Error: " << status;
        return status;
      }
    }
  }
  created_dirs.emplace(dir);
  return absl::OkStatus();
}

std::string RenderGraph(absl::string_view label, const HloModule& module,
                        RenderedGraphFormat format,
                        bool show_fusion_subcomputations,
                        const DebugOptions* dump_options) {
  HloRenderOptions hlo_render_options;
  hlo_render_options.show_fusion_subcomputations = show_fusion_subcomputations;
  const DebugOptions& opts =
      dump_options ? *dump_options : module.config().debug_options();
  absl::StatusOr<std::string> rendered_graph = RenderGraph(
      *module.entry_computation(), label, opts, format, hlo_render_options);
  if (rendered_graph.ok()) {
    return std::move(rendered_graph).value();
  }
  return absl::StrFormat("Error rendering graph: %s",
                         rendered_graph.status().ToString());
}

namespace {

using absl::StrCat;
using absl::StrFormat;
using absl::string_view;

static DumpOptions GetDumpOptions(string_view module_name,
                                  const DebugOptions& debug_options) {
  return DumpOptions::Build(debug_options, module_name);
}

static DumpOptions GetDumpOptions(const HloModule& module,
                                  const DebugOptions* override_opts = nullptr) {
  const DebugOptions& debug_options =
      override_opts ? *override_opts : module.config().debug_options();
  return DumpOptions::Build(debug_options, module.name());
}

// Helper class to hold a list of functions that produces data to be written to
// a file in multiple stages, so that we can lower the peak memory usage.
// Ideally we should migrate this whole file to use an I/O stream style API.
class DataProducer {
 public:
  void Append(std::function<std::string()> produce_func) {
    produce_funcs_.push(std::move(produce_func));
  }

  std::function<std::string()> Next() {
    if (produce_funcs_.empty()) {
      return nullptr;
    }
    auto next = std::move(produce_funcs_.front());
    produce_funcs_.pop();
    return next;
  }

 private:
  std::queue<std::function<std::string()>> produce_funcs_;
};

static absl::Status WriteStringToFile(tsl::Env* env, const std::string& fname,
                                      DataProducer& data_producer,
                                      bool compressed) {
  std::unique_ptr<tsl::WritableFile> file;
  ABSL_RETURN_IF_ERROR(env->NewWritableFile(fname, &file));
  if (compressed) {
    auto gz_opts = tsl::io::ZlibCompressionOptions::GZIP();
    tsl::io::ZlibOutputBuffer gz_file(file.get(), gz_opts.input_buffer_size,
                                      gz_opts.output_buffer_size, gz_opts);
    ABSL_RETURN_IF_ERROR(gz_file.Init());
    while (auto next_producer = data_producer.Next()) {
      ABSL_RETURN_IF_ERROR(gz_file.Append(next_producer()));
    }
    return gz_file.Close();
  }
  while (auto next_producer = data_producer.Next()) {
    ABSL_RETURN_IF_ERROR(file->Append(next_producer()));
  }
  return file->Close();
}

static absl::Status WriteStringToFile(tsl::Env* env, const std::string& fname,
                                      absl::string_view data, bool compressed) {
  if (!compressed) {
    return tsl::WriteStringToFile(env, fname, data);
  }
  std::unique_ptr<tsl::WritableFile> file;
  ABSL_RETURN_IF_ERROR(env->NewWritableFile(fname, &file));
  auto gz_opts = tsl::io::ZlibCompressionOptions::GZIP();
  tsl::io::ZlibOutputBuffer gz_file(file.get(), gz_opts.input_buffer_size,
                                    gz_opts.output_buffer_size, gz_opts);
  ABSL_RETURN_IF_ERROR(gz_file.Init());
  ABSL_RETURN_IF_ERROR(gz_file.Append(data));
  return gz_file.Close();
}

static std::optional<std::string> GetDumpFilePath(string_view filename,
                                                  const DumpOptions& opts) {
  if (opts.dumping_to_stdout()) {
    LOG(ERROR) << "Refusing to write " << filename
               << " to stdout. Pass --xla_dump_to=<path> to write to a file.";
    return std::nullopt;
  }

  if (opts.dump_to.empty()) {
    return std::nullopt;
  }

  const std::string& dir = opts.dump_to;
  VLOG(1) << "Dumping " << filename << " to " << dir;

  tsl::Env* env = tsl::Env::Default();
  if (!CreateDirIfNeeded(dir, env).ok()) {
    return std::nullopt;
  }

  // Make sure we are not going to dump more modules than the user has asked.
  if (opts.dump_max_hlo_modules > 0) {
    absl::MutexLock lock(mu);
    if (module_id_to_timestamp.size() >= opts.dump_max_hlo_modules) {
      LOG(ERROR) << "Have already dumped " << module_id_to_timestamp.size()
                 << " modules, more than the limit of "
                 << opts.dump_max_hlo_modules;
      return std::nullopt;
    }
  }

  return tsl::io::JoinPath(dir, SanitizeFileName(std::string(filename)));
}

static std::optional<std::string> DumpToFileInDirImpl(string_view filename,
                                                      string_view contents,
                                                      const DumpOptions& opts,
                                                      bool compress = false) {
  auto file_path = GetDumpFilePath(filename, opts);
  if (!file_path) {
    return std::nullopt;
  }

  auto status =
      WriteStringToFile(tsl::Env::Default(), *file_path, contents, compress);
  if (!status.ok()) {
    LOG(ERROR) << "Could not write XLA debug data to " << *file_path << ": "
               << status;
    return std::nullopt;
  }

  return file_path;
}

static std::optional<std::string> DumpHloModuleRiegeli(
    string_view filename, const HloModule& module, const DumpOptions& opts) {
  auto file_path = GetDumpFilePath(filename, opts);
  if (!file_path) {
    return std::nullopt;
  }

  std::unique_ptr<riegeli::Writer> writer = CreateRiegeliFileWriter(*file_path);
  if (writer == nullptr) {
    return std::nullopt;
  }

  absl::Status status =
      WriteSplitHloProto(MakeHloProto(module), std::move(writer));
  if (!status.ok()) {
    LOG(ERROR) << "Could not write XLA debug data to " << *file_path << ": "
               << status;
    return std::nullopt;
  }
  return file_path;
}

static std::optional<std::string> DumpToFileInDirImpl(
    string_view filename, DataProducer& data_producer, const DumpOptions& opts,
    bool compress = false) {
  auto file_path = GetDumpFilePath(filename, opts);
  if (!file_path) {
    return std::nullopt;
  }

  auto status = WriteStringToFile(tsl::Env::Default(), *file_path,
                                  data_producer, compress);
  if (!status.ok()) {
    LOG(ERROR) << "Could not write XLA debug data to " << *file_path << ": "
               << status;
    return std::nullopt;
  }

  return file_path;
}

static absl::Mutex stdout_dump_mutex(absl::kConstInit);

static std::optional<std::string> DumpToFileInDirOrStdoutImpl(
    string_view filename, string_view contents, const DumpOptions& opts) {
  // Dump to stdout if that's called for.
  if (opts.dumping_to_stdout()) {
    absl::MutexLock lock(stdout_dump_mutex);
    std::cout << "*** Begin " << filename << " ***\n"
              << contents << "\n*** End " << filename << " ***" << std::endl;
    return std::nullopt;
  }

  // Otherwise, dump to a file.
  return DumpToFileInDirImpl(filename, contents, opts);
}

static std::optional<std::string> DumpToFileInDirOrStdoutImpl(
    string_view filename, DataProducer& data_producer,
    const DumpOptions& opts) {
  // Dump to stdout if that's called for.
  if (opts.dumping_to_stdout()) {
    absl::MutexLock lock(stdout_dump_mutex);
    std::cout << "*** Begin " << filename << " ***\n";
    while (auto next_producer = data_producer.Next()) {
      std::cout << next_producer();
    }
    std::cout << "\n*** End " << filename << " ***" << std::endl;
    return std::nullopt;
  }

  // Otherwise, dump to a file.
  return DumpToFileInDirImpl(filename, data_producer, opts);
}

// Returns whether the computation is trivial enough not to warrant dumping.
// Currently skips instructions where the root instruction has only parameters
// as operands AND is not a fusion.
static bool IsTrivial(const HloComputation& computation) {
  const HloInstruction* root = computation.root_instruction();
  return absl::c_all_of(root->operands(),
                        [&](const HloInstruction* op) {
                          return op->opcode() == HloOpcode::kParameter;
                        }) &&
         root->opcode() != HloOpcode::kFusion;
}

// Pool for producing one dump point's output forms concurrently; created
// lazily so compilations that never dump pay nothing.
static tsl::thread::ThreadPool* GetDumpThreadPool() {
  static tsl::thread::ThreadPool* pool = new tsl::thread::ThreadPool(
      tsl::Env::Default(), "xla_dump", /*num_threads=*/8);
  return pool;
}

// Background writer for deferred per-pass HTML dumps. The bytes depend
// only on the captured dot text, so the files are bit-identical; only the
// write time moves. Drained at every named module dump (which every
// compilation performs after its pipelines) and at process exit, but
// deliberately not per pass: that would put one html-write latency on the
// critical path per pipeline.
class AsyncDumpWriter {
 public:
  static AsyncDumpWriter& Get() {
    static AsyncDumpWriter* writer = [] {
      AsyncDumpWriter* w = new AsyncDumpWriter();
      created_.store(w, std::memory_order_release);
      atexit([] { Get().Drain(); });
      return w;
    }();
    return *writer;
  }

  // Cheap no-op when no writer was ever created.
  static void DrainIfCreated() {
    if (AsyncDumpWriter* writer = created_.load(std::memory_order_acquire)) {
      writer->Drain();
    }
  }

  // `cost_bytes` (the captured dot size) bounds the queue's memory.
  void Enqueue(size_t cost_bytes, absl::AnyInvocable<void() &&> write_fn) {
    {
      absl::MutexLock lock(mu_);
      // An oversized item is admitted once the queue is empty, and the
      // writes run on a dedicated pool, so this wait always progresses.
      AdmitArgs args{this, cost_bytes};
      mu_.Await(absl::Condition(&CanAdmit, &args));
      ++pending_;
      pending_bytes_ += cost_bytes;
    }
    // Wrapped in a shared_ptr because ThreadPool::Schedule requires a
    // copyable std::function.
    auto shared_fn =
        std::make_shared<absl::AnyInvocable<void() &&>>(std::move(write_fn));
    pool_.Schedule([this, shared_fn, cost_bytes] {
      std::move (*shared_fn)();
      absl::MutexLock lock(mu_);
      --pending_;
      pending_bytes_ -= cost_bytes;
    });
  }

  void Drain() {
    absl::MutexLock lock(mu_);
    mu_.Await(absl::Condition(
        +[](int64_t* pending) { return *pending == 0; }, &pending_));
  }

 private:
  AsyncDumpWriter()
      : pool_(tsl::Env::Default(), "xla_dump_html", /*num_threads=*/8) {}

  struct AdmitArgs {
    AsyncDumpWriter* writer;
    size_t cost_bytes;
  };

  // Evaluated by Mutex::Await, which holds writer->mu_; the analysis can't
  // see that, hence the annotation.
  static bool CanAdmit(AdmitArgs* args) ABSL_NO_THREAD_SAFETY_ANALYSIS {
    AsyncDumpWriter* w = args->writer;
    if (w->pending_ == 0) {
      return true;
    }
    return w->pending_ < kMaxPendingItems &&
           w->pending_bytes_ + args->cost_bytes <= kMaxPendingBytes;
  }

  // Deep enough not to throttle fast pipelines; bounded in bytes for
  // pipelines dumping huge graphs.
  static constexpr int64_t kMaxPendingItems = 64;
  static constexpr size_t kMaxPendingBytes = size_t{256} << 20;  // 256 MiB

  static std::atomic<AsyncDumpWriter*> created_;

  // Dedicated pool so writes are not starved by dump-point tasks.
  tsl::thread::ThreadPool pool_;
  absl::Mutex mu_;
  int64_t pending_ ABSL_GUARDED_BY(mu_) = 0;
  size_t pending_bytes_ ABSL_GUARDED_BY(mu_) = 0;
};

std::atomic<AsyncDumpWriter*> AsyncDumpWriter::created_{nullptr};

static std::optional<std::string> DumpToFileInDirAsync(string_view filename,
                                                       std::string contents,
                                                       const DumpOptions& opts,
                                                       bool compress = false) {
  auto file_path = GetDumpFilePath(filename, opts);
  if (!file_path) {
    return std::nullopt;
  }

  const size_t cost_bytes = contents.size();
  AsyncDumpWriter::Get().Enqueue(
      cost_bytes,
      [path = *file_path, contents = std::move(contents), compress]() mutable {
        auto status =
            WriteStringToFile(tsl::Env::Default(), path, contents, compress);
        if (!status.ok()) {
          LOG(ERROR) << "Could not write XLA debug data to " << path << ": "
                     << status;
        }
      });

  return file_path;
}

static std::optional<std::string> DumpToFileInDirOrStdoutAsync(
    string_view filename, std::string contents, const DumpOptions& opts) {
  if (opts.dumping_to_stdout()) {
    absl::MutexLock lock(stdout_dump_mutex);
    std::cout << "*** Begin " << filename << " ***\n"
              << contents << "\n*** End " << filename << " ***" << std::endl;
    return std::nullopt;
  }
  return DumpToFileInDirAsync(filename, std::move(contents), opts);
}

// Dumps the html rendering of `module` to `file_name`, deferring the
// wrapping (gzip of the dot) and the write. The dot itself is rendered
// synchronously since it reads the live module.
static std::optional<std::string> DumpHtmlDeferred(
    string_view label, string_view file_name, const HloModule& module,
    bool show_fusion_subcomputations, const DebugOptions& debug_options,
    const DumpOptions& opts) {
  std::optional<std::string> file_path = GetDumpFilePath(file_name, opts);
  if (!file_path) {
    return std::nullopt;
  }
  std::string dot = RenderGraph(label, module, RenderedGraphFormat::kDot,
                                show_fusion_subcomputations, &debug_options);
  std::string title = GraphRenderingTitle(*module.entry_computation());
  const size_t cost_bytes = dot.size() + title.size();
  AsyncDumpWriter::Get().Enqueue(cost_bytes, [dot = std::move(dot),
                                              title = std::move(title),
                                              path = *file_path]() mutable {
    absl::StatusOr<std::string> html = WrapDotInHtml(dot, title);
    // Same error text as the synchronous RenderGraph wrapper.
    std::string contents = html.ok()
                               ? *std::move(html)
                               : absl::StrFormat("Error rendering graph: %s",
                                                 html.status().ToString());
    absl::Status status =
        tsl::WriteStringToFile(tsl::Env::Default(), path, contents);
    if (!status.ok()) {
      LOG(ERROR) << "Could not write XLA debug data to " << path << ": "
                 << status;
    }
  });
  return file_path;
}

// Returns full file paths of all dumps of the module.
// Stage 1: Synchronous in-memory snapshot of all live compiler structures
// (HloModule, BufferAssignment) into owned string buffers.
// Stage 2: Asynchronous file I/O via AsyncDumpWriter.
static std::vector<std::string> DumpHloModuleImpl(
    const HloModule& module, const BufferAssignment* buffer_assn,
    string_view prefix, string_view suffix, const DumpOptions& opts,
    const DebugOptions& debug_options, bool defer_html_writes = false) {
  tsl::profiler::ScopedAnnotation annotation([&] {
    return absl::StrFormat("XlaDumpHloModule:#module=%s,program_id=%d#",
                           module.name(), module.unique_id());
  });
  std::string filename = FilenameFor(module, prefix, suffix);

  // The output forms only read the module, so they run as independent
  // tasks, all joined before returning: callers observe the same files and
  // path order as sequential dumping.
  std::vector<absl::AnyInvocable<std::optional<std::string>() &&>> tasks;

  if (opts.dump_as_text) {
    tasks.push_back([&module, &opts, &filename] {
      return DumpToFileInDirOrStdoutAsync(StrCat(filename, ".txt"),
                                          module.ToString(), opts);
    });
    if (buffer_assn) {
      tasks.push_back(
          [&opts, buffer_assn, &filename]() -> std::optional<std::string> {
            return DumpToFileInDirOrStdoutAsync(
                StrCat(filename, "-buffer-assignment.txt"),
                buffer_assn->ToString(), opts);
          });
      if (debug_options.xla_dump_buffer_assignment_analysis()) {
        tasks.push_back(
            [&opts, buffer_assn, &filename]() -> std::optional<std::string> {
              return DumpToFileInDirOrStdoutAsync(
                  StrCat(filename, "-buffer-assignment-values.txt"),
                  buffer_assn->ValuesToString(), opts);
            });
        tasks.push_back(
            [&opts, buffer_assn, &filename]() -> std::optional<std::string> {
              std::string live_range_str =
                  buffer_assn->HasHloLiveRange()
                      ? buffer_assn->hlo_live_range().ToString()
                      : std::string(
                            "HloLiveRange not available (finalized or "
                            "constructed from proto)");
              return DumpToFileInDirOrStdoutAsync(
                  StrCat(filename, "-live-range.txt"),
                  std::move(live_range_str), opts);
            });
      }
      tasks.push_back(
          [&opts, buffer_assn, &filename]() -> std::optional<std::string> {
            return DumpToFileInDirOrStdoutAsync(
                StrCat(filename, "-memory-usage-report.txt"),
                buffer_assn->MemoryUsageReport(), opts);
          });
    }
  }

  if (opts.dump_as_proto) {
    tasks.push_back([&module, &opts, buffer_assn,
                     &filename]() -> std::optional<std::string> {
      HloProto module_proto = buffer_assn ? MakeHloProto(module, *buffer_assn)
                                          : MakeHloProto(module);
      std::string pb;
      if (!tsl::SerializeToStringDeterministic(module_proto, &pb)) {
        pb = "Failed to serialize HLO module proto.";
      }
      return DumpToFileInDirAsync(
          StrCat(filename,
                 opts.dump_compress_protos ? ".hlo.pb.gz" : ".hlo.pb"),
          std::move(pb), opts, opts.dump_compress_protos);
    });

    if (buffer_assn) {
      tasks.push_back([&opts, buffer_assn,
                       &filename]() -> std::optional<std::string> {
        MemoryUsageReportProto memory_report_proto =
            buffer_assn->GetMemoryUsageReportProto();
        std::string memory_report_pb;
        if (!tsl::SerializeToStringDeterministic(memory_report_proto,
                                                 &memory_report_pb)) {
          memory_report_pb = "Failed to serialize memory usage report proto.";
        }
        return DumpToFileInDirAsync(
            StrCat(filename, opts.dump_compress_protos
                                 ? "-memory-usage-report.pb.gz"
                                 : "-memory-usage-report.pb"),
            std::move(memory_report_pb), opts, opts.dump_compress_protos);
      });
    }
  }

  if (opts.dump_as_riegeli) {
    tasks.push_back([&module, &opts, &filename] {
      return DumpHloModuleRiegeli(StrCat(filename, ".riegeli"), module, opts);
    });
  }

  if (opts.dump_as_dot) {
    tasks.push_back([&module, &debug_options, &opts, &filename] {
      return DumpToFileInDirAsync(
          StrFormat("%s.dot", filename),
          RenderGraph(filename, module, RenderedGraphFormat::kDot,
                      /*show_fusion_subcomputations=*/true, &debug_options),
          opts);
    });
  }

  if (opts.dump_as_html) {
    tasks.push_back([&module, &debug_options, &opts, &filename,
                     defer_html_writes]() -> std::optional<std::string> {
      if (defer_html_writes) {
        return DumpHtmlDeferred(
            filename, StrFormat("%s.html", filename), module,
            /*show_fusion_subcomputations=*/true, debug_options, opts);
      }
      return DumpToFileInDirAsync(
          StrFormat("%s.html", filename),
          RenderGraph(filename, module, RenderedGraphFormat::kHtml,
                      /*show_fusion_subcomputations=*/true, &debug_options),
          opts);
    });
    if (absl::StrContains(filename, kAfterOptimizationsDumpName)) {
      tasks.push_back([&module, &debug_options, &opts, &filename,
                       defer_html_writes]() -> std::optional<std::string> {
        if (defer_html_writes) {
          return DumpHtmlDeferred(
              filename, StrFormat("%s.top_level.html", filename), module,
              /*show_fusion_subcomputations=*/false, debug_options, opts);
        }
        return DumpToFileInDirAsync(
            StrFormat("%s.top_level.html", filename),
            RenderGraph(filename, module, RenderedGraphFormat::kHtml,
                        /*show_fusion_subcomputations=*/false, &debug_options),
            opts);
      });
    }
  }

  if (opts.dump_fusion_visualization) {
    for (const HloComputation* computation :
         module.MakeNonfusionComputations()) {
      if (IsTrivial(*computation)) {
        VLOG(1) << "Skipping computation " << computation->name()
                << " as trivial";
        continue;
      }
      tasks.push_back(
          [&module, &opts, computation]() -> std::optional<std::string> {
            absl::StatusOr<std::string> rendered_graph =
                WrapFusionExplorer(*computation);
            if (!rendered_graph.ok()) {
              VLOG(1) << "Skipping fusion visualization"
                      << " for computation " << computation->name()
                      << " due to: " << rendered_graph.status();
              return std::nullopt;
            }
            return DumpToFileInDirAsync(
                FilenameFor(module, computation->name(), "_fusion.pyz"),
                std::move(*rendered_graph), opts);
          });
    }
  }

  if (opts.dump_fdo_profiles) {
    tasks.push_back([&module, &opts, &filename] {
      return DumpToFileInDirAsync(StrFormat("%s.fdo_profile", filename),
                                  std::string(module.config().fdo_profile()),
                                  opts);
    });
  }

  std::vector<std::optional<std::string>> file_paths;
  if (opts.dumping_to_stdout() || tasks.size() <= 1) {
    // Keeps stdout dumps ordered and skips pool overhead for single files.
    file_paths.reserve(tasks.size());
    for (auto& task : tasks) {
      file_paths.push_back(std::move(task)());
    }
  } else {
    // Pre-sized because tasks finish out of order, each into its own slot.
    file_paths.resize(tasks.size());
    absl::BlockingCounter pending(tasks.size());
    tsl::thread::ThreadPool* pool = GetDumpThreadPool();
    std::optional<std::string>* file_path = file_paths.data();
    for (auto& task : tasks) {
      pool->Schedule([&task, file_path, &pending] {
        *file_path = std::move(task)();
        pending.DecrementCount();
      });
      ++file_path;
    }
    pending.Wait();
  }

  // Special case for rendering graphs as URLs.  We'll dump them to a file
  // because why not, but we always log them to stdout as well.
  if (opts.dump_as_url) {
    std::string url =
        RenderGraph(filename, module, RenderedGraphFormat::kUrl,
                    /*show_fusion_subcomputations=*/true, &debug_options);
    std::cout << filename << " --> " << url << std::endl;
    if (!opts.dumping_to_stdout()) {
      file_paths.push_back(DumpToFileInDirAsync(StrFormat("%s.url", filename),
                                                std::move(url), opts));
    }
  }

  std::vector<std::string> dumped_file_paths;
  for (const std::optional<std::string>& path : file_paths) {
    if (path.has_value()) {
      dumped_file_paths.push_back(*path);
    }
  }
  if (!dumped_file_paths.empty()) {
    LOG_FIRST_N(INFO, 1) << "HloModule dump enabled with path prefix: "
                         << prefix << ", suffix: " << suffix;
    if (opts.dump_max_hlo_modules > 0) {
      absl::MutexLock lock(mu);
      // Try to record the time we dumped this module to keep track of total
      // module count.
      module_id_to_timestamp.try_emplace(module.unique_id(),
                                         tsl::Env::Default()->NowMicros());
    }
  }
  return dumped_file_paths;
}

static void DumpHloModuleMetadata(
    const HloModuleMetadataProto& metadata, const DumpOptions& opts,
    absl::flat_hash_set<int64_t>* dumped_module_ids) {
  // Return if metadata for this module has already been dumped.
  if (!dumped_module_ids->insert(metadata.canonical_module_id()).second) {
    return;
  }
  std::string filename = absl::StrFormat("module_%04d.metadata.textproto",
                                         metadata.canonical_module_id());
  std::string content;
  if (tsl::protobuf::TextFormat::PrintToString(metadata, &content)) {
    DumpToFileInDirAsync(filename, std::move(content), opts);
  } else {
    LOG(ERROR) << "Failed to convert HloModuleMetadataProto to text.";
  }
}

std::vector<std::string> DumpHloModuleIfEnabledImpl(
    const HloModule& module, const BufferAssignment* buffer_assn,
    const DebugOptions* maybe_dump_options, string_view name) {
  const DebugOptions& dump_options = maybe_dump_options
                                         ? *maybe_dump_options
                                         : module.config().debug_options();
  DumpOptions opts = GetDumpOptions(module, maybe_dump_options);
  if (opts.should_dump_module(module.name())) {
    std::vector<std::string> filepaths = DumpHloModuleImpl(
        module, /*buffer_assn=*/buffer_assn,
        TimestampFor(module, &dump_options), name, opts, dump_options);
    std::optional<std::string> maybe_debug_options_filepath =
        DumpNonDefaultDebugOptions(module, kNonDefaultDebugOptionsDumpSuffix,
                                   maybe_dump_options);
    if (maybe_debug_options_filepath.has_value()) {
      filepaths.push_back(*maybe_debug_options_filepath);
    }
    return filepaths;
  }
  return {};
}

}  // namespace

// Get a timestamp which we can use as a filename prefix specific to this
// module.
std::string TimestampFor(const HloModule& module,
                         const DebugOptions* debug_options_override) {
  const DebugOptions& opts = debug_options_override
                                 ? *debug_options_override
                                 : module.config().debug_options();
  if (!opts.xla_dump_include_timestamp()) {
    return "";
  }
  absl::MutexLock lock(mu);
  auto timestamp_emplace = module_id_to_timestamp.try_emplace(
      module.unique_id(), tsl::Env::Default()->NowMicros());
  return std::to_string(timestamp_emplace.first->second);
}

std::string FilenameFor(int unique_id, string_view module_name,
                        string_view prefix, string_view suffix) {
  std::string filename;
  if (!prefix.empty()) {
    absl::StrAppend(&filename, prefix, ".");
  }
  absl::StrAppendFormat(&filename, "module_%04d", unique_id);
  if (!module_name.empty()) {
    absl::StrAppend(&filename, ".", module_name);
  }

#if !TSL_IS_IN_OSS
  absl::string_view cl_number = BuildData::Changelist();
  if (!cl_number.empty()) {
    absl::StrAppend(&filename, ".cl_", cl_number);
  }
#endif  // !TSL_IS_IN_OSS

  absl::StrAppend(&filename, ".", suffix);
  // Skip the module name if the resulting length is too long.
  if (!module_name.empty() && filename.size() > 255) {
    return FilenameFor(unique_id, "", prefix, suffix);
  }

  return SanitizeFileName(std::move(filename));
}

std::string FilenameFor(const HloModule& module, string_view prefix,
                        string_view suffix) {
  return FilenameFor(module.unique_id(), module.name(), prefix, suffix);
}

void DumpToFileInDir(const HloModule& module, string_view file_prefix,
                     string_view file_suffix, string_view contents,
                     const DebugOptions* debug_options_override) {
  DumpToFileInDirImpl(FilenameFor(module, file_prefix, file_suffix), contents,
                      GetDumpOptions(module, debug_options_override));
}

void DumpToFileInDir(const DebugOptions& debug_options,
                     absl::string_view filename, absl::string_view contents) {
  DumpToFileInDirImpl(filename, contents, DumpOptions::Build(debug_options));
}

void DumpToFileInDirAsync(const HloModule& module,
                          absl::string_view file_prefix,
                          absl::string_view file_suffix, std::string contents) {
  DumpToFileInDirAsync(FilenameFor(module, file_prefix, file_suffix),
                       std::move(contents), GetDumpOptions(module));
}

void DrainAsyncDumpWriter() { AsyncDumpWriter::DrainIfCreated(); }

void DumpToFileInDirOrStdout(const HloModule& module, string_view file_prefix,
                             string_view file_suffix, string_view contents) {
  DumpToFileInDirOrStdoutImpl(FilenameFor(module, file_prefix, file_suffix),
                              contents, GetDumpOptions(module));
}

void DumpToFileInDirOrStdout(const DebugOptions& debug_options, int unique_id,
                             string_view module_name, string_view file_prefix,
                             string_view file_suffix, string_view contents) {
  DumpToFileInDirOrStdoutImpl(
      FilenameFor(unique_id, module_name, file_prefix, file_suffix), contents,
      GetDumpOptions(module_name, debug_options));
}

void DumpToFileInDirOrStdout(const HloModule& module, string_view file_prefix,
                             mlir::Operation* op) {
  DumpOptions opts = GetDumpOptions(module);
  if (opts.dumping_to_stdout()) {
    op->print(llvm::outs(), mlir::OpPrintingFlags().useLocalScope());
    llvm::outs() << "\n";
    return;
  }

  mlir::OpPrintingFlags print_flags = mlir::OpPrintingFlags();
  // Enable debug info so that it is easier to see the corresponding HLO node.
  if (file_prefix == "lmhlo") {
    print_flags.enableDebugInfo(/*enable=*/true,
                                /*prettyForm=*/opts.dump_mlir_pretty_form);
  }
  std::string content;
  llvm::raw_string_ostream string_stream(content);
  op->print(string_stream, print_flags);
  DumpToFileInDirOrStdoutImpl(FilenameFor(module, file_prefix, "mlir"), content,
                              opts);
}

void DumpProtobufToFile(const tsl::protobuf::Message& proto,
                        const DebugOptions& debug_options,
                        absl::string_view filename,
                        absl::AnyInvocable<absl::StatusOr<std::string>(
                            tsl::Env*, const tsl::protobuf::Message&)>
                            text_formatter,
                        const DumpOptions* override_opts) {
  DumpOptions opts =
      override_opts ? *override_opts : DumpOptions::Build(debug_options);
  if (opts.dump_to.empty()) {
    return;
  }
  tsl::Env* env = tsl::Env::Default();
  std::string content;
  std::string ext;
  if (opts.dump_as_text) {
    ext = ".txt";
    if (text_formatter) {
      auto written_proto = std::move(text_formatter)(env, proto);
      if (!written_proto.status().ok()) {
        LOG(ERROR) << "Failure with custom proto text formatting function. "
                   << "Could not write XLA data to " << filename << ": "
                   << written_proto.status();
        return;
      }
      content = *std::move(written_proto);
    } else {
      if (!tsl::protobuf::TextFormat::PrintToString(proto, &content)) {
        LOG(ERROR) << "Could not format proto as text for " << filename;
        return;
      }
    }
  } else {
    ext = ".pb";
    if (!proto.SerializeToString(&content)) {
      LOG(ERROR) << "Could not serialize binary proto for " << filename;
      return;
    }
  }
  DumpToFileInDirAsync(absl::StrCat(filename, ext), std::move(content), opts);
}

void DumpPerModuleProtobufToFile(const HloModule& module,
                                 const tsl::protobuf::Message& proto,
                                 const DebugOptions& debug_options,
                                 absl::string_view name,
                                 absl::AnyInvocable<absl::StatusOr<std::string>(
                                     tsl::Env*, const tsl::protobuf::Message&)>
                                     text_formatter) {
  if (!DumpingEnabledForHloModule(module)) {
    return;
  }
  const std::string filename = FilenameFor(module, TimestampFor(module), name);
  DumpOptions opts = GetDumpOptions(module.name(), debug_options);
  DumpProtobufToFile(proto, debug_options, filename, std::move(text_formatter),
                     &opts);
}

void DumpPerExecutionProtobufToFile(
    const HloModule& module, const tsl::protobuf::Message& proto,
    const DebugOptions& debug_options, absl::string_view name,
    absl::AnyInvocable<
        absl::StatusOr<std::string>(tsl::Env*, const tsl::protobuf::Message&)>
        text_formatter) {
  int64_t execution_count = 0;
  {
    static auto& module_id_to_execution_count ABSL_GUARDED_BY(mu) =
        *new absl::flat_hash_map<int64_t, int64_t>();
    absl::MutexLock lock(mu);
    execution_count = module_id_to_execution_count[module.unique_id()]++;
  }

  const std::string filename = FilenameFor(
      module, name, absl::StrFormat("execution_%04d", execution_count));
  DumpOptions opts = GetDumpOptions(module.name(), debug_options);
  DumpProtobufToFile(proto, debug_options, filename, std::move(text_formatter),
                     &opts);
}

std::string GetRepeatedValueAsString(
    const tsl::protobuf::Reflection* reflection,
    const DebugOptions& debug_options,
    const tsl::protobuf::FieldDescriptor* field, int index) {
  switch (field->type()) {
    case tsl::protobuf::FieldDescriptor::TYPE_INT32:
      return std::to_string(
          reflection->GetRepeatedInt32(debug_options, field, index));
    case tsl::protobuf::FieldDescriptor::TYPE_INT64:
      return std::to_string(
          reflection->GetRepeatedInt64(debug_options, field, index));
    case tsl::protobuf::FieldDescriptor::TYPE_UINT32:
      return std::to_string(
          reflection->GetRepeatedUInt32(debug_options, field, index));
    case tsl::protobuf::FieldDescriptor::TYPE_UINT64:
      return std::to_string(
          reflection->GetRepeatedUInt64(debug_options, field, index));
    case tsl::protobuf::FieldDescriptor::TYPE_DOUBLE:
      return std::to_string(
          reflection->GetRepeatedDouble(debug_options, field, index));
    case tsl::protobuf::FieldDescriptor::TYPE_FLOAT:
      return std::to_string(
          reflection->GetRepeatedFloat(debug_options, field, index));
    case tsl::protobuf::FieldDescriptor::TYPE_BOOL:
      return reflection->GetRepeatedBool(debug_options, field, index) ? "true"
                                                                      : "false";
    case tsl::protobuf::FieldDescriptor::TYPE_ENUM:
      return std::string(
          reflection->GetRepeatedEnum(debug_options, field, index)->name());
    case tsl::protobuf::FieldDescriptor::TYPE_STRING:
      return "\"" + reflection->GetRepeatedString(debug_options, field, index) +
             "\"";
    case tsl::protobuf::FieldDescriptor::TYPE_MESSAGE: {
      tsl::protobuf::TextFormat::Printer tsl_printer;
      tsl_printer.SetInitialIndentLevel(1);
      std::string result;
      tsl_printer.PrintToString(
          reflection->GetRepeatedMessage(debug_options, field, index), &result);
      return "{\n" + result + "}";
    }
    default:
      return "Unsupported field type";
  }
}

std::string GetValueAsString(const tsl::protobuf::Reflection* reflection,
                             const DebugOptions& debug_options,
                             const tsl::protobuf::FieldDescriptor* field) {
  // Based on the field type, get the value and convert it to a string
  switch (field->type()) {
    case tsl::protobuf::FieldDescriptor::TYPE_INT32:
      return std::to_string(reflection->GetInt32(debug_options, field));
    case tsl::protobuf::FieldDescriptor::TYPE_INT64:
      return std::to_string(reflection->GetInt64(debug_options, field));
    case tsl::protobuf::FieldDescriptor::TYPE_UINT32:
      return std::to_string(reflection->GetUInt32(debug_options, field));
    case tsl::protobuf::FieldDescriptor::TYPE_UINT64:
      return std::to_string(reflection->GetUInt64(debug_options, field));
    case tsl::protobuf::FieldDescriptor::TYPE_DOUBLE:
      return std::to_string(reflection->GetDouble(debug_options, field));
    case tsl::protobuf::FieldDescriptor::TYPE_FLOAT:
      return std::to_string(reflection->GetFloat(debug_options, field));
    case tsl::protobuf::FieldDescriptor::TYPE_BOOL:
      return reflection->GetBool(debug_options, field) ? "true" : "false";
    case tsl::protobuf::FieldDescriptor::TYPE_ENUM:
      return std::string(reflection->GetEnum(debug_options, field)->name());
    case tsl::protobuf::FieldDescriptor::TYPE_STRING:
      return "\"" + reflection->GetString(debug_options, field) + "\"";
    case tsl::protobuf::FieldDescriptor::TYPE_MESSAGE: {
      tsl::protobuf::TextFormat::Printer tsl_printer;
      tsl_printer.SetSingleLineMode(false);
      std::string result;
      tsl_printer.PrintToString(reflection->GetMessage(debug_options, field),
                                &result);
      return "{\n" + result + "}";
    }
    default:
      return "Unsupported field type";
  }
}

std::string GetNonDefaultDebugOptions(const DebugOptions& debug_options) {
  // Create a default DebugOptions to compare against
  DebugOptions default_options = DefaultDebugOptionsIgnoringFlags();
  std::string non_default_options;

  // Use protobuf reflection to compare fields
  const tsl::protobuf::Descriptor* descriptor = debug_options.GetDescriptor();
  const tsl::protobuf::Reflection* reflection = debug_options.GetReflection();

  // Iterate through all fields
  for (int i = 0; i < descriptor->field_count(); i++) {
    const tsl::protobuf::FieldDescriptor* field = descriptor->field(i);

    if (field->is_repeated()) {
      // Handle repeated fields by comparing the values
      int repeated_count = reflection->FieldSize(debug_options, field);
      int default_count = reflection->FieldSize(default_options, field);

      // Only process if the repeated field has values
      if (repeated_count > 0) {
        std::vector<std::string> debug_values(repeated_count);
        std::vector<std::string> default_values(default_count);

        // Collect all values from debug_options
        for (int j = 0; j < repeated_count; j++) {
          debug_values[j] =
              GetRepeatedValueAsString(reflection, debug_options, field, j);
        }

        // Collect all values from default_options
        for (int j = 0; j < default_count; j++) {
          default_values[j] =
              GetRepeatedValueAsString(reflection, default_options, field, j);
        }

        // Sort both vectors for comparison
        std::sort(debug_values.begin(), debug_values.end());
        std::sort(default_values.begin(), default_values.end());

        // Compare the sorted vectors
        if (debug_values != default_values) {
          // Values differ, append all debug values to output
          for (const auto& value : debug_values) {
            absl::StrAppend(&non_default_options, field->name(), ": ", value,
                            "\n");
          }
        }
      }
      continue;
    }

    // For fields with explicit presence, an explicitly set value where the
    // default is unset is still non-default: unset can mean "automatic", which
    // differs from an explicit value. The reverse (unset in `debug_options`,
    // set in the default) is not reported, so partially populated protos do
    // not spuriously dump default-valued fields.
    const bool presence_differs = field->has_presence() &&
                                  reflection->HasField(debug_options, field) &&
                                  !reflection->HasField(default_options, field);
    if (presence_differs ||
        GetValueAsString(reflection, debug_options, field) !=
            GetValueAsString(reflection, default_options, field)) {
      absl::StrAppend(&non_default_options, field->name(), ": ",
                      GetValueAsString(reflection, debug_options, field), "\n");
    }
  }

  return non_default_options;
}

std::optional<std::string> DumpNonDefaultDebugOptions(
    const HloModule& module, absl::string_view suffix,
    const DebugOptions* dump_options) {
  // Substance of the which-options-have-non-default-values logic always based
  // on the options embedded in the HloModule
  const DebugOptions& debug_options = module.config().debug_options();
  std::string filename = FilenameFor(module, "", suffix);
  std::string nonDefaultDebugOptions = GetNonDefaultDebugOptions(debug_options);
  // Options steering where the dump is actually written to can be overridden
  DumpOptions opts = GetDumpOptions(module, dump_options);
  return DumpToFileInDirAsync(filename, std::move(nonDefaultDebugOptions),
                              opts);
}

std::vector<std::string> DumpHloModuleIfEnabled(
    const HloModule& module, string_view name,
    const DebugOptions* dump_options) {
  return DumpHloModuleIfEnabledImpl(module, /*buffer_assn=*/nullptr,
                                    dump_options, name);
}

std::vector<std::string> DumpHloModuleIfEnabled(
    const HloModule& module, const BufferAssignment& buffer_assn,
    string_view name) {
  return DumpHloModuleIfEnabledImpl(module, &buffer_assn,
                                    /*maybe_dump_options=*/nullptr, name);
}

std::vector<std::string> DumpHloModuleProtoIfEnabled(
    const HloModuleProto& module_proto, absl::string_view name) {
  auto config = xla::HloModule::CreateModuleConfigFromProto(
      module_proto, xla::GetDebugOptionsFromFlags());
  if (!config.ok()) {
    LOG(ERROR) << "Failed to create module config: " << config.status();
    return {};
  }

  auto module_or = xla::HloModule::CreateFromProto(module_proto, *config);
  if (!module_or.ok()) {
    LOG(ERROR) << "Failed to create module from proto: " << module_or.status();
    return {};
  }
  auto module = std::move(*module_or);

  DumpOptions opts = GetDumpOptions(*module);
  if (opts.should_dump_module(module->name())) {
    return DumpHloModuleImpl(*module, /*buffer_assn=*/nullptr,
                             TimestampFor(*module), name, opts,
                             module->config().debug_options());
  }
  return {};
}

void DumpHloConfigIfEnabled(const HloModule& module) {
  if (!module.config().debug_options().xla_dump_full_hlo_config()) {
    return;
  }

  DumpOptions opts = GetDumpOptions(module);
  if (opts.dumping_to_stdout()) {
    VLOG(2) << "Refusing to write HLO config proto for " << module.name()
            << " to stdout. Pass --xla_dump_to=<path> to write to a file.";
    return;
  }
  std::string config_str;
  if (tsl::protobuf::TextFormat::PrintToString(module.config().ToProto(),
                                               &config_str)) {
    std::string filename = FilenameFor(module, "", "config.pbtxt");
    DumpToFileInDirAsync(filename, std::move(config_str), opts);
  } else {
    VLOG(1) << "Failed to convert HloModuleConfig to text. Module: "
            << module.name();
  }
}

bool DumpingEnabledForHloModule(string_view hlo_module_name,
                                const DebugOptions& opts) {
  return DumpOptions::Build(opts).should_dump_module(hlo_module_name);
}

bool DumpingEnabledForHloPass(string_view hlo_pass_name,
                              const DebugOptions& opts) {
  return DumpOptions::Build(opts).should_dump_pass(hlo_pass_name);
}

bool DumpingEnabledForEmitter(string_view emitter_name,
                              const DebugOptions& opts) {
  return DumpOptions::Build(opts).should_dump_emitter(emitter_name);
}

bool DumpingToStdout(const DebugOptions& opts) {
  return DumpOptions::Build(opts).dumping_to_stdout();
}

std::vector<std::string> DumpHloModuleBetweenPassesIfEnabled(
    string_view pipeline_name, string_view before_pass_name,
    string_view after_pass_name, const HloModule& module) {
  DumpOptions opts = GetDumpOptions(module);
  if (!opts.should_dump_module(module.name())) {
    return {};
  }

  if (!opts.should_dump_pass(before_pass_name) &&
      !opts.should_dump_pass(after_pass_name)) {
    return {};
  }

  if (!opts.should_dump_pipeline(pipeline_name)) {
    return {};
  }

  int64_t step_number = StepNumberForModule(module);
  std::string timestamp = TimestampFor(module);

  std::string filename_suffix =
      StrFormat("%04d.%s.after_%s.before_%s", step_number, pipeline_name,
                after_pass_name, before_pass_name);
  return DumpHloModuleImpl(module, /*buffer_assn=*/nullptr, timestamp,
                           filename_suffix, opts,
                           module.config().debug_options(),
                           /*defer_html_writes=*/true);
}

void DumpHloModuleDuringPassIfEnabled(string_view pass_name,
                                      string_view step_name,
                                      const HloModule& module) {
  DumpOptions opts = GetDumpOptions(module);
  if (!opts.should_dump_module(module.name()) ||
      !opts.should_dump_pass(pass_name)) {
    return;
  }

  int64_t step_number = StepNumberForModule(module);
  std::string timestamp = TimestampFor(module);

  std::string filename_suffix =
      StrFormat("%04d.%s.%s", step_number, pass_name, step_name);
  DumpHloModuleImpl(module, /*buffer_assn=*/nullptr, timestamp, filename_suffix,
                    opts, module.config().debug_options(),
                    /*defer_html_writes=*/true);
}

void DumpHloSnapshotIfEnabled(const HloModule& module,
                              const HloSnapshot& snapshot) {
  DumpHloSnapshotIfEnabled(module.unique_id(), module.name(),
                           module.config().debug_options(), snapshot);
}

void DumpHloSnapshotIfEnabled(int64_t unique_id, absl::string_view module_name,
                              const DebugOptions& debug_options,
                              const HloSnapshot& snapshot) {
  DumpOptions opts = GetDumpOptions(module_name, debug_options);
  if (!opts.should_dump_module(module_name) || !opts.dump_snapshots) {
    return;
  }
  int64_t execution_count;
  uint64_t timestamp;
  {
    static auto& module_id_to_execution_count ABSL_GUARDED_BY(mu) =
        *new absl::flat_hash_map<int64_t, int64_t>();
    absl::MutexLock lock(mu);
    execution_count = module_id_to_execution_count[unique_id]++;
    auto timestamp_emplace = module_id_to_timestamp.try_emplace(
        unique_id, tsl::Env::Default()->NowMicros());
    timestamp = timestamp_emplace.first->second;
  }
  std::string filename =
      StrCat(FilenameFor(unique_id, module_name, std::to_string(timestamp),
                         StrFormat("execution_%04d", execution_count)),
             ".hlo_snapshot.pb");
  if (opts.dumping_to_stdout()) {
    LOG(ERROR) << "Refusing to write HLO snapshot proto for " << filename
               << " to stdout. Pass --xla_dump_to=<path> to write to a file.";
    return;
  }
  std::string pb;
  if (!tsl::SerializeToStringDeterministic(snapshot, &pb)) {
    LOG(ERROR) << "Failed to serialize HLO snapshot proto " << filename;
  }
  DumpToFileInDirAsync(filename, std::move(pb), opts);
}

void DumpHloSnapshotIfEnabled(const HloSnapshot& snapshot,
                              const DebugOptions& opts) {
  std::string name = snapshot.hlo().hlo_module().name();
  DumpOptions canonical_opts = GetDumpOptions(name, opts);
  if (!canonical_opts.should_dump_module(name) ||
      !canonical_opts.dump_snapshots) {
    return;
  }

  // We don't have a unique id for an HloSnapshot, so in this overload we just
  // have to use its name.
  int64_t execution_count;
  {
    static auto& module_name_to_execution_count ABSL_GUARDED_BY(mu) =
        *new absl::flat_hash_map<std::string, int64_t>();
    absl::MutexLock lock(mu);
    execution_count = module_name_to_execution_count[name]++;
  }
  std::string filename = StrFormat("module_%s.execution_%04d.hlo_snapshot.pb",
                                   name, execution_count);
  if (canonical_opts.dumping_to_stdout()) {
    LOG(ERROR) << "Refusing to write HLO snapshot proto for " << filename
               << " to stdout. Pass --xla_dump_to=<path> to write to a file.";
    return;
  }
  std::string pb;
  if (!tsl::SerializeToStringDeterministic(snapshot, &pb)) {
    LOG(ERROR) << "Failed to serialize HLO snapshot proto " << filename;
  }
  DumpToFileInDirAsync(filename, std::move(pb), canonical_opts);
}

void DumpHloUnoptimizedSnapshotIfEnabled(
    const HloUnoptimizedSnapshot& hlo_snapshot, const DebugOptions& opts) {
  std::string name = hlo_snapshot.hlo_module().name();
  DumpOptions canonical_opts = GetDumpOptions(name, opts);
  if (!canonical_opts.dump_unoptimized_snapshots) {
    return;
  }

  if (hlo_snapshot.partitions_size() == 0) {
    LOG(ERROR) << "Refusing to write unoptimized HLO snapshot proto for module "
               << name << ": no partitions input found.";
    return;
  }
  int64_t execution_count;
  {
    static absl::Mutex mu(absl::kConstInit);
    static auto& module_id_to_execution_count ABSL_GUARDED_BY(mu) =
        *new absl::flat_hash_map<int64_t, int64_t>();
    absl::MutexLock lock(mu);
    execution_count =
        module_id_to_execution_count[hlo_snapshot.hlo_module().id()]++;
  }
  std::string filename = FilenameFor(
      hlo_snapshot.hlo_module().id(), hlo_snapshot.hlo_module().name(), "",
      absl::StrFormat("execution_%04d.hlo_unoptimized_snapshot",
                      execution_count));
  // We use a custom proto binary serialization for HloUnoptimizedSnapshot to
  // bypass the 2GiB proto size limitation.
  if (canonical_opts.dump_as_proto && !canonical_opts.dump_as_text) {
    tsl::Env* env = tsl::Env::Default();
    const std::string& dir = canonical_opts.dump_to;
    if (dir.empty()) {
      return;
    }
    if (!CreateDirIfNeeded(dir, env).ok()) {
      return;
    }
    const std::string path = tsl::io::JoinPath(dir, filename);

    std::unique_ptr<tsl::WritableFile> file;
    absl::Status s = env->NewWritableFile(absl::StrCat(path, ".pb"), &file);
    if (!s.ok()) {
      LOG(ERROR) << "Could not create file " << filename << ": " << s;
      return;
    }
    tsl::WritableFileCopyingOutputStream output_stream(file.get());
    // TODO - b/457711066: Add missing include once capybara can re-write the
    // dependency correctly.
    tsl::protobuf::io::CopyingOutputStreamAdaptor adaptor(&output_stream);
    if (!SerializeHloUnoptimizedSnapshot(hlo_snapshot, &adaptor).ok()) {
      LOG(ERROR) << "Failed to serialize HLO unoptimized snapshot proto";
    }
    adaptor.Flush();
    if (!file->Close().ok()) {
      LOG(ERROR) << "Failed to close HLO unoptimized snapshot proto file";
    }
  } else {
    DumpProtobufToFile(hlo_snapshot, opts, filename, nullptr, &canonical_opts);
  }
}

void DumpHloModuleMetadataIfEnabled(HloModule* module) {
  absl::flat_hash_set<int64_t> dumped_module_ids;
  DumpOptions opts = GetDumpOptions(*module);
  if (!module->config().debug_options().xla_dump_module_metadata()) {
    return;
  }
  DumpHloModuleMetadata(module->metadata()->proto(), opts, &dumped_module_ids);
  const std::optional<HloModuleMetadataProto>& prepartitioning_metadata =
      module->metadata()->prepartitioning_metadata();
  if (prepartitioning_metadata.has_value()) {
    DumpHloModuleMetadata(*prepartitioning_metadata, opts, &dumped_module_ids);
  }
}

absl::Status DumpProtoToDirectory(const tsl::protobuf::Message& message,
                                  absl::string_view directory,
                                  absl::string_view file_name,
                                  std::string* full_path) {
  tsl::Env* env = tsl::Env::Default();
  ABSL_RETURN_IF_ERROR(env->RecursivelyCreateDir(directory));
  ABSL_RETURN_IF_ERROR(CreateDirIfNeeded(directory, env));
  std::string safe_file_name = SanitizeFileName(std::string(file_name)) + ".pb";
  std::string full_path_impl;
  if (!full_path) {
    full_path = &full_path_impl;
  }
  *full_path = tsl::io::JoinPath(directory, safe_file_name);
  return tsl::WriteBinaryProto(env, *full_path, message);
}

}  // namespace xla
