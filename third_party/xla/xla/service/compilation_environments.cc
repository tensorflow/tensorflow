/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/service/compilation_environments.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/algorithm/container.h"
#include "absl/base/const_init.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "google/protobuf/descriptor.h"
#include "google/protobuf/message.h"
#include "google/protobuf/unknown_field_set.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

constinit absl::Mutex process_new_env_fns_mu(absl::kConstInit);
absl::flat_hash_map<const google::protobuf::Descriptor*,
                    CompilationEnvironments::ProcessNewEnvFn>*
    process_new_env_fns ABSL_GUARDED_BY(process_new_env_fns_mu) = nullptr;

// A global singleton stats object for implementing CompilationEnvironments::{
// DefaultEnvCreatedByCompilationEnvironments(), EnvAdded()}.
class GlobalCompEnvStats {
 public:
  static GlobalCompEnvStats& GetSingleton() {
    static GlobalCompEnvStats* const singleton = new GlobalCompEnvStats();

    return *singleton;
  }

  void DefaultEnvCreatedByCompilationEnvironments(absl::string_view env_type)
      ABSL_LOCKS_EXCLUDED(mu_) {
    {
      absl::MutexLock l(mu_);
      ++stats_[std::string(env_type)]
            .default_env_created_by_compilation_environments;
    }
    VLOG(1) << "New GlobalCompEnvStats value: " << ToString();
  }

  void EnvAdded(absl::string_view env_type) ABSL_LOCKS_EXCLUDED(mu_) {
    {
      absl::MutexLock l(mu_);
      ++stats_[std::string(env_type)].env_added;
    }
    VLOG(1) << "New GlobalCompEnvStats value: " << ToString();
  }

  std::string ToString() const ABSL_LOCKS_EXCLUDED(mu_) {
    absl::ReaderMutexLock l(mu_);
    return absl::StrJoin(
        stats_, "; ",
        [](std::string* out, const StatMap::value_type& env_stats_pair) {
          absl::StrAppend(out, env_stats_pair.first, ": { ",
                          env_stats_pair.second.ToString(), " }");
        });
  }

 private:
  struct PerEnvStats {
    std::string ToString() const {
      return absl::StrCat(
          "# default envs created by CompilationEnvironments: ",
          default_env_created_by_compilation_environments, " ",
          "# envs added to CompilationEnvironments: ", env_added);
    }

    unsigned default_env_created_by_compilation_environments = 0;
    unsigned env_added = 0;
  };

  using StatMap = absl::flat_hash_map<std::string, PerEnvStats>;

  GlobalCompEnvStats() = default;
  GlobalCompEnvStats(const GlobalCompEnvStats&) = delete;
  GlobalCompEnvStats& operator=(const GlobalCompEnvStats&) = delete;
  GlobalCompEnvStats(GlobalCompEnvStats&&) = delete;
  GlobalCompEnvStats& operator=(GlobalCompEnvStats&&) = delete;

  mutable absl::Mutex mu_;
  StatMap stats_ ABSL_GUARDED_BY(mu_);
};

}  // namespace

CompilationEnvironments& CompilationEnvironments::operator=(
    const CompilationEnvironments& rhs) {
  Clear();
  for (const auto& descriptor_message_pair : rhs.environments_) {
    auto env = absl::WrapUnique(descriptor_message_pair.second->New());
    env->CopyFrom(*descriptor_message_pair.second);
    environments_.insert({descriptor_message_pair.first, std::move(env)});
  }
  unknown_environments_ = rhs.unknown_environments_;
  return *this;
}

absl::StatusOr<std::unique_ptr<CompilationEnvironments>>
CompilationEnvironments::CreateFromProto(
    const CompilationEnvironmentsProto& proto) {
  auto envs = std::make_unique<CompilationEnvironments>();

  const google::protobuf::DescriptorPool* const pool =
      google::protobuf::DescriptorPool::generated_pool();

  for (const auto& env_proto : proto.environments()) {
    std::string fullname;
    if (!google::protobuf::Any::ParseAnyTypeUrl(env_proto.type_url(),
                                                &fullname)) {
      return absl::DataLossError(
          absl::StrCat("Invalid CompilationEnvironment message type url: ",
                       env_proto.type_url()));
    }

    const google::protobuf::Descriptor* const descriptor =
        pool->FindMessageTypeByName(fullname);
    if (descriptor == nullptr) {
      // The proto type is not linked into this binary. Preserve the raw Any
      // so that ToProto() can round-trip it without data loss.
      const bool inserted =
          envs->unknown_environments_.emplace(fullname, env_proto).second;
      if (!inserted) {
        return absl::AlreadyExistsError(absl::StrCat(
            "Replacing unknown CompilationEnvironment of type ", fullname));
      }
      // Expected whenever a PJRT plugin returns environments that this binary
      // does not link. It can occur on every compilation, so log only once per
      // process to avoid spamming.
      LOG_FIRST_N(WARNING, 1)
          << "Preserving unknown CompilationEnvironment message type "
             "as opaque bytes: "
          << fullname;
      continue;
    }

    const google::protobuf::Message* const prototype =
        google::protobuf::MessageFactory::generated_factory()->GetPrototype(descriptor);
    if (prototype == nullptr) {
      return absl::InternalError(absl::StrCat(
          "Unsupported CompilationEnvironment message type: ", fullname));
    }

    std::unique_ptr<google::protobuf::Message> env(prototype->New());
    if (!env_proto.UnpackTo(env.get())) {
      return absl::DataLossError(absl::StrCat(
          "Unable to unpack CompilationEnvironment message of type '", fullname,
          "'"));
    }

    ABSL_RETURN_IF_ERROR(envs->AddEnv(std::move(env)));
  }

  return envs;
}

void CompilationEnvironments::RegisterProcessNewEnvFn(
    const google::protobuf::Descriptor* descriptor, ProcessNewEnvFn process_new_env) {
  absl::MutexLock l(process_new_env_fns_mu);
  if (process_new_env_fns == nullptr) {
    process_new_env_fns =
        new absl::flat_hash_map<const google::protobuf::Descriptor*,
                                CompilationEnvironments::ProcessNewEnvFn>();
  }
  const bool inserted =
      process_new_env_fns->insert({descriptor, std::move(process_new_env)})
          .second;
  CHECK(inserted) << "ProcessNewEnvFn for XLA compilation environment '"
                  << descriptor->full_name() << "' has already been registered";
}

void CompilationEnvironments::DeregisterProcessNewEnvFn(
    const google::protobuf::Descriptor* descriptor) {
  absl::MutexLock l(process_new_env_fns_mu);
  if (process_new_env_fns == nullptr) {
    return;
  }
  const auto it = process_new_env_fns->find(descriptor);
  if (it == process_new_env_fns->end()) {
    return;
  }
  process_new_env_fns->erase(it);
}

absl::Status CompilationEnvironments::InitializeAllKnownEnvs() {
  std::vector<const google::protobuf::Descriptor*> descriptors;
  {
    absl::MutexLock l(process_new_env_fns_mu);
    if (process_new_env_fns == nullptr) {
      return absl::OkStatus();
    }
    descriptors.reserve(process_new_env_fns->size());
    for (const auto& [descriptor, fn] : *process_new_env_fns) {
      descriptors.push_back(descriptor);
    }
  }
  for (const auto& descriptor : descriptors) {
    auto it = environments_.find(descriptor);
    if (it == environments_.end()) {
      ABSL_RETURN_IF_ERROR(AddEnvImpl(*descriptor, nullptr));
      DefaultEnvCreatedByCompilationEnvironments(descriptor->full_name());
    }
  }

  return absl::OkStatus();
}

absl::Status CompilationEnvironments::AddEnv(
    std::unique_ptr<google::protobuf::Message> env) {
  if (!env) {
    return absl::InvalidArgumentError(
        "Can not add a null compilation environment.");
  }
  const google::protobuf::Descriptor& descriptor = *env->GetDescriptor();
  return AddEnvImpl(descriptor, std::move(env));
}

CompilationEnvironmentsProto CompilationEnvironments::ToProto() const {
  // Sort the environments by their message types' full names so that the
  // proto fields are deterministically ordered.
  std::vector<const google::protobuf::Descriptor*> descriptors;
  descriptors.reserve(environments_.size());
  for (const auto& [descriptor, message] : environments_) {
    descriptors.push_back(descriptor);
  }
  absl::c_sort(descriptors, [](const google::protobuf::Descriptor* lhs,
                               const google::protobuf::Descriptor* rhs) {
    return lhs->full_name() < rhs->full_name();
  });

  CompilationEnvironmentsProto proto;
  for (const auto* const descriptor : descriptors) {
    proto.add_environments()->PackFrom(*environments_.at(descriptor));
  }
  // Re-emit any environments whose proto type was not linked into this binary.
  for (const auto& [fullname, unknown_env] : unknown_environments_) {
    *proto.add_environments() = unknown_env;
  }
  return proto;
}

CompilationEnvironments::ProcessNewEnvFn
CompilationEnvironments::GetProcessNewEnvFn(
    const google::protobuf::Descriptor& descriptor) {
  absl::MutexLock l(process_new_env_fns_mu);
  if (process_new_env_fns == nullptr) {
    return nullptr;
  }
  const auto it = process_new_env_fns->find(&descriptor);
  if (it == process_new_env_fns->end()) {
    return nullptr;
  }
  return it->second;
}

void CompilationEnvironments::DefaultEnvCreatedByCompilationEnvironments(
    absl::string_view env_type) {
  GlobalCompEnvStats::GetSingleton().DefaultEnvCreatedByCompilationEnvironments(
      env_type);
}

void CompilationEnvironments::EnvAdded(absl::string_view env_type) {
  GlobalCompEnvStats::GetSingleton().EnvAdded(env_type);
}

absl::Status CompilationEnvironments::AddEnvImpl(
    const google::protobuf::Descriptor& descriptor,
    std::unique_ptr<google::protobuf::Message> env) {
  // Check if we already have an environment of env's type
  if (environments_.contains(&descriptor)) {
    return absl::AlreadyExistsError(absl::StrCat(
        "Replacing CompilationEnvironment of type ", descriptor.full_name()));
  }

  // Process env
  ProcessNewEnvFn process_new_env = GetProcessNewEnvFn(descriptor);
  if (!process_new_env) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unknown CompilationEnvironment type ", descriptor.full_name()));
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<google::protobuf::Message> processed_env,
                   process_new_env(std::move(env)));

  // Check for unknown fields
  const google::protobuf::UnknownFieldSet& unknown_fields =
      processed_env->GetReflection()->GetUnknownFields(*processed_env);
  std::vector<int> unknown_tags;
  unknown_tags.reserve(unknown_fields.field_count());
  for (int i = 0; i < unknown_fields.field_count(); ++i) {
    const google::protobuf::UnknownField& field = unknown_fields.field(i);
    unknown_tags.push_back(field.number());
  }
  if (!unknown_tags.empty()) {
    LOG(WARNING) << "CompilationEnvironment " << descriptor.full_name()
                 << " contains unknown fields with tag numbers: "
                 << absl::StrJoin(unknown_tags, ", ");
  }

  // Actually add the env
  environments_.insert({&descriptor, std::move(processed_env)});
  EnvAdded(descriptor.full_name());
  return absl::OkStatus();
}

}  // namespace xla
