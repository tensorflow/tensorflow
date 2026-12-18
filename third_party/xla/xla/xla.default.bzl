# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Wrapper around proto libraries used inside the XLA codebase."""

load("@bazel_skylib//:bzl_library.bzl", "bzl_library")
load(
    "@local_config_rocm//rocm:build_defs.bzl",
    "if_rocm_is_configured",
)
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load(
    "//xla/tsl:package_groups.bzl",
    "DEFAULT_LOAD_VISIBILITY",
    "LEGACY_XLA_USERS",
)
load(
    "//xla/tsl:tsl.bzl",
    "tsl_copts",
)
load(
    "//xla/tsl/platform:build_config_root.bzl",
    "tf_exec_properties",
)
load("//xla/tsl/platform/default:build_config.bzl", "strict_cc_test")

visibility(DEFAULT_LOAD_VISIBILITY + LEGACY_XLA_USERS)

def xla_compile_target_cpu():
    return ""

def xla_compile_msan_flags():
    return ""

def xla_py_proto_library(**_kwargs):
    # Note: we don't currently define a proto library target for Python in OSS.
    pass

def xla_py_test_deps():
    return []

def xla_internal_plugin_deps():
    return []

# TODO(ddunleavy): some of these should be removed from here and added to
# specific targets.
# We actually shouldn't need this anymore post vendoring. If we build without
# `framework_shared_object` in the bazelrc all of this should be able to go
# away. The problem is making sure that all these impl deps are `if_static`'d
# appropriately throughout XLA.
_XLA_SHARED_OBJECT_SENSITIVE_DEPS = [
    Label("//xla:autotune_results_proto_cc_impl"),
    Label("//xla:autotuning_proto_cc_impl"),
    Label("//xla:xla_data_proto_cc_impl"),
    Label("//xla:xla_proto_cc_impl"),
    Label("//xla/service:buffer_assignment_proto_cc_impl"),
    Label("//xla/service:hlo_proto_cc_impl"),
    Label("//xla/service:metrics_proto_cc_impl"),
    Label("//xla/backends/gpu/core:backend_configs_proto_cc_impl"),
    Label("//xla/backends/gpu/hlo/analysis/cost_model:hlo_op_profile_proto_cc_impl"),
    Label("//xla/stream_executor:device_description_proto_cc_impl"),
    Label("//xla/stream_executor:stream_executor_impl"),
    Label("//xla/stream_executor/cuda:cuda_compute_capability_proto_cc_impl"),
    Label("//xla/backends/cpu/runtime:thunk_proto_cc_impl"),
    Label("//xla/tsl/framework:allocator_registry_impl"),
    Label("//xla/tsl/framework:allocator"),
    "@tsl//tsl/platform:env_impl",
    Label("//xla/tsl/profiler/backends/cpu:annotation_stack_impl"),
    Label("//xla/tsl/profiler/backends/cpu:traceme_recorder_impl"),
    "@tsl//tsl/profiler/protobuf:profiler_options_proto_cc_impl",
    "@tsl//tsl/profiler/protobuf:xplane_proto_cc_impl",
    Label("//xla/tsl/profiler/utils:time_utils_impl"),
    Label("//xla/tsl/protobuf:protos_all_cc_impl"),
] + if_rocm_is_configured([
    Label("//xla/tsl/util:determinism"),
])

def xla_cc_binary(deps = [], copts = tsl_copts(), **kwargs):
    cc_binary(deps = deps + _XLA_SHARED_OBJECT_SENSITIVE_DEPS, copts = copts, **kwargs)

def xla_cc_test(
        name,
        deps = [],
        **kwargs):
    """A wrapper around strict_cc_test that adds XLA-specific dependencies.

    Use xla_cc_test or xla_test instead of cc_test in all .../xla/... directories except .../tsl/...,
    where tsl_cc_test should be used.

    Args:
      name: The name of the test.
      deps: The dependencies of the test.
      **kwargs: Other arguments to pass to the test, including:
        - tags: Tags for the test.
        - flaky: If True, retries test up to 3 times.
    """

    # Set flaky attribute if "flaky" tag is present
    existing_tags = kwargs.get("tags", [])
    if "flaky" in existing_tags and not kwargs.get("flaky", False):
        kwargs["flaky"] = True

    strict_cc_test(
        name = name,
        deps = deps + _XLA_SHARED_OBJECT_SENSITIVE_DEPS,
        exec_properties = tf_exec_properties(kwargs),
        **kwargs
    )

def xla_internal(targets, otherwise = []):
    _ = targets  # buildifier: disable=unused-variable
    return otherwise

def tests_build_defs_bzl_deps():
    return []

def xla_bzl_library(name = "xla_bzl_library"):
    bzl_library(
        name = "xla_bzl",
        srcs = ["xla.default.bzl"],
        deps = [
            "//xla/tsl:tsl_bzl",
            "@local_config_rocm//rocm:build_defs_bzl",
            "//xla/tsl/platform:build_config_root_bzl",
            "//xla/tsl/platform/default:cuda_build_defs_bzl",
            "@bazel_skylib//:bzl_library",
        ],
    )
