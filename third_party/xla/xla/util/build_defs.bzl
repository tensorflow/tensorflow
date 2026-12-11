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

"""Contains embed_files build rule."""

load("@bazel_skylib//lib:new_sets.bzl", "sets")
load("@com_google_protobuf//bazel/common:proto_info.bzl", "ProtoInfo")
load("//xla/tsl:package_groups.bzl", "DEFAULT_LOAD_VISIBILITY")

visibility(DEFAULT_LOAD_VISIBILITY)

def _descriptor_set_list(deps, descriptor_set):
    """Makes a list of distinct FileDescriptorSet files."""

    descriptor_set_set = sets.make()
    for dep in deps:
        # Silently drop deps without ProtoInfo.
        if ProtoInfo in dep:
            for descriptor_set in dep[ProtoInfo].transitive_descriptor_sets.to_list():
                sets.insert(descriptor_set_set, descriptor_set)
    if descriptor_set != None:
        sets.insert(descriptor_set_set, descriptor_set)
    return sets.to_list(descriptor_set_set)

def _run_protoc_impl(ctx):
    """Rule to translate text to binary using protocol_compiler."""

    proto_descriptor_sets = _descriptor_set_list(ctx.attr.deps, ctx.file.descriptor_set)

    if len(ctx.outputs.outs) != 1:
        fail("Expected exactly one output")
    out = ctx.outputs.outs[0]

    shell_args = ctx.actions.args()
    shell_args.add(ctx.executable._tool)
    shell_args.add(ctx.file.src)
    shell_args.add(out)

    protoc_args = ctx.actions.args()
    protoc_args.set_param_file_format("multiline")
    protoc_args.use_param_file("@%s")
    protoc_args.add("--encode=%s" % ctx.attr.proto_name)
    protoc_args.add("--deterministic_output")
    protoc_args.add_joined(
        proto_descriptor_sets,
        join_with = ctx.configuration.host_path_separator,
        format_joined = "--descriptor_set_in=%s",
        omit_if_empty = False,
    )

    ctx.actions.run_shell(
        outputs = ctx.outputs.outs,
        inputs = [ctx.file.src] + proto_descriptor_sets,
        tools = [ctx.executable._tool],
        arguments = [shell_args, protoc_args],
        command = 'tool="$1"; src="$2"; out="$3"; shift 3; "$tool" "$@" < "$src" > "$out"',
        mnemonic = "ProtoDataCompiler",
        use_default_shell_env = False,
    )

    return DefaultInfo(runfiles = ctx.runfiles(files = ctx.outputs.outs))

def _run_protoc_rule():
    return rule(
        # Consider removing output_to_genfiles once integrated, is preferred but unclear if it is
        # supported by XLA's use cases.
        output_to_genfiles = True,
        attrs = {
            "src": attr.label(allow_single_file = True, mandatory = True),
            "outs": attr.output_list(mandatory = True),
            "deps": attr.label_list(allow_files = True, default = []),
            "descriptor_set": attr.label(allow_single_file = True),
            "proto_name": attr.string(mandatory = True),
            "_tool": attr.label(
                default = "@com_google_protobuf//:protoc",
                executable = True,
                cfg = "exec",
            ),
        },
        implementation = _run_protoc_impl,
    )

_run_protoc = _run_protoc_rule()

def text_to_binary_proto(
        name,
        src,
        proto_name,
        proto_deps = None,
        out = None,
        descriptor_set = None,
        **kwargs):
    """Converts a protocol buffer in text format into binary format using protoc_minimal.

    This is a stripped-down version of proto_data that only supports protobuf output.
    """

    _run_protoc(
        name = name,
        src = src,
        outs = [out or (name + ".binarypb")],
        deps = proto_deps or [],
        descriptor_set = descriptor_set,
        proto_name = proto_name,
        **kwargs
    )
