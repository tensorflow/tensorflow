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
# =============================================================================

"""Bazel build definitions for oneDNN GPU support.

This module provides a macro to embed OpenCL kernels and header files as C++
sources for oneDNN GPU backend builds with SYCL. It is used when building
oneDNN with GPU acceleration support.

The macro does what oneDNN's CMake does for src/gpu/intel, and produces files
with the same contents. See gen_ocl_kernel_sources.py for examples of the
generated files. The genrule passes the kernels and headers it declares to the
script, so the lists given to the macro alone decide what is embedded, and its
outputs must be exactly the files the script writes.
"""

load("//xla/tsl:package_groups.bzl", "DEFAULT_LOAD_VISIBILITY")

visibility(DEFAULT_LOAD_VISIBILITY)

def _symbol_stem(path):
    """Returns the name CMake gives a file under src/gpu/intel.

    Matches _symbol_stem in gen_ocl_kernel_sources.py, e.g. sum/simple.cl gives
    sum_simple and dynamic_scale.cl gives gpu_intel_dynamic_scale.
    """
    full_dir, _, base = path.rpartition("/")
    rel_dir = full_dir[len("src/"):]
    if rel_dir.startswith("gpu/intel/"):
        rel_dir = rel_dir[len("gpu/intel/"):]
    return (rel_dir + "_" + base.split(".")[0]).replace("/", "_")

def convert_cl_to_cpp(name, src, cl_list, header_list, **kwargs):
    """Shorthand to embed OpenCL kernels and headers as C++ sources.

    Writes one _kernel.cpp per kernel and one _header.cpp per header into
    src/gpu/intel, with the flat names CMake uses, and the kernel list, which
    also holds the header table.

    Args:
      name: name of the genrule target.
      src: template input file used to generate the kernel list.
      cl_list: list of .cl kernel source files to embed.
      header_list: list of .h and .hxx header files to embed. Leaving out a
        header drops it from the table, and the lookup fails when oneDNN
        builds a kernel that includes it at run time.
      **kwargs: additional arguments forwarded to native.genrule.

    Returns:
      None. This macro emits a genrule that produces C++ sources.
    """
    out_dir = "src/gpu/intel/"
    cpp_list = [out_dir + _symbol_stem(cl) + "_kernel.cpp" for cl in cl_list]
    cpp_list += [out_dir + _symbol_stem(h) + "_header.cpp" for h in header_list]
    cpp_list.append(src.replace(".in", ""))

    tool = "@xla//third_party/mkl_dnn:gen_ocl_kernel_sources"

    native.genrule(
        name = name,
        srcs = [src] + cl_list + header_list,
        outs = cpp_list,
        tools = [tool],
        cmd = "$(execpath {}) --in=$(execpath {}) --out=$(RULEDIR) $(SRCS)".format(
            tool,
            src,
        ),
        **kwargs
    )
