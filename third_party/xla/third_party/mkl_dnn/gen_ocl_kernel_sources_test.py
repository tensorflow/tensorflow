# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
import os
import sys
import textwrap
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from third_party.mkl_dnn import gen_ocl_kernel_sources as gen

_SUM_SIMPLE_KERNEL = textwrap.dedent("""\
    namespace dnnl {
    namespace impl {
    namespace gpu {
    namespace intel {
    const char *sum_simple_kernel = R"==(__kernel void simple_sum() {})==""\\n"
    R"==()==";
    }
    }
    }
    }""")


class GenOclKernelSourcesTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.root = self.create_tempdir().full_path

  def _create(self, rel_path: str, content: str) -> str:
    """Writes content to rel_path under the temporary directory."""
    path = os.path.join(self.root, rel_path)
    gen._write(path, content)
    return path

  def test_read_and_write_preserve_bytes(self):
    # The generated files must match CMake's byte for byte, so line endings and
    # non-ASCII bytes must not change.
    data = b"a\r\nb\rc\n\xe9\xff"
    text = "a\r\nb\rc\n\xe9\xff"
    in_path = os.path.join(self.root, "in.cl")
    with open(in_path, "wb") as f:
      f.write(data)
    self.assertEqual(gen._read(in_path), text)

    out_path = os.path.join(self.root, "out", "out.cl")
    gen._write(out_path, text)
    with open(out_path, "rb") as f:
      self.assertEqual(f.read(), data)

  def test_path_under_src_uses_last_src(self):
    self.assertEqual(
        gen._path_under_src("/a/src/b/src/gpu/intel/sum/simple.cl"),
        "gpu/intel/sum/simple.cl",
    )

  def test_name_and_ext_splits_at_first_dot(self):
    self.assertEqual(gen._name_and_ext("a/b.c/simple.cl"), ("simple", ".cl"))
    self.assertEqual(gen._name_and_ext("a/types.h.in"), ("types", ".h.in"))
    self.assertEqual(gen._name_and_ext("a/README"), ("README", ""))

  def test_symbol_stem(self):
    src = "/x/src/gpu/intel/"
    self.assertEqual(gen._symbol_stem(src + "sum/simple.cl"), "sum_simple")
    self.assertEqual(gen._symbol_stem(src + "gemm/jit/gen.cl"), "gemm_jit_gen")
    self.assertEqual(
        gen._symbol_stem(src + "include/types_interop.h"),
        "include_types_interop",
    )
    self.assertEqual(
        gen._symbol_stem(src + "dynamic_scale.cl"), "gpu_intel_dynamic_scale"
    )

  def test_minify(self):
    self.assertEqual(
        gen._minify("  a   b // comment\n\n\n    c\n"), " a b \nc\n"
    )

  def test_embed_kernel(self):
    path = self._create(
        "src/gpu/intel/sum/simple.cl", "__kernel void simple_sum() {}\n"
    )
    self.assertEqual(gen._embed(path), _SUM_SIMPLE_KERNEL)

  def test_embed_header(self):
    path = self._create("src/gpu/intel/include/types.h", "#define A 1\n")
    self.assertIn(
        'const char *include_types_header = R"==(#define A 1)==""\\n"\n'
        'R"==()==";',
        gen._embed(path),
    )

  def test_embed_without_minify_keeps_comments(self):
    path = self._create("src/gpu/intel/a.cl", "// comment\n")
    with mock.patch.object(gen, "MINIFY", False):
      self.assertIn("// comment", gen._embed(path))

  def test_embed_minifies_long_file_without_minify(self):
    path = self._create(
        "src/gpu/intel/a.cl", "x\n" + " " * gen._MAX_LITERAL_LEN + "\n"
    )
    with mock.patch.object(gen, "MINIFY", False):
      self.assertIn('R"==(x)==""\\n"\nR"==()==";', gen._embed(path))

  def test_embed_fails_on_too_long_literal(self):
    path = self._create("src/gpu/intel/a.cl", "x" * (gen._MAX_LITERAL_LEN + 1))
    with self.assertRaisesRegex(SystemExit, "65535 bytes. Please split"):
      gen._embed(path)

  def test_embed_fails_on_unknown_extension(self):
    path = self._create("src/gpu/intel/a.txt", "")
    with self.assertRaisesRegex(SystemExit, "Unknown file extensions: .txt"):
      gen._embed(path)

  def test_parse_kernels(self):
    path = self._create(
        "src/gpu/intel/a.cl",
        "__kernel void first(int a);\nkernel\n  void\nsecond_2() {}\n"
        "void not_a_kernel() {}\n",
    )
    self.assertEqual(gen._parse_kernels("a", path), ["first", "second_2"])

  def test_parse_kernels_accepts_ref_prefix(self):
    path = self._create("src/gpu/intel/ref_a.cl", "__kernel void ref_a() {}\n")
    self.assertEqual(gen._parse_kernels("ref_a", path), ["ref_a"])

  def test_parse_kernels_fails_on_ref_file_without_ref_prefix(self):
    path = self._create(
        "src/gpu/intel/ref_a.cl",
        "__kernel void ref_a() {}\n__kernel void other() {}\n",
    )
    with self.assertRaisesRegex(
        SystemExit, "Incorrect OpenCL kernel name: other"
    ):
      gen._parse_kernels("ref_a", path)

  def test_gen_kernel_list(self):
    kernel = self._create(
        "src/gpu/intel/sum/simple.cl", "__kernel void simple_sum() {}\n"
    )
    header = self._create("src/gpu/intel/include/types.h", "")
    template = self._create(
        "src/gpu/intel/ocl_kernel_list.cpp.in",
        "@KER_LIST_EXTERN@|@KER_LIST_ENTRIES@|"
        "@KER_HEADERS_EXTERN@|@KER_HEADER_LIST_ENTRIES@\n",
    )
    gen._gen_kernel_list(
        template, os.path.join(self.root, "out.cpp"), [kernel], [header]
    )
    self.assertEqual(
        gen._read(os.path.join(self.root, "out.cpp")),
        "\nextern const char *sum_simple_kernel;"
        '|\n        { "simple_sum", sum_simple_kernel },'
        "|\nextern const char *include_types_header;"
        '|\n        {"gpu/intel/include/types.h", include_types_header},\n',
    )

  def test_gen_kernel_list_fails_on_unknown_variable(self):
    template = self._create(
        "ocl_kernel_list.cpp.in", "@KER_LIST_EXTERN@ @NEW_VAR@ @OTHER@\n"
    )
    with self.assertRaisesRegex(SystemExit, "does not set: NEW_VAR, OTHER"):
      gen._gen_kernel_list(template, os.path.join(self.root, "out.cpp"), [], [])

  @parameterized.named_parameters(
      ("cmakedefine", "#cmakedefine FOO", "#cmakedefine"),
      ("cmakedefine_space", "# cmakedefine FOO", "# cmakedefine"),
      ("cmake_var", "${FOO}", "${"),
      ("env_var", "$ENV{FOO}", "$ENV{"),
      ("cache_var", "$CACHE{FOO}", "$CACHE{"),
  )
  def test_gen_kernel_list_fails_on_unsupported_forms(
      self, text: str, form: str
  ):
    template = self._create(
        "ocl_kernel_list.cpp.in", "// line 1\n" + text + "\n"
    )
    with self.assertRaisesRegex(
        SystemExit,
        ":2 uses {}, which".format(form.replace("$", r"\$")),
    ):
      gen._gen_kernel_list(template, os.path.join(self.root, "out.cpp"), [], [])

  def test_parse_args(self):
    flags, files = gen.parse_args(["--in=a.in", "--out=b=c", "x.cl", "y.h"])
    self.assertEqual(flags, {"--in": "a.in", "--out": "b=c"})
    self.assertEqual(files, ["x.cl", "y.h"])

  def test_generate_sources(self):
    template = self._create(
        "src/gpu/intel/ocl_kernel_list.cpp.in", "@KER_LIST_ENTRIES@\n"
    )
    kernel = self._create(
        "src/gpu/intel/sum/simple.cl", "__kernel void simple_sum() {}\n"
    )
    header = self._create("src/gpu/intel/include/types.h", "")
    out_dir = os.path.join(self.root, "out")
    gen.generate_sources(template, out_dir, [header, kernel, template])
    self.assertCountEqual(
        os.listdir(os.path.join(out_dir, "src/gpu/intel")),
        [
            "ocl_kernel_list.cpp",
            "include_types_header.cpp",
            "sum_simple_kernel.cpp",
        ],
    )
    self.assertEqual(
        gen._read(os.path.join(out_dir, "src/gpu/intel/sum_simple_kernel.cpp")),
        _SUM_SIMPLE_KERNEL,
    )

  def test_generate_sources_fails_on_unexpected_input(self):
    template = self._create("src/gpu/intel/ocl_kernel_list.cpp.in", "")
    other = self._create("src/gpu/intel/a.cpp", "")
    with self.assertRaisesRegex(SystemExit, "Unexpected input file"):
      gen.generate_sources(template, self.root, [other])

  def test_main(self):
    template = self._create(
        "src/gpu/intel/ocl_kernel_list.cpp.in", "@KER_LIST_ENTRIES@\n"
    )
    kernel = self._create(
        "src/gpu/intel/sum/simple.cl", "__kernel void simple_sum() {}\n"
    )
    out_dir = os.path.join(self.root, "out")
    argv = [
        "gen",
        "--in=" + template,
        "--out=" + out_dir,
        kernel,
        template,
    ]
    with mock.patch.object(sys, "argv", argv):
      gen.main()
    self.assertTrue(
        os.path.exists(
            os.path.join(out_dir, "src/gpu/intel/sum_simple_kernel.cpp")
        )
    )


if __name__ == "__main__":
  absltest.main()
