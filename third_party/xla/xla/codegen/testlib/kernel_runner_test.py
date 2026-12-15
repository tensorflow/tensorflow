# Copyright 2024 The OpenXLA Authors.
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

from absl.testing import absltest
import numpy as np
from xla.codegen.testlib import _extension
from xla.codegen.testlib import utilities as testlib_utilities
from xla.python import xla_extension


create_literal = testlib_utilities.create_literal_from_np


class HloModuleParse(absltest.TestCase):

  def test_from_instruction(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    hlo_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "input"
    )
    hlo_op = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.sine, [hlo_parameter]
    )
    hlo_module = _extension.HloModule(hlo_op.name() + "_module")
    hlo_module.add_entry_computation(
        _extension.build_hlo_computation(hlo_op, hlo_parameter)
    )
    expected_parts = [
        "HloModule sine_module,",
        "{",
        "%input = s32[4]{0} parameter(0)",
        "ROOT %sine = s32[4]{0} sine(%input)",
        "}",
    ]
    self.assertContainsInOrder(
        expected_parts,
        str(hlo_module),
    )

  def test_build_computation_clones_transitive_operands(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    hlo_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "input"
    )
    hlo_negate = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.negate, [hlo_parameter]
    )
    hlo_sine = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.sine, [hlo_negate]
    )
    computation = _extension.build_hlo_computation(hlo_sine)
    self.assertContainsInOrder(
        [
            "%input = s32[4]{0} parameter(0)",
            "%negate = s32[4]{0} negate(%input)",
            "ROOT %sine = s32[4]{0} sine(%negate)",
        ],
        str(computation),
    )

  def test_build_computation_deduplicates_diamond_dag_operands(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    hlo_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "input"
    )
    hlo_negate = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.negate, [hlo_parameter]
    )
    hlo_abs = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.abs, [hlo_parameter]
    )
    hlo_add = _extension.HloInstruction.create_binary(
        shape, _extension.HloOpcode.add, hlo_negate, hlo_abs
    )
    computation_str = str(_extension.build_hlo_computation(hlo_add))
    self.assertEqual(computation_str.count("parameter(0)"), 1)
    self.assertContainsInOrder(
        [
            "%input = s32[4]{0} parameter(0)",
            "%negate = s32[4]{0} negate(%input)",
            "%abs = s32[4]{0} abs(%input)",
            "ROOT %add = s32[4]{0} add(%negate, %abs)",
        ],
        computation_str,
    )

  def test_build_computation_deduplicates_repeated_operand(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    hlo_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "input"
    )
    hlo_add = _extension.HloInstruction.create_binary(
        shape, _extension.HloOpcode.add, hlo_parameter, hlo_parameter
    )
    computation_str = str(_extension.build_hlo_computation(hlo_add))
    self.assertEqual(computation_str.count("parameter(0)"), 1)
    self.assertContainsInOrder(
        [
            "%input = s32[4]{0} parameter(0)",
            "ROOT %add = s32[4]{0} add(%input, %input)",
        ],
        computation_str,
    )

  def test_build_computation_reuses_instructions_across_calls(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    hlo_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "input"
    )
    hlo_sine = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.sine, [hlo_parameter]
    )
    modules = []
    for index in range(2):
      hlo_module = _extension.HloModule(f"reuse_{index}")
      hlo_module.add_entry_computation(
          _extension.build_hlo_computation(hlo_sine, hlo_parameter)
      )
      modules.append(hlo_module)

    self.assertEqual(hlo_parameter.name(), "input")
    self.assertEqual(hlo_sine.name(), "sine")
    for hlo_module in modules:
      self.assertEqual(
          hlo_module.get_root_instruction().opcode(), _extension.HloOpcode.sine
      )
      self.assertContainsInOrder(
          [
              "%input = s32[4]{0} parameter(0)",
              "ROOT %sine = s32[4]{0} sine(%input)",
          ],
          str(hlo_module),
      )

  def test_build_computation_includes_extra_unused_instructions(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    used_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "used"
    )
    unused_parameter = _extension.HloInstruction.create_parameter(
        1, shape, "unused"
    )
    hlo_sine = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.sine, [used_parameter]
    )
    computation_str = str(
        _extension.build_hlo_computation(
            hlo_sine, used_parameter, unused_parameter
        )
    )
    self.assertIn("%unused = s32[4]{0} parameter(1)", computation_str)
    self.assertContainsInOrder(
        [
            "%used = s32[4]{0} parameter(0)",
            "ROOT %sine = s32[4]{0} sine(%used)",
        ],
        computation_str,
    )

  def test_build_computation_rejects_null_operand(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    operands = [_extension.HloInstruction.create_parameter(0, shape, "input")]
    hlo_sine = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.sine, operands
    )
    # `create_variadic` keeps the `operands` list container alive via
    # `nanobind::keep_alive` rather than its elements, so clearing the list
    # destroys the parameter and `~HloInstruction()` nulls out its operand slot.
    operands.clear()
    with self.assertRaisesRegex(ValueError, "null operand"):
      _extension.build_hlo_computation(hlo_sine)

  def test_build_computation_root_also_passed_in_instructions(self):
    shape = xla_extension.Shape.array_shape(np.dtype(np.int32), (4,))
    hlo_parameter = _extension.HloInstruction.create_parameter(
        0, shape, "input"
    )
    hlo_sine = _extension.HloInstruction.create_variadic(
        shape, _extension.HloOpcode.sine, [hlo_parameter]
    )
    computation_str = str(_extension.build_hlo_computation(hlo_sine, hlo_sine))
    self.assertEqual(computation_str.count("sine("), 1)
    self.assertContainsInOrder(
        [
            "%input = s32[4]{0} parameter(0)",
            "ROOT %sine = s32[4]{0} sine(%input)",
        ],
        computation_str,
    )

  def test_build_computation_rejects_fusion_instruction(self):
    hlo_text = """
    HloModule fusion_module
    fused_computation {
      %p = s32[4]{0} parameter(0)
      ROOT %neg = s32[4]{0} negate(%p)
    }
    ENTRY %main {
      %x = s32[4]{0} parameter(0)
      ROOT %fusion = s32[4]{0} fusion(%x), kind=kLoop, calls=fused_computation
    }
    """
    hlo_module = _extension.HloModule.parse_from_string(hlo_text)
    with self.assertRaisesRegex(ValueError, "HloCloneContext"):
      _extension.build_hlo_computation(hlo_module.get_root_instruction())

  def test_build_computation_rejects_async_start_instruction(self):
    hlo_text = """
    HloModule async_module
    async_computation {
      %p = s32[4]{0} parameter(0)
      ROOT %neg = s32[4]{0} negate(%p)
    }
    ENTRY %main {
      %x = s32[4]{0} parameter(0)
      ROOT %async_start = ((s32[4]{0}), s32[4]{0}) async-start(%x), calls=async_computation
    }
    """
    hlo_module = _extension.HloModule.parse_from_string(hlo_text)
    with self.assertRaisesRegex(ValueError, "HloCloneContext"):
      _extension.build_hlo_computation(hlo_module.get_root_instruction())

  def test_build_computation_custom_call_called_computations(self):
    custom_call_with_callee = _extension.HloModule.parse_from_string("""
    HloModule custom_call_with_callee
    callee {
      %p = s32[4]{0} parameter(0)
      ROOT %neg = s32[4]{0} negate(%p)
    }
    ENTRY %main {
      %x = s32[4]{0} parameter(0)
      ROOT %cc = s32[4]{0} custom-call(%x), custom_call_target="foo", called_computations={callee}
    }
    """)
    with self.assertRaisesRegex(ValueError, "HloCloneContext"):
      _extension.build_hlo_computation(
          custom_call_with_callee.get_root_instruction()
      )

    custom_call_without_callee = _extension.HloModule.parse_from_string("""
    HloModule custom_call_without_callee
    ENTRY %main {
      %x = s32[4]{0} parameter(0)
      ROOT %cc = s32[4]{0} custom-call(%x), custom_call_target="foo"
    }
    """)
    computation_str = str(
        _extension.build_hlo_computation(
            custom_call_without_callee.get_root_instruction()
        )
    )
    self.assertContainsInOrder(
        [
            "%x = s32[4]{0} parameter(0)",
            'ROOT %cc = s32[4]{0} custom-call(%x), custom_call_target="foo"',
        ],
        computation_str,
    )


class LiteralFromNpTest(absltest.TestCase):

  def test_output_same_as_input(self):
    array = np.array([1, 2, 3, 4], dtype=np.int32)
    got = create_literal(array)
    np.testing.assert_array_equal(np.asarray(got), array)


class DummyKernelRunnerTest(absltest.TestCase):

  def test_dummy_kernel(self):
    runner = _extension.DummyAddKernelRunner()
    in_arg1 = create_literal(np.array([1, 2, 3, 4], dtype=np.int32))
    in_arg2 = create_literal(np.array([5, 6, 7, 8], dtype=np.int32))
    out_arg = create_literal(np.array([0, 0, 0, 0], dtype=np.int32))
    runner.call([in_arg1, in_arg2, out_arg])
    np.testing.assert_array_equal(
        np.asarray(out_arg), np.asarray(in_arg1) + np.asarray(in_arg2)
    )


if __name__ == "__main__":
  absltest.main()
