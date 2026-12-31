# Copyright 2018 The TensorFlow Authors. All Rights Reserved.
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

import itertools
import os

from tensorflow.python.eager import backprop
from tensorflow.python.eager import context
from tensorflow.python.eager import def_function
from tensorflow.python.framework import auto_control_deps as acd
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import cond
from tensorflow.python.ops import control_flow_switch_case
from tensorflow.python.ops import gen_array_ops
from tensorflow.python.ops import gen_resource_variable_ops
from tensorflow.python.ops import gen_sendrecv_ops
from tensorflow.python.ops import io_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import resource_variable_ops
from tensorflow.python.ops import script_ops
from tensorflow.python.ops import variables
from tensorflow.python.ops import while_loop
from tensorflow.python.platform import test
from tensorflow.python.training import adam
from tensorflow.python.training import momentum


class AutomaticControlDependenciesTest(test.TestCase):

  def setUp(self):
    super().setUp()
    self.must_run_order_insensitive_stateful_ops = (
        acd.MUST_RUN_ORDER_INSENSITIVE_STATEFUL_OPS)

  def tearDown(self):
    acd.MUST_RUN_ORDER_INSENSITIVE_STATEFUL_OPS = (
        self.must_run_order_insensitive_stateful_ops)
    super().tearDown()

  def testBasic(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies() as c:
        v.assign(v + 1)
        v.assign(2 * v)
        val = v.read_value()
        val = c.mark_as_return(val)
      self.assertAllEqual(val, 4.0)

  def testUnorderedOpsRunInParallel(self):
    acd.MUST_RUN_ORDER_INSENSITIVE_STATEFUL_OPS |= frozenset(("EagerPyFunc",))

    side_effects = []

    def side_effect_one(x):
      side_effects.append(1)
      return x

    def side_effect_two(x):
      side_effects.append(2)
      return x

    @def_function.function
    def f():
      script_ops.eager_py_func(side_effect_one, [1], [dtypes.int32])
      script_ops.eager_py_func(side_effect_two, [1], [dtypes.int32])
      return 1

    side_effects = []
    self.evaluate(f())

    self.assertSetEqual(set(side_effects), set((1, 2)))

  def testIndependentOpsRunInParallel(self):
    v = resource_variable_ops.ResourceVariable(1)
    self.evaluate(variables.global_variables_initializer())

    @def_function.function
    def f():
      gen_resource_variable_ops.assign_variable_op(v.handle, 1)
      ops.get_default_graph().experimental_acd_manager.run_independently(
          gen_resource_variable_ops.assign_variable_op(v.handle, 2))

    # A function with two identical ops, should cause a data race in most
    # conditions.
    var_values = set()
    for _ in range(10000):
      self.evaluate(f())
      var_values.add(
          self.evaluate(
              resource_variable_ops.read_variable_op(v.handle, dtypes.int32)))
    # With regular control dependencies, the function should always run the
    # first assign first, and the value 1 should never be seen.
    # With run_independently, assign 1 and 2 are run in parallel. Thus, when f
    # is run large number of times, we see both 1 and 2 values assigned to
    # variable v.
    self.assertSetEqual(var_values, set((1, 2)))

  def testIndependentOpsInLoop(self):
    v = resource_variable_ops.ResourceVariable(0)
    self.evaluate(variables.global_variables_initializer())

    @def_function.function
    def f():
      for i in math_ops.range(3):
        ops.get_default_graph().experimental_acd_manager.run_independently(
            gen_resource_variable_ops.assign_variable_op(v.handle, i))

    self.evaluate(f())
    # TODO(mdan): Find a more robust way to test in loops.
    self.assertEqual(
        self.evaluate(
            resource_variable_ops.read_variable_op(v.handle, dtypes.int32)), 2)

  def testNoControlDepsBetweenVariableReads(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies():
        read_op1 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        read_op2 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
      self.assertNotIn(read_op1, read_op2.control_inputs)
      self.assertNotIn(read_op2, read_op1.control_inputs)

  def testVariableReadThenWrite(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies():
        read_op1 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        read_op2 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        assign_op = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
      # Writes should have control deps from "all" reads since last write
      # or start of the code block.
      self.assertIn(read_op1, assign_op.control_inputs)
      self.assertIn(read_op2, assign_op.control_inputs)
      # There should be no control deps between reads.
      self.assertNotIn(read_op1, read_op2.control_inputs)
      self.assertNotIn(read_op2, read_op1.control_inputs)

  def testVariableWriteThenRead(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies():
        assign_op = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
        read_op1 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        read_op2 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
      # Reads should have a control dep from the last write.
      self.assertIn(assign_op, read_op1.control_inputs)
      self.assertIn(assign_op, read_op2.control_inputs)
      # There should be no control deps between reads.
      self.assertNotIn(read_op1, read_op2.control_inputs)
      self.assertNotIn(read_op2, read_op1.control_inputs)

  def testIdentityPassThrough(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies():
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        identity_handle = gen_array_ops.identity(v.handle)
        assign_op2 = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
        read_op = gen_resource_variable_ops.read_variable_op(
            identity_handle, v.dtype).op
      # Read should have a control dep from second last write even
      # with Identity applied to resource.
      self.assertIn(assign_op2, read_op.control_inputs)

  def testVariableReadsInOpsWithMustRun(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies() as c:
        read_op = gen_resource_variable_ops.read_variable_op(v.handle,
                                                             v.dtype).op
        # Read ops get added to control outputs only if they have consumers.
        c.mark_as_return(read_op.outputs[0])
      self.assertIn(read_op, c.ops_which_must_run)

  def testVariableMultipleReadsAndWrites(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies() as c:
        # 2 reads -> 2 writes -> 2 reads -> 2 writes.
        read_op1 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        read_op2 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        assign_op1 = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
        assign_op2 = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
        read_op3 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        read_op4 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        assign_op3 = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
        assign_op4 = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
        # Read ops get added to control outputs only if they have consumers.
        c.mark_as_return(read_op1.outputs[0])
        c.mark_as_return(read_op2.outputs[0])
        c.mark_as_return(read_op3.outputs[0])
        c.mark_as_return(read_op4.outputs[0])

      # Verify the control edges.
      self.assertIn(read_op1, assign_op1.control_inputs)
      self.assertIn(read_op2, assign_op1.control_inputs)
      self.assertIn(assign_op1, assign_op2.control_inputs)
      self.assertIn(assign_op2, read_op3.control_inputs)
      self.assertIn(assign_op2, read_op4.control_inputs)
      self.assertIn(read_op3, assign_op3.control_inputs)
      self.assertIn(read_op4, assign_op3.control_inputs)
      self.assertIn(assign_op3, assign_op4.control_inputs)

      # There should be no control deps between reads.
      read_ops = [read_op1, read_op2, read_op3, read_op4]
      for src_op, tgt_op in itertools.product(read_ops, read_ops):
        self.assertNotIn(src_op, tgt_op.control_inputs)

      # Reads must be in `ops_which_must_run`.
      self.assertIn(read_op1, c.ops_which_must_run)
      self.assertIn(read_op2, c.ops_which_must_run)
      self.assertIn(read_op3, c.ops_which_must_run)
      self.assertIn(read_op4, c.ops_which_must_run)
      # Last write must be in `ops_which_must_run`.
      self.assertIn(assign_op4, c.ops_which_must_run)

  def testWriteFileThenReadFile(self):
    with context.graph_mode(), ops.Graph().as_default():
      path = constant_op.constant(os.path.join(self.get_temp_dir(), "note.txt"))
      content = constant_op.constant("hello")
      with acd.AutomaticControlDependencies() as c:
        write_op = io_ops.write_file(path, content)
        read_op = io_ops.read_file(path).op
        match_op = io_ops.matching_files(path).op
      # Read ops should wait for the prior write, run in parallel with each
      # other, and not be forced into `ops_which_must_run` when unused.
      self.assertIn(write_op, read_op.control_inputs)
      self.assertIn(write_op, match_op.control_inputs)
      self.assertNotIn(read_op, match_op.control_inputs)
      self.assertNotIn(match_op, read_op.control_inputs)
      self.assertNotIn(read_op, c.ops_which_must_run)
      self.assertNotIn(match_op, c.ops_which_must_run)

  def testReadFileThenWriteFile(self):
    with context.graph_mode(), ops.Graph().as_default():
      path = constant_op.constant(os.path.join(self.get_temp_dir(), "note.txt"))
      content = constant_op.constant("hello")
      with acd.AutomaticControlDependencies():
        read_op1 = io_ops.read_file(path).op
        read_op2 = io_ops.read_file(path).op
        write_op = io_ops.write_file(path, content)
      # Write op should wait for prior reads; reads stay parallel.
      self.assertIn(read_op1, write_op.control_inputs)
      self.assertIn(read_op2, write_op.control_inputs)
      self.assertNotIn(read_op1, read_op2.control_inputs)
      self.assertNotIn(read_op2, read_op1.control_inputs)

  def testWriteAndReadFileInFunction(self):
    path = constant_op.constant(os.path.join(self.get_temp_dir(), "note.txt"))
    content = constant_op.constant("hello")

    @def_function.function
    def save_and_read(p, text):
      io_ops.write_file(p, text)
      return io_ops.read_file(p)

    concrete = save_and_read.get_concrete_function(path, content)
    ops_list = concrete.graph.get_operations()
    write_ops = [op for op in ops_list if op.type == "WriteFile"]
    read_ops = [op for op in ops_list if op.type == "ReadFile"]
    self.assertLen(write_ops, 1)
    self.assertLen(read_ops, 1)
    self.assertIn(write_ops[0], read_ops[0].control_inputs)
    self.assertEqual(self.evaluate(save_and_read(path, content)), b"hello")

  def testFileReadInFunctionalAndControlFlowOps(self):

    def nested_fn_read(p):

      @def_function.function
      def inner(q):
        return io_ops.read_file(q)

      @def_function.function
      def outer_read(q):
        return inner(q)

      return outer_read(p)

    def cond_read(p):
      return cond.cond(
          constant_op.constant(True),
          lambda: io_ops.read_file(p),
          lambda: constant_op.constant(""),
      )

    def while_read(p):
      return while_loop.while_loop(
          lambda _: True,
          lambda _: io_ops.read_file(p),
          [constant_op.constant("")],
          maximum_iterations=1,
      )

    def case_read(p):
      return control_flow_switch_case.switch_case(
          constant_op.constant(0),
          [lambda: io_ops.read_file(p), lambda: constant_op.constant("")],
      )

    cases = [
        ("nested_fn", nested_fn_read, "PartitionedCall"),
        ("cond", cond_read, "StatelessIf"),
        ("while", while_read, "StatelessWhile"),
        ("case", case_read, "StatelessCase"),
    ]
    c1 = constant_op.constant("first")
    c2 = constant_op.constant("second")

    for tag, build_read, expected_op_type in cases:
      file_path = os.path.join(self.get_temp_dir(), f"note_{tag}.txt")
      path = constant_op.constant(file_path)

      @def_function.function
      def write_read_write(p, t1, t2, reader=build_read):
        io_ops.write_file(p, t1, name="write1")
        out = reader(p)
        io_ops.write_file(p, t2, name="write2")
        return out

      concrete = write_read_write.get_concrete_function(path, c1, c2)
      ops_list = concrete.graph.get_operations()
      w1 = [op for op in ops_list if op.type == "WriteFile" and "1" in op.name]
      w2 = [op for op in ops_list if op.type == "WriteFile" and "2" in op.name]
      f_ops = [op for op in ops_list if op.type == expected_op_type]
      self.assertLen(w1, 1)
      self.assertLen(w2, 1)
      self.assertLen(f_ops, 1)
      self.assertIn(w1[0], f_ops[0].control_inputs)
      self.assertIn(f_ops[0], w2[0].control_inputs)
      self.assertEqual(
          self.evaluate(write_read_write(path, c1, c2)), b"first", msg=tag
      )
      self.assertEqual(
          self.evaluate(io_ops.read_file(path)), b"second", msg=tag
      )

  def testMixedVariableAndFileWriteOrderedBeforeReadFile(self):
    v1 = resource_variable_ops.ResourceVariable(0)
    v2 = resource_variable_ops.ResourceVariable(0)
    self.evaluate(variables.global_variables_initializer())
    path = constant_op.constant(
        os.path.join(self.get_temp_dir(), "mixed_var_file.txt")
    )
    content = constant_op.constant("mixed")

    @def_function.function
    def step_and_write(p, text):
      v1.assign_add(1)
      io_ops.write_file(p, text)

    @def_function.function
    def run_mixed(p, text):
      step_and_write(p, text)
      return io_ops.read_file(p)

    concrete = run_mixed.get_concrete_function(path, content)
    ops_list = concrete.graph.get_operations()
    calls = [op for op in ops_list if op.type == "StatefulPartitionedCall"]
    reads = [op for op in ops_list if op.type == "ReadFile"]
    self.assertLen(calls, 1)
    self.assertLen(reads, 1)
    self.assertIn(calls[0], reads[0].control_inputs)
    self.assertEqual(self.evaluate(run_mixed(path, content)), b"mixed")
    self.assertEqual(self.evaluate(v1.read_value()), 1)

    # Disjoint resource-only functions must remain unserialized.
    @def_function.function
    def inc1():
      v1.assign_add(1)

    @def_function.function
    def inc2():
      v2.assign_add(1)

    @def_function.function
    def run_disjoint():
      inc1()
      inc2()

    disjoint_ops = run_disjoint.get_concrete_function().graph.get_operations()
    d_calls = [
        op for op in disjoint_ops if op.type == "StatefulPartitionedCall"
    ]
    self.assertLen(d_calls, 2)
    self.assertNotIn(d_calls[0], d_calls[1].control_inputs)
    self.assertNotIn(d_calls[1], d_calls[0].control_inputs)

  def testSendInOpsWithMustRun(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies() as c:
        send_op = gen_sendrecv_ops.send(v, "x", "/", 0, "/")

      # Send must be in `ops_which_must_run`.
      self.assertIn(send_op, c.ops_which_must_run)

  def _testVariableReadInFunctionalOp(self, build_functional_op, op_type):
    v = resource_variable_ops.ResourceVariable(1.0)
    self.evaluate(variables.global_variables_initializer())

    @def_function.function
    def read_var_in_while():
      gen_resource_variable_ops.read_variable_op(
          v.handle, v.dtype, name="read1")

      result = build_functional_op(v)
      gen_resource_variable_ops.read_variable_op(
          v.handle, v.dtype, name="read2")
      gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
      return result

    func_graph = read_var_in_while.get_concrete_function().graph
    assert len(func_graph.inputs) == 1

    def get_op(op_type, sub_name):
      operations = [
          op for op in func_graph.get_operations()
          if op.type == op_type and sub_name in op.name
      ]
      assert len(operations) == 1
      return operations[0]

    read1 = get_op("ReadVariableOp", "read1")
    functional_op = get_op(op_type, "")
    read2 = get_op("ReadVariableOp", "read2")
    assign_op = get_op("AssignVariableOp", "")
    # Since the functional op only has reads, previous reads e.g. read1 do not\
    # have a control edge to it and next future reads e.g. read2 do not have a
    # control edge from it.
    self.assertNotIn(read1, functional_op.control_inputs)
    self.assertNotIn(functional_op, read2.control_inputs)
    self.assertIn(read1, assign_op.control_inputs)
    self.assertIn(read2, assign_op.control_inputs)
    self.assertIn(functional_op, assign_op.control_inputs)

  def testVariableReadInWhileLoop(self):

    def build_functional_op(v):

      def body(_):
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return while_loop.while_loop(
          lambda i: True, body, [0.0], maximum_iterations=1)

    self._testVariableReadInFunctionalOp(build_functional_op, "While")

  def testVariableReadInCondTrueBranch(self):

    def build_functional_op(v):

      def then_branch():
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      def else_branch():
        return array_ops.zeros([], v.dtype)

      return cond.cond(
          constant_op.constant(True), then_branch, else_branch)

    self._testVariableReadInFunctionalOp(build_functional_op, "If")

  def testVariableReadInCondFalseBranch(self):

    def build_functional_op(v):

      def then_branch():
        return array_ops.zeros([], v.dtype)

      def else_branch():
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return cond.cond(
          constant_op.constant(False), then_branch, else_branch)

    self._testVariableReadInFunctionalOp(build_functional_op, "If")

  def testVariableReadInCaseBranch0(self):

    def build_functional_op(v):

      def branch0():
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      def branch1():
        return array_ops.zeros([], v.dtype)

      return control_flow_switch_case.switch_case(
          constant_op.constant(0), [branch0, branch1])

    self._testVariableReadInFunctionalOp(build_functional_op, "Case")

  def testVariableReadInCaseBranch1(self):

    def build_functional_op(v):

      def branch0():
        return array_ops.zeros([], v.dtype)

      def branch1():
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return control_flow_switch_case.switch_case(
          constant_op.constant(0), [branch0, branch1])

    self._testVariableReadInFunctionalOp(build_functional_op, "Case")

  def testVariableReadInFunction(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_read():
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return fn_with_read()

    self._testVariableReadInFunctionalOp(build_functional_op,
                                         "StatefulPartitionedCall")

  def testVariableReadInNestedFunction(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_read():

        @def_function.function
        def inner_fn():
          return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

        return inner_fn()

      return fn_with_read()

    self._testVariableReadInFunctionalOp(build_functional_op,
                                         "StatefulPartitionedCall")

  def testVariableReadInWhileInInnerFunc(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_read():

        @def_function.function
        def inner_fn():

          def body(_):
            return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

          return while_loop.while_loop(
              lambda i: True, body, [0.0], maximum_iterations=1)

        return inner_fn()

      return fn_with_read()

    self._testVariableReadInFunctionalOp(build_functional_op,
                                         "StatefulPartitionedCall")

  def testVariableReadInCondInInnerFunc(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_read():

        @def_function.function
        def inner_fn():

          def then_branch():
            return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

          def else_branch():
            return array_ops.zeros([], v.dtype)

          return cond.cond(
              constant_op.constant(True), then_branch, else_branch)

        return inner_fn()

      return fn_with_read()

    self._testVariableReadInFunctionalOp(build_functional_op,
                                         "StatefulPartitionedCall")

  def _testVariableWriteInFunctionalOp(self, build_functional_op, op_type):
    v = resource_variable_ops.ResourceVariable(1.0)
    self.evaluate(variables.global_variables_initializer())

    @def_function.function
    def write_var_in_while():
      gen_resource_variable_ops.read_variable_op(
          v.handle, v.dtype, name="read1")

      result = build_functional_op(v)
      gen_resource_variable_ops.read_variable_op(
          v.handle, v.dtype, name="read2")
      gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
      return result

    func_graph = write_var_in_while.get_concrete_function().graph
    assert len(func_graph.inputs) == 1

    def get_op(op_type, sub_name):
      operations = [
          op for op in func_graph.get_operations()
          if op.type == op_type and sub_name in op.name
      ]
      assert len(operations) == 1
      return operations[0]

    read1 = get_op("ReadVariableOp", "read1")
    functional_op = get_op(op_type, "")
    read2 = get_op("ReadVariableOp", "read2")
    assign_op = get_op("AssignVariableOp", "")
    # Since the While has writes, it has control edges from previous reads
    # e.g. `read1` and to future reads(`read2`) and writes(`assign_op`).
    self.assertIn(read1, functional_op.control_inputs)
    self.assertIn(functional_op, read2.control_inputs)
    self.assertIn(read2, assign_op.control_inputs)
    self.assertIn(functional_op, assign_op.control_inputs)

  def testVariableWriteInWhileLoop(self):

    def build_functional_op(v):

      def body(_):
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return while_loop.while_loop(
          lambda i: True, body, [0.0], maximum_iterations=1)

    self._testVariableWriteInFunctionalOp(build_functional_op, "While")

  def testVariableWriteInCondTrueBranch(self):

    def build_functional_op(v):

      def then_branch():
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      def else_branch():
        return array_ops.zeros([], v.dtype)

      return cond.cond(
          constant_op.constant(True), then_branch, else_branch)

    self._testVariableWriteInFunctionalOp(build_functional_op, "If")

  def testVariableWriteInCondFalseBranch(self):

    def build_functional_op(v):

      def then_branch():
        return array_ops.zeros([], v.dtype)

      def else_branch():
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return cond.cond(
          constant_op.constant(False), then_branch, else_branch)

    self._testVariableWriteInFunctionalOp(build_functional_op, "If")

  def testVariableWriteInCaseBranch0(self):

    def build_functional_op(v):

      def branch0():
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      def branch1():
        return array_ops.zeros([], v.dtype)

      return control_flow_switch_case.switch_case(
          constant_op.constant(0), [branch0, branch1])

    self._testVariableWriteInFunctionalOp(build_functional_op, "Case")

  def testVariableWriteInCaseBranch1(self):

    def build_functional_op(v):

      def branch0():
        return array_ops.zeros([], v.dtype)

      def branch1():
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return control_flow_switch_case.switch_case(
          constant_op.constant(0), [branch0, branch1])

    self._testVariableWriteInFunctionalOp(build_functional_op, "Case")

  def testVariableWriteInFunction(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_write():
        gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
        return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

      return fn_with_write()

    self._testVariableWriteInFunctionalOp(build_functional_op,
                                          "StatefulPartitionedCall")

  def testVariableWriteInNestedFunction(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_write():

        @def_function.function
        def inner_fn():
          gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
          return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

        return inner_fn()

      return fn_with_write()

    self._testVariableWriteInFunctionalOp(build_functional_op,
                                          "StatefulPartitionedCall")

  def testVariableWriteInWhileInInnerFunc(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_write():

        @def_function.function
        def inner_fn():

          def body(_):
            gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
            return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

          return while_loop.while_loop(
              lambda i: True, body, [0.0], maximum_iterations=1)

        return inner_fn()

      return fn_with_write()

    self._testVariableWriteInFunctionalOp(build_functional_op,
                                          "StatefulPartitionedCall")

  def testVariableWriteInCondInInnerFunc(self):

    def build_functional_op(v):

      @def_function.function
      def fn_with_write():

        @def_function.function
        def inner_fn():

          def then_branch():
            gen_resource_variable_ops.assign_variable_op(v.handle, v + 1)
            return gen_resource_variable_ops.read_variable_op(v.handle, v.dtype)

          def else_branch():
            return array_ops.zeros([], v.dtype)

          return cond.cond(
              constant_op.constant(True), then_branch, else_branch)

        return inner_fn()

      return fn_with_write()

    self._testVariableWriteInFunctionalOp(build_functional_op,
                                          "StatefulPartitionedCall")

  @test_util.run_v1_only("b/120545219")
  def testCondMustRun(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      p = array_ops.placeholder(dtype=dtypes.bool)
      with acd.AutomaticControlDependencies() as c:

        def true_fn():
          v.assign(v + 1)
          return 0.0

        def false_fn():
          v.assign(v + 4)
          return 1.0

        cond.cond(p, true_fn, false_fn)
        val = v.read_value()
        val = c.mark_as_return(val)
      self.assertAllEqual(val.eval(feed_dict={p: False}), 5.0)
      self.assertAllEqual(val.eval(feed_dict={p: True}), 6.0)

  @test_util.run_v1_only("b/120545219")
  def testCondMustRunSeparateRead(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      p = array_ops.placeholder(dtype=dtypes.bool)
      with acd.AutomaticControlDependencies() as c:

        def true_fn():
          v.assign(v + 1)
          return 0.0

        def false_fn():
          v.assign(v + 4)
          return 1.0

        cond.cond(p, true_fn, false_fn)
        one = constant_op.constant(1.0)
        one = c.mark_as_return(one)
      one.eval(feed_dict={p: False})
      self.assertAllEqual(v.read_value(), 5.0)
      one.eval(feed_dict={p: True})
      self.assertAllEqual(v.read_value(), 6.0)

  @test_util.run_v1_only("b/120545219")
  def testCondNested(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      p = array_ops.placeholder(dtype=dtypes.bool)
      q = array_ops.placeholder(dtype=dtypes.bool)
      with acd.AutomaticControlDependencies() as c:

        def true_fn():
          v.assign(v + 1, name="true")
          return 1.0

        def false_fn():

          def inner_true_fn():
            v.assign(v * 2, name="false_true")
            return 2.0

          def inner_false_fn():
            v.assign(v * 3, name="false_false")
            return 3.0

          cond.cond(q, inner_true_fn, inner_false_fn)
          return 1.0

        cond.cond(p, true_fn, false_fn)
        with ops.name_scope("final"):
          val = v.read_value()
        val = c.mark_as_return(val)
      self.assertAllEqual(val.eval(feed_dict={p: False, q: False}), 3.0)
      self.assertAllEqual(val.eval(feed_dict={p: False, q: True}), 6.0)
      self.assertAllEqual(val.eval(feed_dict={p: True, q: True}), 7.0)
      self.assertAllEqual(val.eval(feed_dict={p: True, q: False}), 8.0)

  @test_util.run_v1_only("b/120545219")
  def testCondOneBranch(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      p = array_ops.placeholder(dtype=dtypes.bool)
      with acd.AutomaticControlDependencies() as c:

        def true_fn():
          return 0.0

        def false_fn():
          v.assign(v + 4)
          return 1.0

        cond.cond(p, true_fn, false_fn)
        val = v.read_value()
        val = c.mark_as_return(val)
      self.assertAllEqual(val.eval(feed_dict={p: False}), 5.0)
      self.assertAllEqual(val.eval(feed_dict={p: True}), 5.0)

  @test_util.run_v1_only("b/120545219")
  def testCondOneBranchUpdateBefore(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      p = array_ops.placeholder(dtype=dtypes.bool)
      with acd.AutomaticControlDependencies() as c:
        v.assign(v * 2)

        def true_fn():
          return 0.0

        def false_fn():
          v.assign(v + 4)
          return 1.0

        cond.cond(p, true_fn, false_fn)
        val = v.read_value()
        val = c.mark_as_return(val)
      self.assertAllEqual(val.eval(feed_dict={p: False}), 6.0)
      self.assertAllEqual(val.eval(feed_dict={p: True}), 12.0)

  @test_util.run_v1_only("b/120545219")
  def testCondOneBranchUpdateAfter(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      p = array_ops.placeholder(dtype=dtypes.bool)
      with acd.AutomaticControlDependencies() as c:

        def true_fn():
          return 0.0

        def false_fn():
          v.assign(v + 4)
          return 1.0

        cond.cond(p, true_fn, false_fn)
        v.assign(v * 2)
        val = v.read_value()
        val = c.mark_as_return(val)
      self.assertAllEqual(val.eval(feed_dict={p: False}), 10.0)
      self.assertAllEqual(val.eval(feed_dict={p: True}), 20.0)

  def testFunctionWhileLoopWithCapturedLoopVars(self):
    n = 3
    x = constant_op.constant(list(range(n)))

    @def_function.function
    def loop():
      c = lambda i, x: i < n
      b = lambda i, x: (i + 1, x + 1)
      i, out = while_loop.while_loop(c, b, (0, x))
      return i, out

    i, out = loop()
    self.assertEqual(int(i), 3)
    self.assertAllEqual(out, [3, 4, 5])

  def testDecorator(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())

      @acd.automatic_control_dependencies
      def f():
        v.assign(v + 1)
        v.assign(2 * v)
        return v.read_value()

      self.assertAllEqual(f(), 4.0)

  def testOptimizerInFunction(self):
    def loss(v):
      return v**2

    optimizer = momentum.MomentumOptimizer(learning_rate=1.0, momentum=1.0)

    @def_function.function
    def train():
      grad = backprop.implicit_grad(loss)(self.v)
      optimizer.apply_gradients(grad)
      return self.v.read_value()

    self.v = resource_variable_ops.ResourceVariable(1.0)
    value = train()
    self.assertEqual(value.numpy(), -1.0)

  def testReturningNonTensorRaisesError(self):
    optimizer = momentum.MomentumOptimizer(learning_rate=1.0, momentum=1.0)
    optimizer.apply_gradients = def_function.function(optimizer.apply_gradients)
    v = resource_variable_ops.ResourceVariable(1.0)
    grad = backprop.implicit_grad(lambda v: v**2)(v)

    with self.assertRaisesRegex(TypeError,
                                ".*must return zero or more Tensors.*"):
      # TODO(akshayka): We might want to allow defun-ing Python functions
      # that return operations (and just execute the op instead of running it).
      optimizer.apply_gradients(grad)

  # TODO(b/111663004): This should work when the outer context is graph
  # building.
  def testOptimizerNonSlotVarsInFunctionNoError(self):
    def loss(v):
      return v**2

    optimizer = adam.AdamOptimizer(learning_rate=1.0)

    @def_function.function
    def train():
      grad = backprop.implicit_grad(loss)(self.v)
      optimizer.apply_gradients(grad)
      return self.v.read_value()

    self.v = resource_variable_ops.ResourceVariable(1.0)
    train()

  def testOptimizerInFunctionWithCapturedVariable(self):
    v = resource_variable_ops.ResourceVariable(1.0)
    def loss():
      return v**2

    optimizer = momentum.MomentumOptimizer(learning_rate=1.0, momentum=1.0)

    @def_function.function
    def train():
      grad = backprop.implicit_grad(loss)()
      optimizer.apply_gradients(grad)

    train()
    self.assertEqual(v.numpy(), -1.0)

  def testRepeatedResourceInput(self):
    var = resource_variable_ops.ResourceVariable(1.0)

    @def_function.function
    def inner(var1, var2):
      return (resource_variable_ops.read_variable_op(var1, dtypes.float32) +
              resource_variable_ops.read_variable_op(var2, dtypes.float32))

    @def_function.function
    def outer():
      return inner(var.handle, var.handle)

    self.assertEqual(self.evaluate(outer()), 2.0)

  def testManualControlDepMonitoringAttrNotAdded(self):
    with context.graph_mode(), self.cached_session():
      v = resource_variable_ops.ResourceVariable(1.0)
      self.evaluate(variables.global_variables_initializer())
      with acd.AutomaticControlDependencies():
        read_op1 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        read_op2 = gen_resource_variable_ops.read_variable_op(
            v.handle, v.dtype).op
        assign_op = gen_resource_variable_ops.assign_variable_op(
            v.handle, v + 1)
      # Writes should have control deps automatically added from "all" reads
      # since last write or start of the code block.
      self.assertIn(read_op1, assign_op.control_inputs)
      self.assertIn(read_op2, assign_op.control_inputs)
      # But, we shouldn't add the monitoring attribute in this case.
      with self.assertRaises(ValueError):
        assign_op.get_attr("_has_manual_control_dependencies")
      with self.assertRaises(ValueError):
        read_op1.get_attr("_has_manual_control_dependencies")
      with self.assertRaises(ValueError):
        read_op2.get_attr("_has_manual_control_dependencies")

  def testReadOnlyResourceInputsUnsorted(self):
    from tensorflow.python.framework import auto_control_deps_utils as acd_utils
    from unittest import mock

    attr = acd_utils.READ_ONLY_RESOURCE_INPUTS_ATTR

    def get_attr_returning(indices):
      def _get_attr(name):
        if name == attr:
          return indices
        raise ValueError()

      return _get_attr

    # 1. Unsorted inputs
    input0 = mock.MagicMock()
    input0.dtype = dtypes.resource
    input1 = mock.MagicMock()
    input1.dtype = dtypes.int32
    input2 = mock.MagicMock()
    input2.dtype = dtypes.resource

    op = mock.MagicMock()
    op.type = "SomeOp"
    op.inputs = [input0, input1, input2]
    op.get_attr.side_effect = get_attr_returning([2, 0])

    # _get_read_only_resource_input_indices_op returns both indices, sorted.
    self.assertEqual(
        acd_utils._get_read_only_resource_input_indices_op(op), [0, 2]
    )

    # get_read_write_resource_inputs marks both as reads, none as writes.
    reads, writes = acd_utils.get_read_write_resource_inputs(op)
    self.assertIn(input0, reads)
    self.assertIn(input2, reads)
    self.assertEqual(len(writes), 0)

    # 2. Empty indices
    op2 = mock.MagicMock()
    op2.type = "SomeOp"
    op2.inputs = [input0, input1, input2]
    op2.get_attr.side_effect = get_attr_returning([])

    self.assertEqual(
        acd_utils._get_read_only_resource_input_indices_op(op2), []
    )
    reads2, writes2 = acd_utils.get_read_write_resource_inputs(op2)
    self.assertEqual(len(reads2), 0)
    self.assertIn(input0, writes2)
    self.assertIn(input2, writes2)

    # 3. Mixed reads and writes (index 0 is read, index 2 is write)
    op3 = mock.MagicMock()
    op3.type = "SomeOp"
    op3.inputs = [input0, input1, input2]
    op3.get_attr.side_effect = get_attr_returning([0])

    self.assertEqual(
        acd_utils._get_read_only_resource_input_indices_op(op3), [0]
    )
    reads3, writes3 = acd_utils.get_read_write_resource_inputs(op3)
    self.assertIn(input0, reads3)
    self.assertNotIn(input2, reads3)
    self.assertIn(input2, writes3)
    self.assertNotIn(input0, writes3)


if __name__ == "__main__":
  ops.enable_eager_execution()
  test.main()
