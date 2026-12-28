// RUN: emitters_opt %s -xtile-legalize-i1-storage -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: xtile.entry_func @i1_nd_extract_insert(
// CHECK-SAME:    %[[IN:[^:]+]]: memref<16x32xi8>,
// CHECK-SAME:    %[[OUT:[^:]+]]: memref<16x32xi8>,
// CHECK-SAME:    %[[UNUSED:[^:]+]]: memref<8xi8>,
// CHECK-SAME:    %[[PID:[^:]+]]: index)
xtile.entry_func @i1_nd_extract_insert(
    %in: memref<16x32xi1>,
    %out: memref<16x32xi1>,
    %unused: memref<8xi1>,
    %pid: index) {
  %c0 = arith.constant 0 : index
  // CHECK-NOT: builtin.unrealized_conversion_cast
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<4x8xi8>
  // CHECK: %[[LOAD:.*]] = xtile.extract %[[IN]][%[[PID]], %{{.*}}] [4, 8] [1, 1] : memref<16x32xi8> -> tensor<4x8xi8>
  // CHECK: %[[CMP:.*]] = arith.cmpi ne, %[[LOAD]], %[[ZERO]] : tensor<4x8xi8>
  // CHECK: %[[EXT:.*]] = arith.extui %[[CMP]] : tensor<4x8xi1> to tensor<4x8xi8>
  // CHECK: xtile.insert %[[EXT]] into %[[OUT]][%[[PID]], %{{.*}}] [4, 8] [1, 1] : tensor<4x8xi8> -> memref<16x32xi8>
  %tile = xtile.extract %in[%pid, %c0] [4, 8] [1, 1] : memref<16x32xi1> -> tensor<4x8xi1>
  xtile.insert %tile into %out[%pid, %c0] [4, 8] [1, 1] : tensor<4x8xi1> -> memref<16x32xi1>
  xtile.return
}

// -----

// CHECK-LABEL: xtile.entry_func @i1_scalar_extract_insert(
// CHECK-SAME:    %[[IN:[^:]+]]: memref<i8>,
// CHECK-SAME:    %[[OUT:[^:]+]]: memref<i8>,
// CHECK-SAME:    %[[PID:[^:]+]]: index)
xtile.entry_func @i1_scalar_extract_insert(
    %in: memref<i1>,
    %out: memref<i1>,
    %pid: index) {
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<i8>
  // CHECK: %[[LOAD:.*]] = xtile.extract %[[IN]][] [] [] : memref<i8> -> tensor<i8>
  // CHECK: %[[CMP:.*]] = arith.cmpi ne, %[[LOAD]], %[[ZERO]] : tensor<i8>
  // CHECK: %[[EXT:.*]] = arith.extui %[[CMP]] : tensor<i1> to tensor<i8>
  // CHECK: xtile.insert %[[EXT]] into %[[OUT]][] [] [] : tensor<i8> -> memref<i8>
  %tile = xtile.extract %in[] [] [] : memref<i1> -> tensor<i1>
  xtile.insert %tile into %out[] [] [] : tensor<i1> -> memref<i1>
  xtile.return
}

// -----

// CHECK-LABEL: xtile.entry_func @i1_select_buffer_with_and_without_offset(
// CHECK-SAME:    %[[OUT_TBL:[^:]+]]: memref<2xi64>,
// CHECK-SAME:    %[[SCRATCH_TBL:[^:]+]]: memref<2xi64>,
// CHECK-SAME:    %{{[^:]+}}: memref<2xi64>,
// CHECK-SAME:    %{{[^:]+}}: index,
// CHECK-SAME:    %[[PID:[^:]+]]: index) attributes {has_rank, has_signal_buffer, num_scratch_buffers = 1 : i32}
xtile.entry_func @i1_select_buffer_with_and_without_offset(
    %out_tbl: memref<2xi64>,
    %scratch_tbl: memref<2xi64>,
    %signal_tbl: memref<2xi64>,
    %rank: index,
    %pid: index) attributes {
      has_rank, has_signal_buffer, num_scratch_buffers = 1 : i32} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  // CHECK-NOT: builtin.unrealized_conversion_cast
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<4xi8>
  // CHECK: %[[SCRATCH:.*]] = xtile.select_buffer %[[SCRATCH_TBL]][%{{.*}}] offset %{{.*}} : memref<2xi64> -> memref<64xi8>
  // CHECK: %[[RAW:.*]] = xtile.extract %[[SCRATCH]][%[[PID]]] [4] [1] : memref<64xi8> -> tensor<4xi8>
  // CHECK: %[[UNPACKED:.*]] = arith.cmpi ne, %[[RAW]], %[[ZERO]] : tensor<4xi8>
  // CHECK: %[[OUT:.*]] = xtile.select_buffer %[[OUT_TBL]][%{{.*}}] : memref<2xi64> -> memref<64xi8>
  // CHECK: %[[PACKED:.*]] = arith.extui %[[UNPACKED]] : tensor<4xi1> to tensor<4xi8>
  // CHECK: xtile.insert %[[PACKED]] into %[[OUT]][%[[PID]]] [4] [1] : tensor<4xi8> -> memref<64xi8>
  %unused_buf = xtile.select_buffer %out_tbl[%c0] : memref<2xi64> -> memref<64xi1>
  %scratch = xtile.select_buffer %scratch_tbl[%c1] offset %c128 : memref<2xi64> -> memref<64xi1>
  %tile = xtile.extract %scratch[%pid] [4] [1] : memref<64xi1> -> tensor<4xi1>
  %out = xtile.select_buffer %out_tbl[%c0] : memref<2xi64> -> memref<64xi1>
  xtile.insert %tile into %out[%pid] [4] [1] : tensor<4xi1> -> memref<64xi1>
  xtile.return
}

// -----

!layout_i1 = memref<16x8xi1, #xtile.layout<[0, 1]>, #nvvm.memory_space<global>>
// CHECK-LABEL: xtile.entry_func @i1_layout_memspace(
// CHECK-SAME:    %[[IN:[^:]+]]: memref<16x8xi8, #xtile.layout<[0, 1]>, #nvvm.memory_space<global>>,
// CHECK-SAME:    %[[OUT:[^:]+]]: memref<8xi8>,
// CHECK-SAME:    %[[PID:[^:]+]]: index)
xtile.entry_func @i1_layout_memspace(
    %in: !layout_i1,
    %out: memref<8xi1>,
    %pid: index) {
  %c0 = arith.constant 0 : index
  // CHECK: %[[LOAD:.*]] = xtile.extract %[[IN]][%[[PID]], %{{.*}}] [1, 8] [1, 1] : memref<16x8xi8, #xtile.layout<[0, 1]>, #nvvm.memory_space<global>> -> tensor<8xi8>
  // CHECK: %[[CMP:.*]] = arith.cmpi ne, %[[LOAD]], %{{.*}} : tensor<8xi8>
  // CHECK: %[[EXT:.*]] = arith.extui %[[CMP]] : tensor<8xi1> to tensor<8xi8>
  // CHECK: xtile.insert %[[EXT]] into %[[OUT]][%{{.*}}] [8] [1] : tensor<8xi8> -> memref<8xi8>
  %tile = xtile.extract %in[%pid, %c0] [1, 8] [1, 1] : !layout_i1 -> tensor<8xi1>
  xtile.insert %tile into %out[%c0] [8] [1] : tensor<8xi1> -> memref<8xi1>
  xtile.return
}

// -----

func.func @unlegalized_func_arg_i1_extract(%in: memref<4xi1>) -> tensor<4xi1> {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{'xtile.extract' op failed to legalize i1 tile extract}}
  %tile = xtile.extract %in[%c0] [4] [1] : memref<4xi1> -> tensor<4xi1>
  return %tile : tensor<4xi1>
}

// -----

// The xtile layout on %in loads the xtile dialect, which brings in memref.
func.func @unlegalized_func_arg_i1_reinterpret_cast(%in: memref<64xi1, #xtile.layout<[0]>>, %off: index) -> memref<32xi1, strided<[1], offset: ?>> {
  // expected-error @+1 {{'memref.reinterpret_cast' op failed to legalize i1 reinterpret_cast}}
  %r = memref.reinterpret_cast %in to offset: [%off], sizes: [32], strides: [1] : memref<64xi1, #xtile.layout<[0]>> to memref<32xi1, strided<[1], offset: ?>>
  return %r : memref<32xi1, strided<[1], offset: ?>>
}

// -----

func.func private @consume(memref<8x4xi1, strided<[1, 8]>>)

xtile.entry_func @unhandled_i1_memref_consumer(%in: memref<4x8xi1>, %pid: index) {
  // expected-error @-1 {{'builtin.unrealized_conversion_cast' op unhandled i1 memref user}}
  %t = memref.transpose %in (d0, d1) -> (d1, d0) : memref<4x8xi1> to memref<8x4xi1, strided<[1, 8]>>
  func.call @consume(%t) : (memref<8x4xi1, strided<[1, 8]>>) -> ()
  xtile.return
}

// -----

// CHECK-LABEL: xtile.entry_func @i1_reinterpret_cast(
// CHECK-SAME:    %[[IN:[^:]+]]: memref<64xi8>, %[[TBL:[^:]+]]: memref<2xi64>, %[[PID:[^:]+]]: index)
xtile.entry_func @i1_reinterpret_cast(%in: memref<64xi1>, %tbl: memref<2xi64>, %pid: index) {
  // CHECK-NOT: builtin.unrealized_conversion_cast
  // CHECK: %[[R0:.*]] = memref.reinterpret_cast %[[IN]] to offset: [%[[PID]]], sizes: [32], strides: [1] : memref<64xi8> to memref<32xi8, strided<[1], offset: ?>>
  // CHECK: %[[S:.*]] = xtile.select_buffer %[[TBL]][%[[PID]]] : memref<2xi64> -> memref<64xi8>
  // CHECK: %[[R1:.*]] = memref.reinterpret_cast %[[S]] to offset: [%[[PID]]], sizes: [32], strides: [1] : memref<64xi8> to memref<32xi8, strided<[1], offset: ?>>
  // CHECK: xtile.insert %{{.*}} into %[[R1]]
  %r0 = memref.reinterpret_cast %in to offset: [%pid], sizes: [32], strides: [1] : memref<64xi1> to memref<32xi1, strided<[1], offset: ?>>
  %t0 = xtile.extract %r0[%pid] [4] [1] : memref<32xi1, strided<[1], offset: ?>> -> tensor<4xi1>
  %s = xtile.select_buffer %tbl[%pid] : memref<2xi64> -> memref<64xi1>
  %r1 = memref.reinterpret_cast %s to offset: [%pid], sizes: [32], strides: [1] : memref<64xi1> to memref<32xi1, strided<[1], offset: ?>>
  xtile.insert %t0 into %r1[%pid] [4] [1] : tensor<4xi1> -> memref<32xi1, strided<[1], offset: ?>>
  xtile.return
}

// -----

// CHECK-LABEL: xtile.entry_func @i1_gather(
// CHECK-SAME:    %[[IN:[^:]+]]: memref<16x8xi8>,
// CHECK-SAME:    %[[IDX:[^:]+]]: memref<4xi32>,
// CHECK-SAME:    %[[OUT:[^:]+]]: memref<4x4x1x4xi8>,
// CHECK-SAME:    %[[PID:[^:]+]]: index)
xtile.entry_func @i1_gather(
    %in: memref<16x8xi1>,
    %idx: memref<4xi32>,
    %out: memref<4x4x1x4xi1>,
    %pid: index) {
  %c0 = arith.constant 0 : index
  // CHECK-NOT: builtin.unrealized_conversion_cast
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : tensor<4x4x1x4xi8>
  // CHECK: %[[TIDX:.*]] = xtile.extract %[[IDX]][%{{.*}}] [4] [1]
  // CHECK: %[[LOAD:.*]] = xtile.gather %[[IN]][%[[TIDX]], %[[PID]] : tensor<4xi32>, index]
  // CHECK-SAME: <strides = [1, 1], batch_bounds = [3, 4], index_batch_dims = [1], window_dims = [1], window_steps = [1]>
  // CHECK-SAME: : memref<16x8xi8> -> tensor<4x4x1x4xi8>
  // CHECK: %[[CMP:.*]] = arith.cmpi ne, %[[LOAD]], %[[ZERO]] : tensor<4x4x1x4xi8>
  // CHECK: %[[EXT:.*]] = arith.extui %[[CMP]] : tensor<4x4x1x4xi1> to tensor<4x4x1x4xi8>
  // CHECK: xtile.insert %[[EXT]] into %[[OUT]]
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  %tile = xtile.gather %in[%tidx, %pid : tensor<4xi32>, index] <
    strides = [1, 1],
    batch_bounds = [3, 4],
    index_batch_dims = [1],
    window_dims = [1],
    window_steps = [1]
  > : memref<16x8xi1> -> tensor<4x4x1x4xi1>
  xtile.insert %tile into %out[%c0, %c0, %c0, %c0] [4, 4, 1, 4] [1, 1, 1, 1]
    : tensor<4x4x1x4xi1> -> memref<4x4x1x4xi1>
  xtile.return
}

// -----

func.func @unlegalized_func_arg_i1_gather(
    %in: memref<16xi1>, %off: index) -> tensor<4x4xi1> {
  // expected-error @+1 {{'xtile.gather' op failed to legalize i1 gather}}
  %tile = xtile.gather %in[%off : index] <
    strides = [1],
    batch_bounds = [3],
    window_dims = [0],
    window_steps = [1]
  > : memref<16xi1> -> tensor<4x4xi1>
  return %tile : tensor<4x4xi1>
}

// -----

// CHECK-LABEL: xtile.entry_func @i1_scatter(
// CHECK-SAME:    %[[VAL:[^:]+]]: memref<4x1x4xi8>,
// CHECK-SAME:    %[[IDX:[^:]+]]: memref<4xi32>,
// CHECK-SAME:    %[[DST:[^:]+]]: memref<16x8xi8>,
// CHECK-SAME:    %[[PID:[^:]+]]: index)
xtile.entry_func @i1_scatter(
    %val: memref<4x1x4xi1>,
    %idx: memref<4xi32>,
    %dst: memref<16x8xi1>,
    %pid: index) {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant dense<2> : tensor<4xi32>
  // CHECK-NOT: builtin.unrealized_conversion_cast
  // CHECK: %[[TVAL:.*]] = xtile.extract %[[VAL]]
  // CHECK-SAME: : memref<4x1x4xi8> -> tensor<4x1x4xi8>
  // CHECK: %[[UNPACKED:.*]] = arith.cmpi ne, %[[TVAL]], %{{[^ ]+}}
  // CHECK-SAME: : tensor<4x1x4xi8>
  // CHECK: %[[TIDX:.*]] = xtile.extract %[[IDX]]
  // CHECK: %[[MASK:.*]] = arith.cmpi ult, %[[TIDX]], %{{.*}} : tensor<4xi32>
  // CHECK: %[[PACKED:.*]] = arith.extui %[[UNPACKED]]
  // CHECK-SAME: : tensor<4x1x4xi1> to tensor<4x1x4xi8>
  // CHECK: xtile.scatter %[[PACKED]] into
  // CHECK-SAME: %[[DST]][%[[TIDX]], %[[PID]] : tensor<4xi32>, index]
  // CHECK-SAME: mask %[[MASK]] : tensor<4xi1> <unique = true>
  // CHECK-SAME: : tensor<4x1x4xi8> -> memref<16x8xi8>
  %tval = xtile.extract %val[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
    : memref<4x1x4xi1> -> tensor<4x1x4xi1>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  %mask = arith.cmpi ult, %tidx, %c2 : tensor<4xi32>
  xtile.scatter %tval into %dst[%tidx, %pid : tensor<4xi32>, index]
    mask %mask : tensor<4xi1> <unique = true>
    : tensor<4x1x4xi1> -> memref<16x8xi1>
  xtile.return
}

// -----

xtile.entry_func @i1_scatter_with_combiner(
    %val: memref<4x1xi1>,
    %idx: memref<4xi32>,
    %dst: memref<16xi1>,
    %pid: index) {
  %c0 = arith.constant 0 : index
  %tval = xtile.extract %val[%c0, %c0] [4, 1] [1, 1]
    : memref<4x1xi1> -> tensor<4x1xi1>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error @+1 {{'xtile.scatter' op failed to legalize i1 scatter}}
  xtile.scatter %tval into %dst[%tidx : tensor<4xi32>]
    : tensor<4x1xi1> -> memref<16xi1> {
  ^bb0(%cur: i1, %upd: i1):
    %res = arith.ori %cur, %upd : i1
    xtile.yield %res : i1
  }
  xtile.return
}

// -----

func.func @unlegalized_func_arg_i1_scatter(
    %val: tensor<4x1xi1>, %dst: memref<16xi1>, %idx: tensor<4xi32>) {
  // expected-error @+1 {{'xtile.scatter' op failed to legalize i1 scatter}}
  xtile.scatter %val into %dst[%idx : tensor<4xi32>]
    : tensor<4x1xi1> -> memref<16xi1>
  return
}

// -----

xtile.entry_func @variadic_mixed_i1_scatter(
    %v0: memref<4x1x4xf32>, %v1: memref<4x1x4xi1>, %idx: memref<4xi32>,
    %d0: memref<16x8xf32>, %d1: memref<16x8xi1>, %pid: index) {
  %c0 = arith.constant 0 : index
  %tv0 = xtile.extract %v0[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
    : memref<4x1x4xf32> -> tensor<4x1x4xf32>
  %tv1 = xtile.extract %v1[%c0, %c0, %c0] [4, 1, 4] [1, 1, 1]
    : memref<4x1x4xi1> -> tensor<4x1x4xi1>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx, %pid : tensor<4xi32>, index]
    <unique = true> : tensor<4x1x4xf32>, tensor<4x1x4xi1>
    -> memref<16x8xf32>, memref<16x8xi1>
  xtile.return
}
// CHECK-LABEL: xtile.entry_func @variadic_mixed_i1_scatter(
// CHECK-SAME:    %[[V0:[^:]+]]: memref<4x1x4xf32>,
// CHECK-SAME:    %[[V1:[^:]+]]: memref<4x1x4xi8>,
// CHECK-SAME:    %[[IDX:[^:]+]]: memref<4xi32>,
// CHECK-SAME:    %[[D0:[^:]+]]: memref<16x8xf32>,
// CHECK-SAME:    %[[D1:[^:]+]]: memref<16x8xi8>,
// CHECK-SAME:    %[[PID:[^:]+]]: index)
// CHECK-NOT: builtin.unrealized_conversion_cast
// CHECK: %[[TV0:.*]] = xtile.extract %[[V0]]
// CHECK: %[[PACKED:.*]] = arith.extui %{{[^ ]+}}
// CHECK-SAME: : tensor<4x1x4xi1> to tensor<4x1x4xi8>
// CHECK: xtile.scatter %[[TV0]], %[[PACKED]] into %[[D0]], %[[D1]]
// CHECK-SAME: <unique = true> : tensor<4x1x4xf32>, tensor<4x1x4xi8>
// CHECK-SAME: -> memref<16x8xf32>, memref<16x8xi8>

// -----

xtile.entry_func @variadic_i1_scatter_with_combiner(
    %v0: memref<4x1xf32>, %v1: memref<4x1xi1>, %idx: memref<4xi32>,
    %d0: memref<16xf32>, %d1: memref<16xi1>, %pid: index) {
  %c0 = arith.constant 0 : index
  %tv0 = xtile.extract %v0[%c0, %c0] [4, 1] [1, 1]
    : memref<4x1xf32> -> tensor<4x1xf32>
  %tv1 = xtile.extract %v1[%c0, %c0] [4, 1] [1, 1]
    : memref<4x1xi1> -> tensor<4x1xi1>
  %tidx = xtile.extract %idx[%c0] [4] [1] : memref<4xi32> -> tensor<4xi32>
  // expected-error @+1 {{'xtile.scatter' op failed to legalize i1 scatter}}
  xtile.scatter %tv0, %tv1 into %d0, %d1[%tidx : tensor<4xi32>]
    <unique = true> : tensor<4x1xf32>, tensor<4x1xi1>
    -> memref<16xf32>, memref<16xi1> {
  ^bb0(%c_f: f32, %c_b: i1, %u_f: f32, %u_b: i1):
    %rf = arith.addf %c_f, %u_f : f32
    %rb = arith.ori %c_b, %u_b : i1
    xtile.yield %rf, %rb : f32, i1
  }
  xtile.return
}
