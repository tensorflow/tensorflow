; Produced from ArrayElementwiseOpTest.MulOfExpF32 (//xla/tests:array_elementwise_ops_test)
; with XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_emitter_re=llvm --xla_gpu_dump_llvmir"
; and taking <dir>/module_0001.MulOfExpF32.1.0.ir-no-opt.ll.
;
; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target datalayout = "e-p:64:64-p1:64:64-p2:64:64-p3:32:32-p4:32:32-p5:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-A5"
target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @loop_multiply_fusion(ptr noalias readonly align 16 dereferenceable(24) %0, ptr noalias readonly align 16 dereferenceable(24) %1, ptr noalias align 256 dereferenceable(24) %2) #0 {
  %4 = call i32 @llvm.amdgcn.workitem.id.x(), !range !1
  %5 = getelementptr inbounds [6 x float], ptr %1, i32 0, i32 %4
  %6 = load float, ptr %5, align 4
  %7 = call float @llvm.exp.f32(float %6)
  %8 = getelementptr inbounds [6 x float], ptr %0, i32 0, i32 %4
  %9 = load float, ptr %8, align 4
  %10 = call float @llvm.exp.f32(float %9)
  %11 = fmul float %7, %10
  %12 = getelementptr inbounds [6 x float], ptr %2, i32 0, i32 %4
  store float %11, ptr %12, align 4
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #1

; Function Attrs: nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.exp.f32(float) #2

attributes #0 = { "amdgpu-flat-work-group-size"="6,6" "amdgpu-max-num-workgroups"="1,1,1" "uniform-work-group-size"="true" }
attributes #1 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { nocallback nocreateundeforpoison nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = !{i32 0, i32 6}
