"""Intel XPU Triton archive metadata."""

XPU_TRITON_COMMIT = "94e5d80ca97a905726ad9e02a7246a09d8e1bebb"
XPU_TRITON_SHA256 = "3defbb995b4fd10bf2426b0ae8f3688da8aa9315fd3fef0840a4d8ba060a00e6"

def use_xpu_triton(repository_ctx):
    return repository_ctx.getenv("ENABLE_INTEL_XPU_TRITON", "").strip() == "1"
