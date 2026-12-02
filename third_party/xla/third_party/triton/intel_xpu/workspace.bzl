"""Intel XPU Triton archive metadata."""

XPU_TRITON_COMMIT = "16a4acbd5c95adf7bbe37c85a791e5483ed71ff3"
XPU_TRITON_SHA256 = "f6ac14f394cb6be022c135582e5c7a1f80a0855f49e7f1ebf8c35308cfc4edb8"

def use_xpu_triton(repository_ctx):
    return repository_ctx.getenv("ENABLE_INTEL_XPU_TRITON", "").strip() == "1"
