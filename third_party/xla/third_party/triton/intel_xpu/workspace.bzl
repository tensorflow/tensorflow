"""Intel XPU Triton archive metadata."""

XPU_TRITON_COMMIT = "66ea8ff6665e46f0f51d2954dfe2272f5e7ffcb4"
XPU_TRITON_SHA256 = "50b0919b6c66d2d95f46a1ca3c90acb837a4b2e222fcdb76884dbb85630cd0a4"

def use_xpu_triton(repository_ctx):
    return repository_ctx.getenv("ENABLE_INTEL_XPU_TRITON", "").strip() == "1"
