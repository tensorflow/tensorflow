"""Intel XPU Triton archive metadata."""

XPU_TRITON_COMMIT = "9b92950d9abaf104c121ea0ba9cdde97d4dfd3d3"
XPU_TRITON_SHA256 = "1245dd59997c00aea100967ea5a4aff5693fc0741f9324d101b2cb5b60f37e21"

def use_xpu_triton(repository_ctx):
    return repository_ctx.getenv("ENABLE_INTEL_XPU_TRITON", "").strip() == "1"
