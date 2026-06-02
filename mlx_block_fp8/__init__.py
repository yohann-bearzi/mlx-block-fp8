"""mlx_block_fp8: block FP8 (DeepSeek-V3 / MiMo) kernels for MLX.

M1 (current): exposes only `identity` — a no-op kernel used to validate
the extension mechanism end-to-end.
"""
from mlx_block_fp8._ext import identity  # noqa: F401

__all__ = ["identity"]
__version__ = "0.0.1"
