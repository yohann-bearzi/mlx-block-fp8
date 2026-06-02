"""mlx_block_fp8: block FP8 (DeepSeek-V3 / MiMo) kernels for MLX."""
from mlx_block_fp8._ext import identity, block_fp8_qmv_fast, block_fp8_qmm_t  # noqa: F401
__all__ = ["identity", "block_fp8_qmv_fast", "block_fp8_qmm_t"]
__version__ = "0.0.1"
