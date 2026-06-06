# mlx-block-fp8

Standalone [MLX](https://github.com/ml-explore/mlx) extension providing
**block_fp8** quantized matmul and MoE kernels for Apple Silicon (Metal).

`block_fp8` is the FP8 quantization scheme used by DeepSeek-V3 and MiMo-style
models: unpacked uint8 **E4M3** weight codes with a 2D grid of FP32 scales
(square 128×128 weight blocks share one scale). These kernels let MLX run such
models with their native quantization instead of dequantizing to bf16.

This ships as a **standalone extension** — it builds against stock upstream MLX
and is installed separately. The kernels are not part of MLX itself.

## Kernels

|Function                                                               |Use                                |Path                     |
|-----------------------------------------------------------------------|-----------------------------------|-------------------------|
|`block_fp8_qmv_fast(x, codes, scales)`                                 |dense matvec (decode, M=1)         |attention/MLP projections|
|`block_fp8_qmm_t(x, codes, scales)`                                    |dense tiled matmul (prefill, M>1)  |attention/MLP projections|
|`block_fp8_gather_qmm_rhs(x, codes, scales, indices, transpose)`       |sorted-indices MoE matmul (prefill)|MoE experts              |
|`block_fp8_gather_qmv_fast(x, codes, scales, lhs_indices, rhs_indices)`|gathered MoE matvec (decode)       |MoE experts              |

Weight layout: `codes` are unpacked E4M3 bytes `[N, K]` (or `[E, N, K]` for
experts); `scales` are FP32 `[N/128, K/128]` (or `[E, N/128, K/128]`),
`group_size=128`, `bits=8`.

## Requirements

### ⚠️ MLX **must** be built with `BUILD_SHARED_LIBS=ON`

This is the single most important requirement. A **static** MLX build bakes the
MLX runtime into `core.cpython-*.so`. When this extension loads, it gets a
*second* copy of the runtime — a duplicate command-encoder registry — so kernels
dispatched by the extension go to a different Metal command buffer than the one
Python commits. The result is **silent zeros**: kernels appear to run, no error,
but produce empty output.

Build MLX shared so there is exactly one runtime (`libmlx.dylib`) that both the
Python package and this extension link against:

```bash
# From an MLX checkout:
CMAKE_ARGS="-DBUILD_SHARED_LIBS=ON" pip install -e . --no-build-isolation
```

Verify: `core.cpython-*.so` should be ~1–2 MB and link `@rpath/libmlx.dylib`
(not a ~20 MB self-contained binary).

### Other

- Apple Silicon (Metal). Tested on M3 Ultra.
- Python 3.11+, a C++ compiler, CMake, [nanobind](https://github.com/wjakob/nanobind).
- The extension builds against **stock upstream MLX** — no MLX fork required. The
  block_fp8 kernel source is vendored into `src/block_fp8_kernels.h`, depending
  only on upstream-present headers (`fp8.h`, `utils.h`, `steel/`, etc.).

## Install

```bash
# With a shared-build MLX active in your environment:
pip install -e . --no-build-isolation -v
```

## Usage

```python
import mlx.core as mx
import mlx_block_fp8 as bfp8

# codes: [N, K] uint8 E4M3,  scales: [N/128, K/128] float32
y = bfp8.block_fp8_qmv_fast(x, codes, scales)        # decode matvec (M=1)
y = bfp8.block_fp8_qmm_t(x, codes, scales)           # prefill matmul (M>1)

# MoE (experts stacked on axis 0):
y = bfp8.block_fp8_gather_qmm_rhs(x, codes, scales, indices, transpose=True)
```

The kernels are numerically equivalent to MLX’s native quantized matmul for this
format: the dense kernels are **bit-exact** vs `mx.quantized_matmul(..., mode="block_fp8")`;
the MoE kernels match `mx.gather_qmm` to within FP8 accumulation order (~1e-3
relerr, the expected difference between two correct FP8 implementations).

## Tests

```bash
for t in tests/test_*.py; do python3 "$t"; done
```

Synthetic data, no model download required.

## MiMo-V2.5

`examples/mimo_v2_block_fp8_ext.py` is an example `mlx_lm` model file that wires
these kernels into MiMo-V2.5: dense projections use `qmv_fast`/`qmm_t`, MoE
prefill uses `gather_qmm_rhs`, and MoE decode falls through to MLX’s native
`gather_qmm` (bandwidth-bound there, with no extension speedup, and MLX’s generic
gather handles the rank-varying SwitchGLU shapes robustly).

**For full MiMo-V2.5 decode throughput, also apply the SDPA fix**
[ml-explore/mlx#3637](https://github.com/ml-explore/mlx/pull/3637), which enables
MLX’s fused attention kernel for MiMo’s asymmetric Q/V head dims (192/128).
Without it, attention falls back to a slower compiled-graph path (~4% slower
decode).

The MiMo-V2.5 MLX weights (block_fp8) are on Hugging Face: [bearzi/MiMo-V2.5-MLX](https://huggingface.co/bearzi/MiMo-V2.5-MLX).

## License

MIT.
