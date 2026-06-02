"""M4b: block_fp8_gather_qmm_rhs (MoE prefill, sorted indices) smoke + single-expert check.

Full multi-expert correctness is deferred to M5 (ground-truth integration),
where MiMo's real SwitchGLU sorting exercises this path. Here we verify:
  1. The kernel runs and produces finite output of the right shape.
  2. Single-expert case (all indices -> expert 0) matches a plain tiled
     dequant-then-matmul, which collapses out the sorting complexity.
"""
import mlx.core as mx
import mlx_block_fp8


def _cos(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return (mx.sum(a*b) / (mx.sqrt(mx.sum(a*a))*mx.sqrt(mx.sum(b*b)) + 1e-12)).item()


def test_runs_finite_shape():
    mx.random.seed(0)
    E, M, N, K = 4, 64, 256, 512
    W = (mx.random.normal((E, N, K)) * 0.1).astype(mx.float32)
    cl, sl = [], []
    for e in range(E):
        c, sc = mx.quantize(W[e], group_size=128, bits=8, mode="block_fp8")
        cl.append(c); sl.append(sc)
    codes, scales = mx.stack(cl), mx.stack(sl)
    x = (mx.random.normal((M, K)) * 0.5).astype(mx.float32)
    # indices: one expert id per BM=16 row-block -> M/16 = 4 blocks
    n_blocks = (M + 15) // 16
    indices = (mx.arange(n_blocks, dtype=mx.uint32) % E)

    y = mlx_block_fp8.block_fp8_gather_qmm_rhs(x, codes, scales, indices, transpose=True)
    mx.eval(y)
    assert y.shape == (M, N), f"shape {y.shape} != {(M, N)}"
    assert bool(mx.all(mx.isfinite(y)).item()), "non-finite output"


def test_single_expert_matches_tiled():
    # All row-blocks route to expert 0 -> equivalent to plain qmm_t on expert 0.
    mx.random.seed(1)
    E, M, N, K = 4, 64, 256, 512
    W = (mx.random.normal((E, N, K)) * 0.1).astype(mx.float32)
    cl, sl = [], []
    for e in range(E):
        c, sc = mx.quantize(W[e], group_size=128, bits=8, mode="block_fp8")
        cl.append(c); sl.append(sc)
    codes, scales = mx.stack(cl), mx.stack(sl)
    x = (mx.random.normal((M, K)) * 0.5).astype(mx.float32)
    n_blocks = (M + 15) // 16
    indices = mx.zeros((n_blocks,), dtype=mx.uint32)  # all -> expert 0

    y = mlx_block_fp8.block_fp8_gather_qmm_rhs(x, codes, scales, indices, transpose=True)
    mx.eval(y)

    # Reference: dequant expert 0, x @ W0^T
    W0 = mx.dequantize(codes[0], scales[0], group_size=128, bits=8, mode="block_fp8")
    ref = mx.matmul(x, W0.T)
    mx.eval(ref)
    c = _cos(y, ref)
    assert c > 0.99999, f"cos={c}\n y={y.reshape(-1)[:6].tolist()}\n ref={ref.reshape(-1)[:6].tolist()}"


if __name__ == "__main__":
    tests = [test_runs_finite_shape, test_single_expert_matches_tiled]
    passed = failed = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"FAIL  {t.__name__}: {e}"); failed += 1
    print(f"\n{passed}/{passed+failed} passed")
    raise SystemExit(0 if failed == 0 else 1)
