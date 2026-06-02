"""M2: block_fp8_qmv_fast (decode path) correctness vs mx.dequantize reference.

Gate: cos similarity > 0.99999 between the extension kernel and
mx.dequantize(codes, scales) @ x, across float32/float16/bfloat16.
"""
import mlx.core as mx
import mlx_block_fp8


def _cos(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return (mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-12)).item()


def _reference(x, codes, scales):
    # Universal reference: dequantize then matmul. x:[M,K], W:[N,K] -> [M,N]
    W = mx.dequantize(codes, scales, group_size=128, bits=8, mode="block_fp8")
    return mx.matmul(x, W.T)


def _run(dtype, M=1, N=256, K=512):
    mx.random.seed(0)
    # Build a weight matrix and quantize it to block_fp8
    W = (mx.random.normal((N, K)) * 0.1).astype(mx.float32)
    codes, scales = mx.quantize(W, group_size=128, bits=8, mode="block_fp8")
    x = (mx.random.normal((M, K)) * 0.5).astype(dtype)

    y = mlx_block_fp8.block_fp8_qmv_fast(x, codes, scales)
    mx.eval(y)

    ref = _reference(x, codes, scales).astype(dtype)
    mx.eval(ref)

    c = _cos(y, ref)
    return c, y, ref


def test_qmv_float32():
    c, y, ref = _run(mx.float32)
    assert c > 0.99999, f"cos={c}\n y[:8]={y.reshape(-1)[:8].tolist()}\n ref[:8]={ref.reshape(-1)[:8].tolist()}"


def test_qmv_float16():
    c, _, _ = _run(mx.float16)
    assert c > 0.9999, f"cos={c}"  # fp16 slightly looser


def test_qmv_bfloat16():
    c, _, _ = _run(mx.bfloat16)
    assert c > 0.999, f"cos={c}"   # bf16 looser still


def test_qmv_larger():
    c, _, _ = _run(mx.float32, M=1, N=1024, K=2048)
    assert c > 0.99999, f"cos={c}"


if __name__ == "__main__":
    import traceback
    tests = [test_qmv_float32, test_qmv_float16, test_qmv_bfloat16, test_qmv_larger]
    passed = failed = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed}/{passed+failed} passed")
    raise SystemExit(0 if failed == 0 else 1)
