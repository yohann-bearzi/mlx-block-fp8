"""M4a: block_fp8_gather_qmv_fast (MoE decode) vs per-expert gather reference.

Each routing entry b selects expert rhs_indices[b] and token lhs_indices[b].
Reference: for each b, dequantize expert[rhs[b]], matmul with x[lhs[b]].
Gate: cos > 0.99999 (f32).
"""
import mlx.core as mx
import mlx_block_fp8


def _cos(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return (mx.sum(a*b) / (mx.sqrt(mx.sum(a*a))*mx.sqrt(mx.sum(b*b)) + 1e-12)).item()


def _quantize_experts(W):
    # W: [E, N, K] f32 -> codes [E, N, K] uint8, scales [E, N/128, K/128] f32
    E = W.shape[0]
    codes_l, scales_l = [], []
    for e in range(E):
        c, sc = mx.quantize(W[e], group_size=128, bits=8, mode="block_fp8")
        codes_l.append(c); scales_l.append(sc)
    return mx.stack(codes_l), mx.stack(scales_l)


def _run(dtype, E=8, B=8, N=256, K=512, M=1):
    mx.random.seed(0)
    W = (mx.random.normal((E, N, K)) * 0.1).astype(mx.float32)
    codes, scales = _quantize_experts(W)

    # x: [T, M, K] token activations; lhs picks token, rhs picks expert
    T = B
    x = (mx.random.normal((T, M, K)) * 0.5).astype(dtype)
    lhs_indices = mx.arange(B, dtype=mx.uint32)              # token b -> x[b]
    rhs_indices = (mx.arange(B, dtype=mx.uint32) % E)        # token b -> expert b%E

    y = mlx_block_fp8.block_fp8_gather_qmv_fast(x, codes, scales, lhs_indices, rhs_indices)
    mx.eval(y)  # y: [B, M, N]

    # Reference: per routing entry, dequant chosen expert, matmul chosen token
    outs = []
    for b in range(B):
        e = int(rhs_indices[b].item())
        t = int(lhs_indices[b].item())
        Wd = mx.dequantize(codes[e], scales[e], group_size=128, bits=8, mode="block_fp8")
        outs.append(mx.matmul(x[t], Wd.T))  # [M, N]
    ref = mx.stack(outs).astype(dtype)       # [B, M, N]
    mx.eval(ref)

    return _cos(y, ref), y, ref


def test_gather_qmv_f32():
    c, y, ref = _run(mx.float32)
    assert c > 0.99999, f"cos={c}\n y={y.reshape(-1)[:6].tolist()}\n ref={ref.reshape(-1)[:6].tolist()}"


def test_gather_qmv_bf16():
    c, _, _ = _run(mx.bfloat16)
    assert c > 0.999, f"cos={c}"


def test_gather_qmv_more_experts():
    c, _, _ = _run(mx.float32, E=16, B=16, N=512, K=1024)
    assert c > 0.99999, f"cos={c}"


def test_gather_qmv_repeated_expert():
    # all tokens route to the same expert (common in early decode)
    c, _, _ = _run(mx.float32, E=8, B=8, N=256, K=512)
    assert c > 0.99999, f"cos={c}"


if __name__ == "__main__":
    tests = [test_gather_qmv_f32, test_gather_qmv_bf16,
             test_gather_qmv_more_experts, test_gather_qmv_repeated_expert]
    passed = failed = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"FAIL  {t.__name__}: {e}"); failed += 1
    print(f"\n{passed}/{passed+failed} passed")
    raise SystemExit(0 if failed == 0 else 1)
