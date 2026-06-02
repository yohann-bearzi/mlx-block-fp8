"""M1 unit test - validate the extension mechanism works end-to-end."""
import mlx.core as mx
import mlx_block_fp8


def test_identity_float32():
    x = mx.random.normal((128, 256), dtype=mx.float32)
    y = mlx_block_fp8.identity(x)
    mx.eval(y)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert mx.array_equal(x, y).item()


def test_identity_bfloat16():
    x = mx.random.normal((64, 64)).astype(mx.bfloat16)
    y = mlx_block_fp8.identity(x)
    mx.eval(y)
    assert y.dtype == mx.bfloat16
    assert mx.array_equal(x, y).item()


def test_identity_uint8():
    x = mx.random.randint(0, 255, (128, 128), dtype=mx.uint8)
    y = mlx_block_fp8.identity(x)
    mx.eval(y)
    assert y.dtype == mx.uint8
    assert mx.array_equal(x, y).item()


def test_identity_preserves_shape():
    for shape in [(7,), (3, 5), (2, 3, 4), (2, 3, 4, 5)]:
        x = mx.random.normal(shape, dtype=mx.float32)
        y = mlx_block_fp8.identity(x)
        mx.eval(y)
        assert y.shape == shape
        assert mx.array_equal(x, y).item()


def test_identity_graph_composes():
    x = mx.random.normal((64, 128), dtype=mx.float32)
    y = mlx_block_fp8.identity(x)
    w = mx.random.normal((128, 32), dtype=mx.float32)
    z = mx.matmul(y, w)
    mx.eval(z)
    z_ref = mx.matmul(x, w)
    mx.eval(z_ref)
    assert mx.allclose(z, z_ref).item()


if __name__ == "__main__":
    import traceback
    tests = [test_identity_float32, test_identity_bfloat16, test_identity_uint8,
             test_identity_preserves_shape, test_identity_graph_composes]
    passed = failed = 0
    for t in tests:
        try:
            t(); print(f"PASS  {t.__name__}"); passed += 1
        except Exception as e:
            print(f"FAIL  {t.__name__}: {e}"); traceback.print_exc(); failed += 1
    print(f"\n{passed}/{passed + failed} passed")
    raise SystemExit(0 if failed == 0 else 1)
