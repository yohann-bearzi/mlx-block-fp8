#include <metal_simdgroup>
#include <metal_stdlib>

// fp8.h ships in MLX's package include dir (wired via MLX_INCLUDE_DIRS).
// Provides fp8_e4m3 used by Dequantize<8>.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/fp8.h"

using namespace metal;

static constant constexpr const int SIMD_SIZE = 32;


// --- minimal helpers (extracted from fp_quantized.h, only what qmv needs) ---

template <int bits, typename U = float>
struct Dequantize {
  U operator()(uint8_t x) {
    // block_fp8 is bits==8 -> E4M3
    return U(*(thread fp8_e4m3*)(&x));
  }
};

template <typename T, typename U, int values_per_thread>
inline void load_vector(const device T* x, thread U* x_thread) {
#pragma unroll
  for (int i = 0; i < values_per_thread; i++) {
    x_thread[i] = x[i];
  }
}

template <typename U, int values_per_thread, int bits>
inline U qdot(const device uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  for (int i = 0; i < values_per_thread; i++) {
    accum += x_thread[i] * Dequantize<8>{}(w[i]);
  }
  return scale * accum;
}

// --- the kernel (copied verbatim from fp_quantized.h:1158) ---

template <typename T>
METAL_FUNC void block_fp8_qmv_fast_impl(
    const device uint8_t* w,
    const device float* scales,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const int scale_rows,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int bits = 8;
  constexpr int group_size = 128;
  constexpr int values_per_thread = 8;
  constexpr int block_size = values_per_thread * SIMD_SIZE;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = in_vec_size;
  const int scales_per_row = in_vec_size / group_size;

  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  const int _flat_srows = (out_vec_size + group_size - 1) / group_size;
  int _shard_rows = out_vec_size, _shard_srows = _flat_srows;
  if (scale_rows != _flat_srows) {
    for (int _tp = 2; _tp <= 16; _tp <<= 1) {
      if (out_vec_size % _tp) continue;
      const int _sr = out_vec_size / _tp;
      if (scale_rows == _tp * ((_sr + group_size - 1) / group_size)) {
        _shard_rows = _sr; _shard_srows = scale_rows / _tp; break;
      }
    }
  }
  const int _sh = out_row / _shard_rows;
  const int scale_row = _sh * _shard_srows + (out_row - _sh * _shard_rows) / group_size;

  w += out_row * in_vec_size_w + simd_lid * values_per_thread;
  scales += scale_row * scales_per_row;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    load_vector<T, U, values_per_thread>(x, x_thread);
    const int sk = (k + simd_lid * values_per_thread) / group_size;
    U s = scales[sk];
    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* wl = w + row * in_vec_size_w;
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
    }
    w += block_size;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

// Simplified kernel entry: B=1 only, no batch stride params.
#define instantiate_ext_qmv(tname, type)                          \
[[host_name("block_fp8_qmv_fast_" tname "_gs_128_b_8_batch_0")]]   \
[[kernel]] void block_fp8_qmv_fast_##type(                        \
    const device uint8_t* w        [[buffer(0)]],                 \
    const device float*   scales   [[buffer(1)]],                 \
    const device type*    x        [[buffer(2)]],                 \
    device type*          y        [[buffer(3)]],                 \
    const constant int&   in_vec   [[buffer(4)]],                 \
    const constant int&   out_vec  [[buffer(5)]],                 \
    const constant int&   srows    [[buffer(6)]],                 \
    uint3 tid       [[threadgroup_position_in_grid]],             \
    uint simd_gid   [[simdgroup_index_in_threadgroup]],           \
    uint simd_lid   [[thread_index_in_simdgroup]])                \
{                                                                 \
  block_fp8_qmv_fast_impl<type>(                                  \
      w, scales, x, y, in_vec, out_vec, srows, tid, simd_gid, simd_lid); \
}

instantiate_ext_qmv("float32",  float)
instantiate_ext_qmv("bfloat16", bfloat16_t)
instantiate_ext_qmv("float16",  half)

#undef instantiate_ext_qmv
