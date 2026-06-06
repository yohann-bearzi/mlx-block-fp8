// block_fp8_kernels.h — VENDORED block_fp8 kernel implementations.
//
// Self-contained: depends ONLY on upstream-MLX headers (utils.h, fp4.h,
// fp8.h, quantized_utils.h, steel/gemm/gemm.h), all present in
// ml-explore/mlx master. Does NOT include fp_quantized.h (the rejected-PR
// fork-only file) or quantized.h (whose qdot/load_vector have different,
// colliding signatures). This is what makes the extension installable
// against stock MLX — the block_fp8 kernels live HERE, in the extension.
//
// Extracted verbatim from the fork's fp_quantized.h.

#pragma once

#include <metal_simdgroup>
#include <metal_stdlib>

// utils.h FIRST — defines float16_t/bfloat16_t aliases fp4.h/fp8.h consume.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/fp4.h"
#include "mlx/backend/metal/kernels/fp8.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/defines.h"

using namespace metal;

#ifndef MLX_MTL_CONST
#define MLX_MTL_CONST static constant constexpr const
#endif
#ifndef SIMD_SIZE
static constant constexpr const int SIMD_SIZE = 32;
#endif

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

// ===================== fp8 dequant helpers =====================
MLX_MTL_CONST int QUAD_SIZE = 4;

template <int wsize = 8, int bits = 4>
inline constexpr short get_pack_factor() {
  return wsize / bits;
}

template <int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  return wsize / 8;
}

template <typename T, int group_size>
static inline T dequantize_scale(uint8_t s) {
  if constexpr (group_size == 16) {
    // Use nv scale
    return T(*(thread fp8_e4m3*)(&s));
  } else {
    return T(*(thread fp8_e8m0*)(&s));
  }
}

template <int bits>
struct Quantize {
  uint8_t operator()(float x) {
    if (bits == 8) {
      return fp8_e4m3(x).bits;
    } else {
      return fp4_e2m1(x).bits;
    }
  }
};

template <int bits, typename U = float>
struct Dequantize {
  U operator()(uint8_t x) {
    if constexpr (bits == 8) {
      return U(*(thread fp8_e4m3*)(&x));
    } else {
      return U(*(thread fp4_e2m1*)(&x));
    }
  }
};

template <typename T, typename U, int values_per_thread>
inline void load_vector(const device T* x, thread U* x_thread) {
#pragma unroll
  for (int i = 0; i < values_per_thread; i++) {
    x_thread[i] = x[i];
  }
}

template <typename T, typename U, int values_per_thread>
inline void load_vector_safe(const device T* x, thread U* x_thread, int N) {
  for (int i = 0; i < N; i++) {
    x_thread[i] = x[i];
  }

  for (int i = N; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }
}

template <typename U, int values_per_thread, int bits>
inline U qdot(const device uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * Dequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * Dequantize<8>{}(w[i]);
    }
  }

  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline U
qdot_safe(const device uint8_t* w, const thread U* x_thread, U scale, int N) {
  U accum = 0;

  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * Dequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * Dequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline void qouter(const thread uint8_t* w, U x, U scale, thread U* result) {
  if constexpr (bits == 4) {
    for (int i = 0; i < (values_per_thread / 2); i++) {
      result[2 * i] += x * scale * Dequantize<4>{}(w[i]);
      result[2 * i + 1] += x * scale * Dequantize<4>{}(w[i] >> 4);
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      result[i] += x * scale * Dequantize<8>{}(w[i]);
    }
  }
}

template <typename U, int bits>
inline void dequantize(uint8_t w, U scale, threadgroup U* w_local) {
  if constexpr (bits == 4) {
    w_local[0] = scale * Dequantize<4, U>{}(w);
    w_local[1] = scale * Dequantize<4, U>{}(w >> 4);
  } else {
    w_local[0] = scale * Dequantize<8, U>{}(w);
  }
}

// ===================== BlockFp8QuantizedLoader =====================
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size>
struct BlockFp8QuantizedLoader {
  MLX_MTL_CONST short bits = 8;
  MLX_MTL_CONST short group_size = 128;
  MLX_MTL_CONST short pack_factor = 1;       // bytes_per_pack = 1 for fp8
  MLX_MTL_CONST short bytes_per_pack = 1;
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS;  // codes are unpacked bytes
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short group_steps = group_size / BCOLS;  // 128/BK steps per scale

  static_assert(
      BCOLS <= group_size,
      "block_fp8: BCOLS must be <= 128 group size");
  static_assert(
      group_size % BCOLS == 0,
      "block_fp8: 128 must be divisible by BCOLS");
  static_assert(
      (n_reads * pack_factor) <= group_size,
      "block_fp8: reads per thread must be <= group size");

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;
  const int group_stride;   // for reduction_dim==0 (walking down rows)
  const int s_row_stride;   // K/group_size, for jumping rows in 2D scale grid

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  const device float* scales;

  BlockFp8QuantizedLoader(
      const device uint8_t* src_,
      const device float* scales_,
      const int src_ld_,
      const int s_row_stride_,        // = K / group_size
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]])
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim ? BCOLS_PACKED * bytes_per_pack
                          : BROWS * src_ld * bytes_per_pack / pack_factor),
        group_step_cnt(0),
        group_stride(BROWS * src_ld / group_size),
        s_row_stride(s_row_stride_),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads * thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        // 2D scale offset: (bi / group_size) along rows, (bj / group_size) along cols.
        scales(
            scales_ + (bi / group_size) * s_row_stride_ +
            (bj / group_size)) {}

  void load_unsafe() const {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }
    typedef float U;
    U scale = *scales;
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, bits>(src[i * bytes_per_pack], T(scale), dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) const {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }
    if (reduction_dim == 1 && bi >= src_tile_dim.x) {
      for (int i = 0; i < n_reads * pack_factor; i++) dst[i] = T(0);
      return;
    }
    if (reduction_dim == 0 && bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) dst[i] = T(0);
      return;
    }
    typedef float U;
    U scale = *scales;
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, bits>(src[i * bytes_per_pack], T(scale), dst + i * pack_factor);
    }
  }

  void next() {
    src += tile_stride;
    if (reduction_dim == 1) {
      // Walk K: advance col_block every group_steps tile-steps (128 K each).
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;   // advance one column in the 2D scale grid
        }
      } else {
        scales++;
      }
    } else {
      // Walk N (rows): advance row_block. BROWS rows per tile = BROWS/group_size
      // row-blocks. For typical BROWS=32 and group_size=128, that's 32/128 = 0
      // intra-tile, so this branch only matters when BROWS >= 128.
      scales += group_stride * s_row_stride / src_ld * group_size;
      // Equivalent simplification: scales += (BROWS / group_size) * s_row_stride
      // when BROWS is a multiple of group_size; otherwise needs the full math.
    }
  }
};

// ===================== block_fp8_qmv_fast_impl =====================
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
  // Geometry matches fp_qmv_fast for bits=8:
  //   packs_per_thread = 2, num_simdgroups = 2, results_per_simdgroup = 4
  //   pack_factor = 4 (8 bits per code, 32-bit pack on wire only -- on memory
  //   we read bytes directly).
  // For block_fp8: codes are *unpacked* (1 byte each), so bytes_per_pack on
  // memory == values_per_thread == 8 bytes per thread per K-step.
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int bits = 8;
  constexpr int group_size = 128;
  constexpr int values_per_thread = 8;        // = 4 codes/pack * 2 packs
  constexpr int block_size = values_per_thread * SIMD_SIZE;  // 256

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Position setup.
  // Weight is [N, K] uint8, row-major. Stride between rows = in_vec_size.
  // Scales are [N/128, K/128] fp32, row-major. Stride between scale-rows = K/128.
  const int in_vec_size_w = in_vec_size;          // 1 byte per code
  const int scales_per_row = in_vec_size / group_size;  // K/128

  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  // All 4 contiguous output rows in this simdgroup share the same scale row,
  // because results_per_simdgroup (4) <= 128 (block_size_N) and the kernel
  // guarantees N is aligned to bm rows.
  // per-shard scale-row recovery (flat when scale_rows == ceil(N/128))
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

    // Scale index along K for THIS simdgroup's K-position.
    // simd_lid covers values_per_thread*32 = 256 K-values per simdgroup pass,
    // but each scale spans 128 K-values, so simd_lid contributes scale offset
    // of (simd_lid * values_per_thread) / 128 = simd_lid / 16.
    const int sk = (k + simd_lid * values_per_thread) / group_size;
    U s = scales[sk];

    for (int row = 0; row < results_per_simdgroup; row++) {
      const device uint8_t* wl = w + row * in_vec_size_w;
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
    }

    w += block_size;          // 256 codes per K-step
    x += block_size;
    // scales pointer doesn't advance per-row inside this K loop; sk is recomputed.
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<T>(result[row]);
    }
  }
}

// ===================== block_fp8_qmm_t_impl =====================
template <
    typename T,
    int group_size,
    int bits,
    bool aligned_N,
    int BM = 32,
    int BK = 32,
    int BN = 32>
METAL_FUNC void block_fp8_qmm_t_impl(
    const device uint8_t* w,
    const device float* scales,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const int scale_rows,
    const int k_loop_limit,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  (void)lid;
  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = BlockFp8QuantizedLoader<
      T,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE>;

  const int K_g = K / group_size;  // scale row stride
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  x += y_row * static_cast<int64_t>(K);
  w += y_col * K;                            // 1 byte per code
  // per-shard scale-row recovery (flat when scale_rows == ceil(N/128))
  const int _flat_srows = (N + group_size - 1) / group_size;
  int _shard_rows = N, _shard_srows = _flat_srows;
  if (scale_rows != _flat_srows) {
    for (int _tp = 2; _tp <= 16; _tp <<= 1) {
      if (N % _tp) continue;
      const int _sr = N / _tp;
      if (scale_rows == _tp * ((_sr + group_size - 1) / group_size)) {
        _shard_rows = _sr; _shard_srows = scale_rows / _tp; break;
      }
    }
  }
  const int _sh2 = y_col / _shard_rows;
  scales += (_sh2 * _shard_srows + (y_col - _sh2 * _shard_rows) / group_size) * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(w, scales, K, K_g, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  // Aligned K assumed (K % BK == 0). MiMo always satisfies this.
  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < k_loop_limit; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < k_loop_limit; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < k_loop_limit; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < k_loop_limit; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

// ===================== block_fp8_adjust_matrix_offsets =====================
template <typename T>
METAL_FUNC void block_fp8_adjust_matrix_offsets(
    const device T*& x,
    const device uint8_t*& w,
    const device float*& scales,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid) {
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
  }
  y += tid.z * output_stride;
}


// ===================== [[kernel]] entry-point templates =====================
// These are the typed kernel templates the .metal instantiation files
// reference via instantiate_kernel(). They call the _impl functions above.

// ---- block_fp8_qmm_t ----
template <typename T, int group_size, int bits, bool aligned_N, bool batched>
[[kernel]] void block_fp8_qmm_t(
    const device uint8_t* w,
    const device float* scales,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& scale_rows,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)x_batch_ndims; (void)x_shape; (void)x_strides;
  (void)w_batch_ndims; (void)w_shape; (void)w_strides; (void)s_strides;

  constexpr int BM = 32, BK = 32, BN = 32;
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  block_fp8_qmm_t_impl<T, group_size, bits, aligned_N, BM, BK, BN>(
      w, scales, x, y, Xs, Ws, K, N, M, scale_rows, K, tid, lid, simd_gid, simd_lid);
}

// ---- block_fp8_gather_qmm_rhs ----
template <
    typename T,
    int group_size,
    int bits,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool transpose>
[[kernel]] void block_fp8_gather_qmm_rhs(
    const device T* x,
    const device uint8_t* w,
    const device float* scales,
    const device uint32_t* indices,
    device T* y,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T, T, BM, BN, BK, WM, WN, false, transpose,
      BK_padded, transpose ? BK_padded : BN_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = BlockFp8QuantizedLoader<
      T,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];

  // Block layout - fp8 is byte-per-code so K_w = K and N_w = N.
  const int K_g = K / group_size;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? size_t(N) * size_t(K) : size_t(K) * size_t(N);
  // 2D scale grid: [E, N/gs, K/gs]. Per-expert stride = N_g * K_g.
  const size_t stride_s = size_t(N_g) * size_t(K_g);
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  const short tgp_bm = align_M ? BM : short(min(BM, M - y_row));
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  // Move pointers to this block's region.
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  w += transpose ? y_col_long * K : y_col_long;
  // 2D scales: jump to the (y_col / group_size) row-block.
  scales += (y_col_long / group_size) * size_t(K_g);

  // s_row_stride for the BlockFp8QuantizedLoader's 2D scale walk:
  // when transpose=true (qmm_t pattern), reduction is along K, scales are
  // [N/gs, K/gs], so row stride along N is K_g.
  // when transpose=false, scales are [K/gs, N/gs], row stride along K is N_g.
  const int s_row_stride = transpose ? K_g : N_g;

  // Per-expert loop: walk M rows, group consecutive identical indices, emit
  // one MMA pass per group of rows sharing an expert.
  uint32_t index;
  short offset;
  uint32_t index_next = indices[y_row];
  short offset_next = 0;
  int n = 0;
  while (n < tgp_bm) {
    n++;
    offset = offset_next;
    index = index_next;
    offset_next = tgp_bm;
    for (; n < tgp_bm; n++) {
      if (indices[y_row + n] != index) {
        offset_next = n;
        index_next = indices[y_row + n];
        break;
      }
    }
    threadgroup_barrier(mem_flags::mem_none);

    thread mma_t mma_op(simd_group_id, simd_lane_id);
    thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
    thread loader_w_t loader_w(
        w + index * stride_w,
        scales + index * stride_s,
        transpose ? K : N,
        s_row_stride,
        Ws,
        simd_group_id,
        simd_lane_id);

    if (align_M && align_N) {
      gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
      if (!align_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
      }
      if (offset_next - offset == BM) {
        mma_op.store_result(y, N);
      } else {
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(BN, offset_next));
      }
    } else {
      if ((align_M || tgp_bm == BM) && (align_N || tgp_bn == BN)) {
        gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        if (offset_next - offset == BM) {
          mma_op.store_result(y, N);
        } else {
          mma_op.store_result_slice(
              y, N, short2(0, offset), short2(BN, offset_next));
        }
      } else if (align_N || tgp_bn == BN) {
        gemm_loop_unaligned<false, true, transpose>(
            Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(BN, offset_next));
      } else if (align_M || tgp_bm == BM) {
        gemm_loop_unaligned<true, false, transpose>(
            Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(tgp_bn, offset_next));
      } else {
        gemm_loop_unaligned<false, false, transpose>(
            Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
        if (!align_K) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
          gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
        }
        mma_op.store_result_slice(
            y, N, short2(0, offset), short2(tgp_bn, offset_next));
      }
    }
  }
}

// ---- block_fp8_gather_qmv_fast ----
template <typename T, int group_size, int bits>
[[kernel]] void block_fp8_gather_qmv_fast(
    const device uint8_t* w,
    const device float* scales,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  block_fp8_adjust_matrix_offsets(
      x, w, scales, lhs_indices, rhs_indices, y,
      out_vec_size * M,
      batch_ndims, batch_shape, lhs_strides, rhs_strides,
      x_batch_ndims, x_shape, x_strides,
      w_batch_ndims, w_shape, w_strides, s_strides,
      tid);
  block_fp8_qmv_fast_impl<T>(
      w, scales, x, y, in_vec_size, out_vec_size, (out_vec_size + 127) / 128, tid, simd_gid, simd_lid);
}
