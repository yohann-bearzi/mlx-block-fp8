#include <metal_simdgroup>
#include <metal_stdlib>
#include "block_fp8_kernels.h"

// fp8.h ships in MLX's package include dir (wired via MLX_INCLUDE_DIRS).
// Provides fp8_e4m3 used by Dequantize<8>.

using namespace metal;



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
