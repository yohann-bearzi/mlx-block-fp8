#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

// block_fp8_gather_qmv_fast<T, group_size, bits>
// Name format (fp_quantized.metal:171): block_fp8_gather_qmv_fast_{type}_gs_128_b_8
#define ext_gather_qmv(tname, type) \
  instantiate_kernel( \
    "block_fp8_gather_qmv_fast_" tname "_gs_128_b_8", \
    block_fp8_gather_qmv_fast, type, 128, 8)

ext_gather_qmv("float32",  float)
ext_gather_qmv("bfloat16", bfloat16_t)
ext_gather_qmv("float16",  half)

#undef ext_gather_qmv

// block_fp8_gather_qmm_rhs (sorted-indices MoE prefill, tiled). nt + nn.
// Name (quantized.metal:64): {mode}_gather_qmm_rhs_{nt|nn}_{type}_gs_128_b_8_bm_16_bn_32_bk_32_wm_1_wn_2
#define ext_gather_rhs(suffix, tname, type, tpose) \
  instantiate_kernel( \
    "block_fp8_gather_qmm_rhs_" suffix "_" tname "_gs_128_b_8_bm_16_bn_32_bk_32_wm_1_wn_2", \
    block_fp8_gather_qmm_rhs, type, 128, 8, 16, 32, 32, 1, 2, tpose)

ext_gather_rhs("nt", "float32",  float,      true)
ext_gather_rhs("nn", "float32",  float,      false)
ext_gather_rhs("nt", "bfloat16", bfloat16_t, true)
ext_gather_rhs("nn", "bfloat16", bfloat16_t, false)
ext_gather_rhs("nt", "float16",  half,       true)
ext_gather_rhs("nn", "float16",  half,       false)
#undef ext_gather_rhs
