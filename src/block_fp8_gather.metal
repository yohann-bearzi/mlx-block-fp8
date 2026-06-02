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
