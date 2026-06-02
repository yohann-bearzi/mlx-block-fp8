#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

// block_fp8_qmm_t<T, group_size, bits, aligned_N, batched>
// Name format must match host dispatch (quantized.cpp:754):
//   block_fp8_qmm_t_{type}_gs_128_b_8_alN_{true|false}_batch_{0|1}
// We emit B=0 (non-batched) for both aligned variants; M can be >1.

#define ext_qmm_t(tname, type, aligned, alstr) \
  instantiate_kernel( \
    "block_fp8_qmm_t_" tname "_gs_128_b_8_alN_" alstr "_batch_0", \
    block_fp8_qmm_t, type, 128, 8, aligned, false)

ext_qmm_t("float32",  float,       true,  "true")
ext_qmm_t("float32",  float,       false, "false")
ext_qmm_t("bfloat16", bfloat16_t,  true,  "true")
ext_qmm_t("bfloat16", bfloat16_t,  false, "false")
ext_qmm_t("float16",  half,        true,  "true")
ext_qmm_t("float16",  half,        false, "false")

#undef ext_qmm_t
