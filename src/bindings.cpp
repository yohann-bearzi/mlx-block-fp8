#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include "identity.h"
#include "block_fp8_qmv.h"
#include "block_fp8_qmm.h"
#include "block_fp8_gather.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ext, m) {
  m.doc() = "Block FP8 (DeepSeek-V3 / MiMo) kernels for MLX.";
  m.def("identity", &mlx_block_fp8::identity, "x"_a,
        nb::kw_only(), "stream"_a = nb::none(), "M1 copy kernel.");
  m.def("block_fp8_qmv_fast", &mlx_block_fp8::block_fp8_qmv_fast,
        "x"_a, "codes"_a, "scales"_a,
        nb::kw_only(), "stream"_a = nb::none(), "Decode matvec.");
  m.def("block_fp8_qmm_t", &mlx_block_fp8::block_fp8_qmm_t,
        "x"_a, "codes"_a, "scales"_a,
        nb::kw_only(), "stream"_a = nb::none(), "Tiled prefill matmul.");
  m.def("block_fp8_gather_qmv_fast", &mlx_block_fp8::block_fp8_gather_qmv_fast,
        "x"_a, "codes"_a, "scales"_a, "lhs_indices"_a, "rhs_indices"_a,
        nb::kw_only(), "stream"_a = nb::none(), "MoE decode gather matvec.");
  m.def("block_fp8_gather_qmm_rhs", &mlx_block_fp8::block_fp8_gather_qmm_rhs,
        "x"_a, "codes"_a, "scales"_a, "indices"_a, "transpose"_a,
        nb::kw_only(), "stream"_a = nb::none(), "MoE prefill sorted-indices tiled matmul.");
}
