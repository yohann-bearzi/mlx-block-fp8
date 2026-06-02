#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include "identity.h"
#include "block_fp8_qmv.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ext, m) {
  m.doc() = "Block FP8 (DeepSeek-V3 / MiMo) kernels for MLX.";

  m.def("identity", &mlx_block_fp8::identity, "x"_a,
        nb::kw_only(), "stream"_a = nb::none(),
        "M1 hello-world copy kernel.");

  m.def("block_fp8_qmv_fast", &mlx_block_fp8::block_fp8_qmv_fast,
        "x"_a, "codes"_a, "scales"_a,
        nb::kw_only(), "stream"_a = nb::none(),
        "Decode-path block_fp8 quantized matvec: x @ dequant(codes,scales)^T.");
}
