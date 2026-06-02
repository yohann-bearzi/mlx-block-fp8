#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>
#include "identity.h"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_ext, m) {
  m.doc() = "Block FP8 (DeepSeek-V3 / MiMo) kernels for MLX - extension package.";

  m.def(
      "identity",
      &mlx_block_fp8::identity,
      "x"_a,
      nb::kw_only(),
      "stream"_a = nb::none(),
      "M1 hello-world: returns a copy of x via a custom Metal kernel.");
}
