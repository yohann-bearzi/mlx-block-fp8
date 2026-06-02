#include "block_fp8_qmv.h"

#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace mlx_block_fp8 {

extern std::string current_binary_dir();  // defined in identity.cpp

mx::array block_fp8_qmv_fast(
    const mx::array& x,
    const mx::array& codes,
    const mx::array& scales,
    mx::StreamOrDevice s) {
  // x: [M, K], codes: [N, K], out: [M, N]
  int M = x.shape(0);
  int N = codes.shape(0);
  auto out_shape = x.shape();
  out_shape.back() = N;
  return mx::array(
      out_shape, x.dtype(),
      std::make_shared<BlockFp8QMV>(mx::to_stream(s)),
      {x, codes, scales});
}

void BlockFp8QMV::eval_cpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8QMV] CPU eval not implemented.");
}

#ifdef _METAL_
void BlockFp8QMV::eval_gpu(
    const std::vector<mx::array>& inputs,
    mx::array& out) {
  auto& x = inputs[0];
  auto& w = inputs[1];       // codes [N, K]
  auto& scales = inputs[2];  // [N/128, K/128]

  int M = x.shape(0);
  int K = x.shape(x.ndim() - 1);
  int N = w.shape(0);
  int scale_rows = scales.shape(scales.ndim() - 2);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  out.set_data(mx::allocator::malloc(out.nbytes()));

  std::string kname =
      "block_fp8_qmv_fast_" + mx::type_to_name(out.dtype()) + "_gs_128_b_8_batch_0";
  auto lib = d.get_library("mlx_block_fp8", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);

  auto& enc = mx::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);

  // bindings (match the simplified kernel: w, scales, x, y, K, N, scale_rows)
  enc.set_input_array(w, 0);
  enc.set_input_array(scales, 1);
  enc.set_input_array(x, 2);
  enc.set_output_array(out, 3);
  enc.set_bytes(K, 4);
  enc.set_bytes(N, 5);
  enc.set_bytes(scale_rows, 6);

  // geometry from quantized.cpp: group(32,2,1), grid(M, ceil(N/8), B=1)
  int bn = 8;
  MTL::Size group_dims(32, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, 1);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}
#else
void BlockFp8QMV::eval_gpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8QMV] no Metal.");
}
#endif

}
