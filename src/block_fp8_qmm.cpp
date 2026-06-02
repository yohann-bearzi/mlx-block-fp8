#include "block_fp8_qmm.h"
#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace mlx_block_fp8 {
extern std::string current_binary_dir();

mx::array block_fp8_qmm_t(
    const mx::array& x, const mx::array& codes, const mx::array& scales,
    mx::StreamOrDevice s) {
  int N = codes.shape(0);
  auto out_shape = x.shape();
  out_shape.back() = N;
  return mx::array(
      out_shape, x.dtype(),
      std::make_shared<BlockFp8QMM>(mx::to_stream(s)),
      {x, codes, scales});
}

void BlockFp8QMM::eval_cpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8QMM] CPU eval not implemented.");
}

#ifdef _METAL_
void BlockFp8QMM::eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) {
  auto& x = inputs[0];
  auto& w = inputs[1];
  auto& scales = inputs[2];

  int M = x.shape(0);
  int K = x.shape(x.ndim() - 1);
  int N = w.shape(0);
  int scale_rows = scales.shape(scales.ndim() - 2);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  out.set_data(mx::allocator::malloc(out.nbytes()));

  bool aligned = (N % 32 == 0);
  std::string kname =
      "block_fp8_qmm_t_" + mx::type_to_name(out.dtype()) +
      "_gs_128_b_8_alN_" + (aligned ? "true" : "false") + "_batch_0";
  auto lib = d.get_library("mlx_block_fp8", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);

  auto& enc = mx::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(w, 0);
  enc.set_input_array(scales, 1);
  enc.set_input_array(x, 2);
  enc.set_output_array(out, 3);
  enc.set_bytes(K, 4);
  enc.set_bytes(N, 5);
  enc.set_bytes(M, 6);
  enc.set_bytes(scale_rows, 7);

  int bm = 32, bn = 32;
  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, 1);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}
#else
void BlockFp8QMM::eval_gpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8QMM] no Metal.");
}
#endif
}
