#include "block_fp8_gather.h"
#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace mlx_block_fp8 {
extern std::string current_binary_dir();

mx::array block_fp8_gather_qmv_fast(
    const mx::array& x, const mx::array& codes, const mx::array& scales,
    const mx::array& lhs_indices, const mx::array& rhs_indices,
    mx::StreamOrDevice s) {
  // out shape: indices batch shape + [M, N]
  int M = x.shape(x.ndim() - 2);
  int N = codes.shape(codes.ndim() - 2);
  auto out_shape = lhs_indices.shape();
  out_shape.push_back(M);
  out_shape.push_back(N);
  return mx::array(
      out_shape, x.dtype(),
      std::make_shared<BlockFp8GatherQMV>(mx::to_stream(s)),
      {x, codes, scales, lhs_indices, rhs_indices});
}

void BlockFp8GatherQMV::eval_cpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8GatherQMV] CPU eval not implemented.");
}

#ifdef _METAL_
void BlockFp8GatherQMV::eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) {
  auto& x = inputs[0];
  auto& w = inputs[1];
  auto& scales = inputs[2];
  auto& lhs = inputs[3];
  auto& rhs = inputs[4];

  int K = x.shape(x.ndim() - 1);
  int N = w.shape(w.ndim() - 2);
  int M = x.shape(x.ndim() - 2);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  out.set_data(mx::allocator::malloc(out.nbytes()));

  int B = out.size() / M / N;

  std::string kname =
      "block_fp8_gather_qmv_fast_" + mx::type_to_name(out.dtype()) + "_gs_128_b_8";
  auto lib = d.get_library("mlx_block_fp8", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);

  auto& enc = mx::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);

  int c = 0;
  enc.set_input_array(w, c++);
  enc.set_input_array(scales, c++);
  enc.set_input_array(x, c++);
  enc.set_input_array(lhs, c++);
  enc.set_input_array(rhs, c++);
  enc.set_output_array(out, c++);
  enc.set_bytes(K, c++);
  enc.set_bytes(N, c++);

  // add_strides_and_shapes(skip=false)
  int x_bnd = x.ndim() - 2;
  int w_bnd = w.ndim() - 2;
  enc.set_bytes(x_bnd, c++);
  enc.set_vector_bytes(x.shape(), c++);
  enc.set_vector_bytes(x.strides(), c++);
  enc.set_bytes(w_bnd, c++);
  enc.set_vector_bytes(w.shape(), c++);
  enc.set_vector_bytes(w.strides(), c++);
  enc.set_vector_bytes(scales.strides(), c++);

  // add_gather_strides_and_shapes
  // Inline collapse: for contiguous index arrays the collapsed shape/strides
  // are the arrays' own (collapse_contiguous_dims is not an exported symbol).
  auto gshape = lhs.shape();
  auto lhs_str = lhs.strides();
  auto rhs_str = rhs.strides();
  int gndim = gshape.size();
  enc.set_bytes(gndim, c++);
  enc.set_vector_bytes(gshape, c++);
  enc.set_vector_bytes(lhs_str, c++);
  enc.set_vector_bytes(rhs_str, c++);

  int bn = 8;
  MTL::Size group_dims(32, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}
#else
void BlockFp8GatherQMV::eval_gpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8GatherQMV] no Metal.");
}
#endif

mx::array block_fp8_gather_qmm_rhs(
    const mx::array& x, const mx::array& codes, const mx::array& scales,
    const mx::array& indices, bool transpose, mx::StreamOrDevice s) {
  int N = transpose ? codes.shape(codes.ndim() - 2) : codes.shape(codes.ndim() - 1);
  auto out_shape = x.shape();
  out_shape.back() = N;
  return mx::array(
      out_shape, x.dtype(),
      std::make_shared<BlockFp8GatherQMMRhs>(mx::to_stream(s), transpose),
      {x, codes, scales, indices});
}

void BlockFp8GatherQMMRhs::eval_cpu(const std::vector<mx::array>&, mx::array&) {
  throw std::runtime_error("[BlockFp8GatherQMMRhs] CPU eval not implemented.");
}

#ifdef _METAL_
void BlockFp8GatherQMMRhs::eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) {
  auto& x = inputs[0];
  auto& w = inputs[1];
  auto& scales = inputs[2];
  auto& indices = inputs[3];

  int M = x.shape(0);
  int K = x.shape(x.ndim() - 1);
  int N = out.shape(out.ndim() - 1);

  auto& s = stream();
  auto& d = mx::metal::device(s.device);
  out.set_data(mx::allocator::malloc(out.nbytes()));

  int bm = 16, bn = 32, bk = 32, wm = 1, wn = 2;
  bool align_M = (M % bm) == 0;
  bool align_N = (N % bn) == 0;
  bool align_K = (K % bk) == 0;

  std::string suffix = transpose_ ? "nt" : "nn";
  std::string kname = "block_fp8_gather_qmm_rhs_" + suffix + "_" +
      mx::type_to_name(out.dtype()) +
      "_gs_128_b_8_bm_16_bn_32_bk_32_wm_1_wn_2";
  std::string hash_name = kname + "_align_M_" + (align_M ? "t" : "n") +
      "_align_N_" + (align_N ? "t" : "n") + "_align_K_" + (align_K ? "t" : "n");

  mx::metal::MTLFCList func_consts = {
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  auto lib = d.get_library("mlx_block_fp8", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib, hash_name, func_consts);

  auto& enc = mx::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(x, 0);
  enc.set_input_array(w, 1);
  enc.set_input_array(scales, 2);
  enc.set_input_array(indices, 3);
  enc.set_output_array(out, 4);
  enc.set_bytes(M, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(K, 7);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, 1);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}
#endif

}
