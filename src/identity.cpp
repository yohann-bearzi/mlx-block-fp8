#include "identity.h"

#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace mlx_block_fp8 {

std::string current_binary_dir() {
  static std::string binary_dir = []() {
    Dl_info info;
    if (!dladdr(reinterpret_cast<void*>(&current_binary_dir), &info)) {
      throw std::runtime_error("Unable to get current binary dir.");
    }
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }();
  return binary_dir;
}

mx::array identity(const mx::array& x, mx::StreamOrDevice s) {
  return mx::array(
      x.shape(), x.dtype(),
      std::make_shared<Identity>(mx::to_stream(s)),
      {x});
}

void Identity::eval_cpu(
    const std::vector<mx::array>& inputs,
    mx::array& out) {
  const auto& in = inputs[0];
  out.set_data(mx::allocator::malloc(out.nbytes()));
  std::memcpy(out.data<void>(), in.data<void>(), in.nbytes());
}

#ifdef _METAL_
void Identity::eval_gpu(
    const std::vector<mx::array>& inputs,
    mx::array& out) {
  const auto& in = inputs[0];

  auto& s = stream();
  auto& d = mx::metal::device(s.device);

  out.set_data(mx::allocator::malloc(out.nbytes()));

  std::string kname = "block_fp8_identity_" + mx::type_to_name(out.dtype());

  auto lib = d.get_library("mlx_block_fp8", current_binary_dir());
  auto kernel = d.get_kernel(kname, lib);

  auto& compute_encoder = mx::metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(in, 0);
  compute_encoder.set_output_array(out, 1);

  size_t nelem = out.size();
  size_t tgp_size = std::min(nelem, kernel->maxTotalThreadsPerThreadgroup());
  MTL::Size group_dims(tgp_size, 1, 1);
  MTL::Size grid_dims(nelem, 1, 1);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}
#else
void Identity::eval_gpu(
    const std::vector<mx::array>& inputs,
    mx::array& out) {
  throw std::runtime_error("Identity has no GPU implementation.");
}
#endif

}
