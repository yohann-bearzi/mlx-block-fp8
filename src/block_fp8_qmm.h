#pragma once
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/utils.h>

namespace mlx_block_fp8 {
namespace mx = mlx::core;

// Tiled prefill: y = x @ dequant(codes, scales)^T   (M >= 1, B = 1)
mx::array block_fp8_qmm_t(
    const mx::array& x,        // [M, K]
    const mx::array& codes,    // [N, K] uint8
    const mx::array& scales,   // [N/128, K/128] f32
    mx::StreamOrDevice s = {});

class BlockFp8QMM : public mx::UnaryPrimitive {
public:
  explicit BlockFp8QMM(mx::Stream stream) : mx::UnaryPrimitive(stream) {}
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override;
  void eval_gpu(const std::vector<mx::array>&, mx::array&) override;
  const char* name() const override { return "BlockFp8QMM"; }
  bool is_equivalent(const mx::Primitive& o) const override {
    return typeid(o) == typeid(*this);
  }
};
}
