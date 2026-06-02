#pragma once
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/utils.h>

namespace mlx_block_fp8 {
namespace mx = mlx::core;

// MoE decode: per-token gather of expert weights, then qmv.
//   x:           [B, M, K]      (M=1 decode)
//   codes:       [E, N, K]      uint8  (E experts)
//   scales:      [E, N/128, K/128] f32
//   lhs_indices: [B] uint32     (which x row per routing entry)
//   rhs_indices: [B] uint32     (which expert per routing entry)
//   -> out:      [B, M, N]
mx::array block_fp8_gather_qmv_fast(
    const mx::array& x,
    const mx::array& codes,
    const mx::array& scales,
    const mx::array& lhs_indices,
    const mx::array& rhs_indices,
    mx::StreamOrDevice s = {});

class BlockFp8GatherQMV : public mx::UnaryPrimitive {
public:
  explicit BlockFp8GatherQMV(mx::Stream stream) : mx::UnaryPrimitive(stream) {}
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override;
  void eval_gpu(const std::vector<mx::array>&, mx::array&) override;
  const char* name() const override { return "BlockFp8GatherQMV"; }
  bool is_equivalent(const mx::Primitive& o) const override {
    return typeid(o) == typeid(*this);
  }
};
}
