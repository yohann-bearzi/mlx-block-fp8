#pragma once
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/utils.h>

namespace mlx_block_fp8 {
namespace mx = mlx::core;

// y = x @ dequantize(codes, scales)^T   (decode path, M=1, B=1)
//   x:      [M, K]     (T: float32/float16/bfloat16)
//   codes:  [N, K]     uint8  (E4M3, unpacked)
//   scales: [N/128, K/128] float32
//   -> out: [M, N]     (T)
mx::array block_fp8_qmv_fast(
    const mx::array& x,
    const mx::array& codes,
    const mx::array& scales,
    mx::StreamOrDevice s = {});

class BlockFp8QMV : public mx::UnaryPrimitive {
public:
  explicit BlockFp8QMV(mx::Stream stream) : mx::UnaryPrimitive(stream) {}
  void eval_cpu(const std::vector<mx::array>&, mx::array&) override;
  void eval_gpu(const std::vector<mx::array>&, mx::array&) override;
  const char* name() const override { return "BlockFp8QMV"; }
  bool is_equivalent(const mx::Primitive& o) const override {
    return typeid(o) == typeid(*this);
  }
};
}
