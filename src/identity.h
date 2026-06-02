#pragma once
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/utils.h>

namespace mlx_block_fp8 {

namespace mx = mlx::core;

mx::array identity(const mx::array& x, mx::StreamOrDevice s = {});

class Identity : public mx::UnaryPrimitive {
public:
  explicit Identity(mx::Stream stream) : mx::UnaryPrimitive(stream) {}

  void eval_cpu(const std::vector<mx::array>& inputs, mx::array& out) override;
  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override;

  const char* name() const override { return "Identity"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    return typeid(other) == typeid(*this);
  }
};

}
