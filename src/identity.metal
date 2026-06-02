#include <metal_stdlib>
using namespace metal;

#define INSTANTIATE_IDENTITY(name, T)                          \
[[host_name("block_fp8_identity_" #name)]]                     \
[[kernel]] void block_fp8_identity_##name(                     \
    const device T* in  [[buffer(0)]],                         \
    device T*       out [[buffer(1)]],                         \
    uint            gid [[thread_position_in_grid]])           \
{                                                              \
  out[gid] = in[gid];                                          \
}

INSTANTIATE_IDENTITY(float32,  float)
INSTANTIATE_IDENTITY(bfloat16, bfloat)
INSTANTIATE_IDENTITY(float16,  half)
INSTANTIATE_IDENTITY(uint8,    uchar)
INSTANTIATE_IDENTITY(int32,    int)

#undef INSTANTIATE_IDENTITY
