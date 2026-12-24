// src/models/qwen4exp/kernels/dec_moe_peer_t_m1.cu - the peer window kernel on the tensor-core experts, Q2 = false, MIX = true (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
namespace basalt::kernels {
const void* dm_peer_fn_t_m1() { return (const void*) dm_peer_kernel<false, true, true>; }
}  // namespace basalt::kernels
#else
// sm_86 Ampere fork: the peer tensor-core tiles need sm_89 FP8/FP4 cvt; return no kernel
namespace basalt::kernels {
const void* dm_peer_fn_t_m1() { return nullptr; }
}  // namespace basalt::kernels
#endif  // namespace basalt::kernels
