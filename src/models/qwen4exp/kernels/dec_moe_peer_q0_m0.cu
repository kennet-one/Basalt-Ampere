// src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu - the peer window kernel, Q2 = false, MIX = false (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
namespace basalt::kernels {
const void* dm_peer_fn_q0_m0() { return (const void*) dm_peer_kernel<false, false, false>; }
}  // namespace basalt::kernels
#else
// sm_86 Ampere fork: the peer tensor-core tiles need sm_89 FP8/FP4 cvt; return no kernel
namespace basalt::kernels {
const void* dm_peer_fn_q0_m0() { return nullptr; }
}  // namespace basalt::kernels
#endif  // namespace basalt::kernels
