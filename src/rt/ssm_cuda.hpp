// M4c: SSM-ядра GPU — conv1d+SiLU, L2 по головам, F32-matvec, decay/beta, шаг GDN.
#pragma once

#include <cstdint>

namespace vela::rt {

bool conv_silu_cuda(const float* d_qkv, const float* d_cw, const float* d_hist, float* d_sil,
                    uint32_t channels);
bool l2_norm_cuda(float* d_x, uint32_t groups, uint32_t s);
bool matvec_f32_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                     float* d_out);
// Варп на строку; порядок суммирования другой, для сессии.
bool matvec_f32_warp_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                          float* d_out);
bool decay_beta_cuda(const float* d_alpha, const float* d_beta_in, const float* d_dt,
                     const float* d_a, float* d_decay, float* d_beta, uint32_t n);
bool gdn_step_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_q,
                   const float* d_k, const float* d_v, const float* d_decay, const float* d_beta,
                   float* d_out);
bool conv_push_cuda(float* d_hist, const float* d_qkv, float* d_tmp, uint32_t channels);
bool gdn_gate_cuda(const float* d_y, const float* d_z, const float* d_weight, float* d_out,
                   uint32_t hv, uint32_t hk, uint32_t s, float eps);

}  // namespace vela::rt
