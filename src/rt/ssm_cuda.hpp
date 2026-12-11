// M4c: SSM-ядра GPU — conv1d+SiLU, L2 по головам, F32-matvec, decay/beta, шаг GDN.
#pragma once

#include <cstdint>

namespace vela::rt {

// conv1d+SiLU по кольцевой истории: читает строки pos-3..pos-1 и пишет qkv в слот pos%3.
bool conv_silu_cuda(const float* d_qkv, const float* d_cw, float* d_hist, const uint32_t* d_pos,
                    float* d_sil, uint32_t channels);
bool conv_silu_chunk_cuda(const float* d_qkv, const float* d_cw, float* d_hist,
                          const uint32_t* d_pos, float* d_sil, uint32_t channels, uint32_t n);
bool gdn_chunk_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_qkv,
                    const float* d_decay, const float* d_beta, float* d_out, uint32_t n,
                    uint64_t qkv_stride);
// s=128: состояние столбца j живёт в регистрах на весь чанк.
bool gdn_chunk_reg_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_qkv,
                        const float* d_decay, const float* d_beta, float* d_out, uint32_t n,
                        uint64_t qkv_stride);
bool l2_norm_cuda(float* d_x, uint32_t groups, uint32_t s);
bool matvec_f32_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                     float* d_out);
// Варп на строку; порядок суммирования другой, для сессии.
bool matvec_f32_warp_cuda(const float* d_w, uint32_t cols, uint32_t rows, const float* d_a,
                          float* d_out);
// alpha и beta по одной активации с decay/beta в хвосте: заменяет два matvec + decay_beta.
bool matvec_alpha_beta_decay_cuda(const float* d_wa, const float* d_wb, uint32_t cols,
                                  uint32_t rows, const float* d_a, const float* d_dt,
                                  const float* d_sa, float* d_decay, float* d_beta);
bool decay_beta_cuda(const float* d_alpha, const float* d_beta_in, const float* d_dt,
                     const float* d_a, float* d_decay, float* d_beta, uint32_t n);
bool gdn_step_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv, const float* d_q,
                   const float* d_k, const float* d_v, const float* d_decay, const float* d_beta,
                   float* d_out);
bool gdn_gate_cuda(const float* d_y, const float* d_z, const float* d_weight, float* d_out,
                   uint32_t hv, uint32_t hk, uint32_t s, float eps);

// Срез 5: батч независимых последовательностей, grid.y = b, раскладка token-major.
bool conv_silu_batch_cuda(const float* d_qkv, const float* d_cw, float* d_hist,
                          const uint32_t* d_pos, float* d_sil, uint32_t channels,
                          uint32_t n_batch, uint64_t hist_stride, uint32_t active_mask = ~0u);
// x_stride – элементов на последовательность (groups*s).
bool l2_norm_batch_cuda(float* d_x, uint32_t groups, uint32_t s, uint32_t n_batch,
                        size_t x_stride);
bool matvec_alpha_beta_decay_batch_cuda(const float* d_wa, const float* d_wb, uint32_t cols,
                                        uint32_t rows, const float* d_a, const float* d_dt,
                                        const float* d_sa, float* d_decay, float* d_beta,
                                        uint32_t n_batch);
bool gdn_gate_batch_cuda(const float* d_y, const float* d_z, const float* d_weight, float* d_out,
                         uint32_t hv, uint32_t hk, uint32_t s, float eps, uint32_t n_batch);
// state_stride – float на последовательность; d_qkv token-major блок (q|k|v) на токен.
bool gdn_step_batch_cuda(float* d_state, uint32_t s, uint32_t hk, uint32_t hv,
                         const float* d_qkv, const float* d_decay, const float* d_beta,
                         float* d_out, uint32_t n_batch, uint64_t state_stride,
                         uint64_t qkv_stride, uint32_t active_mask = ~0u);

}  // namespace vela::rt
