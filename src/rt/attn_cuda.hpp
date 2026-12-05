// M4c: attention-ядра GPU — RMS по головам, RoPE, KV-запись f16, внимание с гейтом.
#pragma once

#include <cstdint>

namespace vela::rt {

bool rms_norm_heads_cuda(float* d_x, uint32_t heads, uint32_t s, const float* d_weight,
                         float eps);
bool rope_cuda(float* d_x, uint32_t heads, uint32_t head_dim, uint32_t n_rot, uint32_t pos,
               float base);
bool kv_store_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                   float* d_kcache, float* d_vcache, uint32_t pos, uint32_t cap);
bool attention_cuda(const float* d_q, const float* d_kcache, const float* d_vcache,
                    uint32_t n_head, uint32_t n_kv, uint32_t head, uint32_t pos, uint32_t cap,
                    uint32_t ctx, const float* d_gate, float* d_out, float* d_scores);

}  // namespace vela::rt
