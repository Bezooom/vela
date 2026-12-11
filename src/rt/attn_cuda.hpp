// M4c: attention-ядра GPU — RMS по головам, RoPE, KV-запись f16, внимание с гейтом.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vela::rt {

bool rms_norm_heads_cuda(float* d_x, uint32_t heads, uint32_t s, const float* d_weight,
                         float eps);
// pos читается с устройства: шаг захватывается в CUDA graph и не меняет параметры ядер.
bool rope_cuda(float* d_x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
               const uint32_t* d_pos, float base);
// q/gate одной полосой [голова][2*head] -> два массива.
bool split_qgate_cuda(const float* d_qg, uint32_t n_head, uint32_t head, float* d_q, float* d_gate);
bool kv_store_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                   uint16_t* d_kcache, uint16_t* d_vcache, const uint32_t* d_pos, uint32_t cap);
bool attention_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                    uint32_t n_head, uint32_t n_kv, uint32_t head, const uint32_t* d_pos,
                    uint32_t cap, uint32_t ctx, const float* d_gate, float* d_out, float* d_scores);
// Чанк prefill: n_q запросов одним запуском, KV уже записан для позиций pos0..pos0+n_q-1.
// q/gate/out token-major (t*n_head*head), scores token-major (t*n_head*ctx).
bool attention_batch_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                          uint32_t n_head, uint32_t n_kv, uint32_t head, uint32_t pos0,
                          const uint32_t* d_pos, uint32_t n_q, uint32_t cap, uint32_t ctx,
                          const float* d_gate, float* d_out, float* d_scores);

// Срез 4: K8/V4. На (kv-голову, позицию) — int8-ключи и int4-значения с
// отдельными scale; stride = 8 + head + (head+1)/2 байт.
bool kv_store_q_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                     uint8_t* d_cache, uint32_t stride, const uint32_t* d_pos, uint32_t cap);
// Срез 7: split-K decode одной query. Полосы ключей считаются независимыми
// CTA, merge пересчитывает вклады от глобального max. Только f16 KV.
bool attention_split_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                          uint32_t n_head, uint32_t n_kv, uint32_t head, const uint32_t* d_pos,
                          uint32_t cap, uint32_t ctx, uint32_t splits, float* d_scores,
                          float* d_num, float* d_max, float* d_sum, const float* d_gate,
                          float* d_out);

// Prefill: до 8 запросов чанка делят плитки K/V в shared; одна голова - блок.
bool attention_tile_cuda(const float* d_q, const uint16_t* d_kcache, const uint16_t* d_vcache,
                         const uint8_t* d_qcache, uint32_t qstride, uint32_t n_head,
                         uint32_t n_kv, uint32_t head, uint32_t pos0, const uint32_t* d_pos,
                         uint32_t n_q, uint32_t cap, uint32_t splits, float* d_num, float* d_max,
                         float* d_sum, float* d_scores, const float* d_gate, float* d_out);

// k8v4 decode со сплитами: K coalesced (warp на ключ), V nibble, merge общий.
bool attention_split_q_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head,
                            uint32_t n_kv, uint32_t head, uint32_t stride, const uint32_t* d_pos,
                            uint32_t cap, uint32_t ctx, uint32_t splits, float* d_scores,
                            float* d_num, float* d_max, float* d_sum, const float* d_gate,
                            float* d_out);

bool attention_q_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head, uint32_t n_kv,
                      uint32_t head, uint32_t stride, const uint32_t* d_pos, uint32_t cap,
                      uint32_t ctx, const float* d_gate, float* d_out, float* d_scores);
bool attention_q_batch_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head,
                            uint32_t n_kv, uint32_t head, uint32_t stride, uint32_t pos0,
                            const uint32_t* d_pos, uint32_t n_q, uint32_t cap, uint32_t ctx,
                            const float* d_gate, float* d_out, float* d_scores);

// Срез 5: батч независимых последовательностей. grid.y = b; позиции и KV-база
// выбираются на устройстве, раскладка q/gate/out/scores token-major.
bool rms_norm_heads_batch_cuda(float* d_x, uint32_t heads, uint32_t s, const float* d_weight,
                               float eps, uint32_t n_batch, size_t x_stride);
// Срез 5: обратная RMS на токен для fused norm+fold (heads=1, порядок как у rms_heads).
bool rms_inv_batch_cuda(const float* d_x, uint32_t width, float eps, float* d_inv,
                        uint32_t n_batch, size_t x_stride);
bool rope_batch_cuda(float* d_x, uint32_t heads, uint32_t head_dim, uint32_t n_rot,
                     const uint32_t* d_pos, float base, uint32_t n_batch, size_t x_stride);
bool split_qgate_batch_cuda(const float* d_qg, uint32_t n_head, uint32_t head, float* d_q,
                            float* d_gate, uint32_t n_batch);
// kv_batch_elems – элементов f16 на последовательность в kc/vc (kc и vc – соседние блоки).
bool kv_store_batch_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                         uint16_t* d_kcache, uint16_t* d_vcache, uint64_t kv_batch_elems,
                         const uint32_t* d_pos, uint32_t cap, uint32_t n_batch, uint32_t active_mask = ~0u);
bool kv_store_q_batch_cuda(const float* d_k, const float* d_v, uint32_t n_kv, uint32_t head,
                           uint8_t* d_cache, uint32_t stride, uint64_t kvq_batch_bytes,
                           const uint32_t* d_pos, uint32_t cap, uint32_t n_batch, uint32_t active_mask = ~0u);
bool attention_seq_batch_cuda(const float* d_q, const uint16_t* d_kcache,
                              const uint16_t* d_vcache, uint32_t n_head, uint32_t n_kv,
                              uint32_t head, uint64_t kv_batch_elems, const uint32_t* d_pos,
                              uint32_t cap, uint32_t ctx, const float* d_gate, float* d_out,
                              float* d_scores, uint32_t n_batch);
bool attention_q_seq_batch_cuda(const float* d_q, const uint8_t* d_cache, uint32_t n_head,
                                uint32_t n_kv, uint32_t head, uint32_t stride,
                                uint64_t kvq_batch_bytes, const uint32_t* d_pos, uint32_t cap,
                                uint32_t ctx, const float* d_gate, float* d_out, float* d_scores,
                                uint32_t n_batch);

}  // namespace vela::rt
