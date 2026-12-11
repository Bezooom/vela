// M4c: резидентная GPU-сессия. Веса грузятся в VRAM один раз; состояние SSM/KV живёт
// между шагами. Продуктовая скорость меряется здесь, а не на host-forward.
#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

namespace vela::rt {

struct GpuGenerateParams {
    std::vector<int> prompt;
    int max_new = 8;
    int last_layer = -1;  // -1 – весь стек
    uint32_t ctx = 0;     // 0 – prompt + max_new + 8
    uint32_t chunk = 16;  // prefill чанком: 2..16, 1 – токен-за-токеном
    bool arena = false;   // Срез 3: состояние SSM/KV в едином 4-МиБ пуле VRAM
    uint32_t arena_mib = 0;  // 0 – авто (резидент); меньше demand включает вытеснение
    bool kv_q = false;    // Срез 4: KV в K8/V4 вместо f16
    uint32_t spec_k = 0;  // Срез 7: prompt-lookup драфт до spec_k токенов (0 - выкл)
};

// Печатает сгенерированные токены в out и сводку (TTFT, decode tok/s) в stderr.
// Возвращает 0 при успехе.
int gpu_generate(const char* path, const GpuGenerateParams& p, std::FILE* out);

// Срез 5: батч независимых последовательностей B = 2..8. Веса читаются на шаг
// один раз, состояние каждой последовательности живёт в своём отрезке арены.
struct GpuBatchParams {
    std::vector<std::vector<int>> prompts;
    int max_new = 8;  // потолок для ctx
    std::vector<int> max_new_per;  // per-slot длины; повторяется по кругу
    uint32_t max_batch = 0;        // ёмкость слотов; 0 = prompts.size()
    int last_layer = -1;
    uint32_t ctx = 0;        // 0 – max(prompt) + max_new + 8
    bool arena = false;
    uint32_t arena_mib = 0;
    bool kv_q = false;
    bool pp2 = false;  // PP=2: слои пополам на две карты; только batch, B >= 2
    // Срез 6: prefix cache с чекпойнтами состояния на границах страйда.
    bool prefix_cache = false;
    uint32_t ckpt_stride = 0;  // кратно kChunk; 0 – выключено
};

int gpu_generate_batch(const char* path, const GpuBatchParams& p, std::FILE* out);

// M2: откат на живом слое. Сверяет logits после 1/3/7 шагов с прямым прогоном.
int gpu_replay(const char* path, const GpuGenerateParams& p, const std::vector<uint32_t>& steps,
               std::FILE* out);

}  // namespace vela::rt
