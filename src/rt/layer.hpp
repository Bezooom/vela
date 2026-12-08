// S5: forward слоёв Bonsai (Gated DeltaNet и full attention) на хосте, FP32 + Q8-путь проекций.
#pragma once

#include <cstdint>
#include <cstdio>
#include <vector>

namespace vela::rt {

// Прогоняет слои 0..last_layer последовательно по токенам и печатает узлы теми же именами,
// что llama-eval-callback, с суффиксом -<слой>. Токены идут последовательно: состояние GDN,
// история свёртки и KV-кэш внимания переносятся между токенами.
int layers_forward(const char* path, const std::vector<int>& tokens, int last_layer,
                   bool use_arena = false);

// Слои 0..last_layer, затем output_norm и output.weight: суммы, 6 значений и top-5 логитов.
// last_layer < 0 — весь стек. use_arena — состояние SSM-слоёв в страницах арены.
int logits_forward(const char* path, const std::vector<int>& tokens, int last_layer,
                   bool use_arena = false, const char* dump_logits = nullptr,
                   const char* dump_hidden = nullptr);

// M4a: генерация токенов на host-forward. Префикс пересчитывается на каждом шаге
// (O(n^2)), поэтому это семантика сэмплера и стриминга, не продуктовая скорость.
struct GenerateParams {
    std::vector<int> prompt;
    int max_new = 8;
    float temp = 0.0f;   // 0 — argmax
    int top_k = 0;       // 0 — все
    float top_p = 1.0f;  // 1 — все
    uint64_t seed = 42;
    int last_layer = -1;
};

int generate_forward(const char* path, const GenerateParams& p, std::FILE* out);

}  // namespace vela::rt
