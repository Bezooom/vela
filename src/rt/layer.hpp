// S5: forward слоёв Bonsai (Gated DeltaNet и full attention) на хосте, FP32 + Q8-путь проекций.
#pragma once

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
                   bool use_arena = false);

}  // namespace vela::rt
