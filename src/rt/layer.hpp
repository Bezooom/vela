// S5: forward слоя 0 Bonsai (Gated DeltaNet + FFN) на хосте, FP32 + Q8-путь проекций.
#pragma once

#include <vector>

namespace vela::rt {

// Печатает узлы слоя 0 теми же именами, что llama-eval-callback, и суммы по всем токенам.
// Токены идут последовательно: состояние GDN и история свёртки переносятся.
int layer0_forward(const char* path, const std::vector<int>& tokens);

}  // namespace vela::rt
