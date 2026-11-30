// Hadamard-свёртка Bonsai (prism.hadamard.*): нормализованный Sylvester-Hadamard блоками
// block_size по входной оси и знаковый вектор на ширину входа.
//   forward (fold):  y = H(s * x)
//   inverse:         x = s * H(y)      (H ортогональна: H*H = I)
#pragma once

#include <rt/gguf.hpp>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace vela::rt {

// In-place FWHT блока n (n — степень двойки), нормировка 1/sqrt(n).
// Это H_n = (1/sqrt n) * (Sylvester matrix): H*H = I, норма сохраняется.
inline void fwht_inplace(float* x, uint32_t n) {
    for (uint32_t h = 1; h < n; h <<= 1) {
        for (uint32_t i = 0; i < n; i += h << 1) {
            for (uint32_t j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint32_t i = 0; i < n; ++i) x[i] *= s;
}

// Прогон по всей строке ширины width блоками block_size.
inline void fwht_blocks_inplace(float* x, uint32_t width, uint32_t block_size) {
    for (uint32_t off = 0; off + block_size <= width; off += block_size) {
        fwht_inplace(x + off, block_size);
    }
}

struct HadamardMeta {
    uint32_t block_size = 0;
    bool valid = false;
    std::vector<uint32_t> widths;
    std::vector<std::vector<float>> signs;  // параллельно widths, значения -1 / +1
    uint64_t total_signs() const;
    // Знаки для конкретной ширины входа; nullptr, если ширины нет в метаданных.
    const std::vector<float>* signs_for(uint32_t width) const;
};

bool parse_hadamard(const GgufFile& g, HadamardMeta& out, std::string& err);

// fold: y = H(s*x); unfold: x = s*H(y). Оба меняют буфер на месте.
inline void hadamard_fold(float* x, uint32_t width, const HadamardMeta& m) {
    const std::vector<float>* s = m.signs_for(width);
    if (!s) return;
    for (uint32_t i = 0; i < width; ++i) x[i] *= (*s)[i];
    fwht_blocks_inplace(x, width, m.block_size);
}

inline void hadamard_unfold(float* x, uint32_t width, const HadamardMeta& m) {
    const std::vector<float>* s = m.signs_for(width);
    if (!s) return;
    fwht_blocks_inplace(x, width, m.block_size);
    for (uint32_t i = 0; i < width; ++i) x[i] *= (*s)[i];
}

}  // namespace vela::rt
