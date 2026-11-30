// Свой ридер GGUF v3 для Bonsai (PTQ1_0, тип 143). mmap, без копий, без зависимостей.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace vela::rt {

struct GgufTypeInfo {
    const char* name = "UNKNOWN";
    uint32_t block_elems = 1;  // элементов в блоке квантования
    uint32_t block_bytes = 0;  // байт в блоке; 0 = неизвестный тип
};

GgufTypeInfo gguf_type_info(uint32_t id);

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims;  // dims[0] — длина строки
    uint32_t type = 0;
    uint64_t offset = 0;  // от начала области данных
    uint64_t count() const;
    uint64_t nbytes() const;  // 0, если тип неизвестен
};

struct GgufKv {
    enum class Kind : uint8_t { Int, Float, Bool, Str, StrArray, IntArray, Other };
    std::string key;
    uint32_t type = 0;
    Kind kind = Kind::Other;
    uint64_t u = 0;
    double f = 0.0;
    bool b = false;
    std::string s;
    std::vector<std::string> strs;
    std::vector<uint64_t> ints;
};

struct GgufFile {
    int fd = -1;
    const uint8_t* base = nullptr;
    uint64_t size = 0;
    uint32_t version = 0;
    uint32_t alignment = 32;
    uint64_t data_start = 0;
    uint64_t header_end = 0;
    std::vector<GgufKv> kv;
    std::vector<GgufTensor> tensors;

    bool open(const char* path, std::string& err);
    void close();
    const GgufTensor* find(std::string_view name) const;
    const GgufKv* find_kv(std::string_view key) const;
    const uint8_t* data(const GgufTensor& t) const;
};

// F16 -> F32 без зависимости от _Float16.
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // subnormal: нормализуем
            uint32_t e = 127 - 15 + 1;
            uint32_t m = man;
            while ((m & 0x400) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FF;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// F32 -> F16 с округлением к ближайшему (нужен для Q8_0-скейлов, как в ggml).
inline uint16_t f32_to_f16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu);
    const uint32_t man = bits & 0x7FFFFFu;
    if (e == 0xFF) return static_cast<uint16_t>(sign | (man ? 0x7E00u : 0x7C00u));
    int32_t he = e - 127 + 15;
    if (he >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    if (he <= 0) {
        // субнормаль: мантисса с неявной единицей, сдвиг вправо, округление к ближайшему
        const uint32_t m2 = man | 0x800000u;
        const int shift = 14 - he;
        if (shift >= 32) return static_cast<uint16_t>(sign);
        const uint32_t sub = (m2 + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | (sub & 0x3FFu));
    }
    const uint32_t m = man + 0x1000u;  // округление к ближайшему
    if (m & 0x800000u) return static_cast<uint16_t>(sign | ((he + 1) << 10));
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(he) << 10) | (m >> 13));
}

}  // namespace vela::rt
