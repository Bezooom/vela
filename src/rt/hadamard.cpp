#include <rt/hadamard.hpp>

namespace vela::rt {

uint64_t HadamardMeta::total_signs() const {
    uint64_t n = 0;
    for (const auto& v : signs) n += v.size();
    return n;
}

const std::vector<float>* HadamardMeta::signs_for(uint32_t width) const {
    for (size_t k = 0; k < widths.size(); ++k) {
        if (widths[k] == width) return &signs[k];
    }
    return nullptr;
}

bool parse_hadamard(const GgufFile& g, HadamardMeta& out, std::string& err) {
    out = HadamardMeta{};
    const GgufKv* bs = g.find_kv("prism.hadamard.block_size");
    if (!bs || bs->kind != GgufKv::Kind::Int) {
        // Нет prism.hadamard.* — обычный GGUF (например Qwen3): Hadamard
        // выключен, fold/unfold становятся no-op через signs_for
        out = HadamardMeta{};
        return true;
    }
    const uint64_t block = bs->u;
    if (block < 2 || (block & (block - 1)) != 0 || block > (1u << 16)) {
        err = "block_size is not a power of two in [2, 65536]";
        return false;
    }
    out.block_size = static_cast<uint32_t>(block);
    const GgufKv* w = g.find_kv("prism.hadamard.sign_widths");
    const GgufKv* v = g.find_kv("prism.hadamard.sign_values");
    if (!w || !v || w->kind != GgufKv::Kind::IntArray || v->kind != GgufKv::Kind::IntArray) {
        err = "sign widths/values missing";
        return false;
    }
    uint64_t sum = 0;
    for (uint64_t x : w->ints) {
        if (x == 0 || x % block != 0) {
            err = "width " + std::to_string(x) + " not a multiple of block_size";
            return false;
        }
        sum += x;
    }
    if (sum != v->ints.size()) {
        err = "sign widths sum " + std::to_string(sum) + " != sign values " +
              std::to_string(v->ints.size());
        return false;
    }
    size_t pos = 0;
    const uint64_t mask = 0xFFFFFFFFull;
    for (uint64_t x : w->ints) {
        std::vector<float> s(static_cast<size_t>(x));
        for (size_t k = 0; k < s.size(); ++k) {
            const uint64_t b = v->ints[pos++];
            const int64_t sv = static_cast<int64_t>(b & mask);
            const int64_t signed_v = (sv & 0x80000000ll) ? sv - (1ll << 32) : sv;
            if (signed_v != 1 && signed_v != -1) {
                err = "sign value is not +-1";
                return false;
            }
            s[k] = static_cast<float>(signed_v);
        }
        out.widths.push_back(static_cast<uint32_t>(x));
        out.signs.push_back(std::move(s));
    }
    out.valid = true;
    return true;
}

}  // namespace vela::rt
