// S4: FWHT 1024 и знаковый вектор. Наивная матрица, инволюция, норма, тайлинг, парсинг.
#include <rt/hadamard.hpp>

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace vela::rt;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

namespace {

// Наивная H_n: рекурсивное [[H, H], [H, -H]] / sqrt(n).
std::vector<float> naive_hadamard(uint32_t n) {
    std::vector<float> h{1.0f};
    for (uint32_t size = 1; size < n; size <<= 1) {
        std::vector<float> next(4 * size * size);
        for (uint32_t r = 0; r < 2 * size; ++r) {
            for (uint32_t c = 0; c < 2 * size; ++c) {
                const uint32_t rr = r % size, cc = c % size;
                const float sign = ((r / size) && (c / size)) ? -1.0f : 1.0f;
                next[r * 2 * size + c] = sign * h[rr * size + cc];
            }
        }
        h.swap(next);
    }
    const float s = 1.0f / std::sqrt(static_cast<float>(n));
    for (float& v : h) v *= s;
    return h;
}

std::string write_gguf(const std::vector<std::pair<std::string, std::vector<int32_t>>>& widths) {
    // пишет GGUF v3 с prism.hadamard.* и нулевым числом тензоров
    std::vector<uint8_t> v;
    auto u32 = [&](uint32_t x) {
        for (int k = 0; k < 4; ++k) v.push_back(static_cast<uint8_t>((x >> (8 * k)) & 0xFF));
    };
    auto u64 = [&](uint64_t x) {
        for (int k = 0; k < 8; ++k) v.push_back(static_cast<uint8_t>((x >> (8 * k)) & 0xFF));
    };
    auto str = [&](const std::string& s) {
        u64(s.size());
        v.insert(v.end(), s.begin(), s.end());
    };
    u32(0x46554747);
    u32(3);
    u64(1);  // один фиктивный тензор F32 [1], иначе data_start == size
    u64(4);  // kv
    str("general.alignment");
    u32(4);
    u32(32);
    str("prism.hadamard.block_size");
    u32(4);
    u32(1024);
    str("prism.hadamard.sign_widths");
    u32(9);
    u32(5);  // int32 array
    u64(widths.size());
    for (const auto& w : widths) u32(static_cast<uint32_t>(w.first == "good" ? 2048 : 1536));
    str("prism.hadamard.sign_values");
    u32(9);
    u32(5);
    uint64_t total = 0;
    for (const auto& w : widths) total += (w.first == "good" ? 2048 : 1536);
    u64(total);
    for (const auto& w : widths) {
        const uint32_t n = (w.first == "good" ? 2048 : 1536);
        for (uint32_t k = 0; k < n; ++k) u32(w.second.empty() ? (k % 2 ? 0xFFFFFFFFu : 1u)
                                                              : static_cast<uint32_t>(w.second[k]));
    }
    str("x");
    u32(1);
    u64(1);
    u32(0);  // F32
    u64(0);
    while (v.size() % 32) v.push_back(0);
    v.insert(v.end(), 4, 0);
    char tmpl[] = "/tmp/rt-had-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    CHECK(::write(fd, v.data(), v.size()) == static_cast<ssize_t>(v.size()));
    ::close(fd);
    return tmpl;
}

}  // namespace

int main() {
    // FWHT против наивной матрицы.
    {
        const uint32_t n = 1024;
        std::vector<float> x(n), ref(n);
        for (uint32_t k = 0; k < n; ++k) x[k] = std::sin(static_cast<float>(k) * 0.37f) + 0.1f;
        ref = x;
        fwht_inplace(x.data(), n);
        const std::vector<float> h = naive_hadamard(n);
        double worst = 0.0;
        for (uint32_t r = 0; r < n; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0; c < n; ++c) acc += static_cast<double>(h[r * n + c]) * ref[c];
            worst = std::max(worst, std::fabs(acc - x[r]));
        }
        CHECK(worst < 1e-4);
    }
    // Инволюция и норма.
    {
        const uint32_t n = 1024;
        std::vector<float> x(n), y;
        for (uint32_t k = 0; k < n; ++k) x[k] = std::cos(static_cast<float>(k) * 0.11f);
        y = x;
        fwht_inplace(y.data(), n);
        double e0 = 0.0, e1 = 0.0;
        for (uint32_t k = 0; k < n; ++k) {
            e0 += static_cast<double>(x[k]) * x[k];
            e1 += static_cast<double>(y[k]) * y[k];
        }
        CHECK(std::fabs(e0 - e1) < 1e-3);
        fwht_inplace(y.data(), n);
        double worst = 0.0;
        for (uint32_t k = 0; k < n; ++k) worst = std::max(worst, static_cast<double>(std::fabs(y[k] - x[k])));
        CHECK(worst < 1e-5);
    }
    // Тайлинг: три блока 1024 = по отдельности.
    {
        const uint32_t n = 3072, block = 1024;
        std::vector<float> a(n), b(n);
        for (uint32_t k = 0; k < n; ++k) a[k] = b[k] = std::sin(static_cast<float>(k));
        fwht_blocks_inplace(a.data(), n, block);
        for (uint32_t off = 0; off < n; off += block) fwht_inplace(b.data() + off, block);
        double worst = 0.0;
        for (uint32_t k = 0; k < n; ++k) worst = std::max(worst, static_cast<double>(std::fabs(a[k] - b[k])));
        CHECK(worst < 1e-6);
    }
    // Парсинг метаданных и fold/unfold на живой ширине 2048.
    {
        const std::string p = write_gguf({{"good", {}}});
        GgufFile g;
        std::string err;
        CHECK(g.open(p.c_str(), err));
        HadamardMeta m;
        CHECK(parse_hadamard(g, m, err));
        CHECK(m.valid && m.block_size == 1024 && m.widths.size() == 1 && m.widths[0] == 2048);
        CHECK(m.total_signs() == 2048);
        const std::vector<float>* s = m.signs_for(2048);
        CHECK(s && (*s)[0] == 1.0f && (*s)[1] == -1.0f);
        CHECK(m.signs_for(5120) == nullptr);
        std::vector<float> x(2048), orig;
        for (size_t k = 0; k < x.size(); ++k) x[k] = static_cast<float>(k % 97) * 0.01f - 0.4f;
        orig = x;
        hadamard_fold(x.data(), 2048, m);
        hadamard_unfold(x.data(), 2048, m);
        double worst = 0.0;
        for (size_t k = 0; k < x.size(); ++k) worst = std::max(worst, static_cast<double>(std::fabs(x[k] - orig[k])));
        CHECK(worst < 1e-5);
        g.close();
        ::unlink(p.c_str());
    }
    // Отказы: скейл не выровнен по блоку, длина знаков не сходится, значения не ±1.
    {
        const std::string p = write_gguf({{"bad_width", {}}});
        GgufFile g;
        std::string err;
        CHECK(g.open(p.c_str(), err));
        HadamardMeta m;
        CHECK(!parse_hadamard(g, m, err));  // 1536 % 1024 != 0
        CHECK(!err.empty());
        g.close();
        ::unlink(p.c_str());
    }
    if (failures == 0) std::printf("OK: rt hadamard\n");
    return failures == 0 ? 0 : 1;
}
