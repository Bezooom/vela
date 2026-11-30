// Свой GGUF v3-ридер: синтетический файл, поиск тензоров, отказы на битом вводе.
#include <rt/gguf.hpp>

#include <unistd.h>

#include <cstdio>
#include <cmath>
#include <cstring>
#include <string>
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

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
    for (int k = 0; k < 4; ++k) v.push_back(static_cast<uint8_t>((x >> (8 * k)) & 0xFF));
}
void put_u64(std::vector<uint8_t>& v, uint64_t x) {
    for (int k = 0; k < 8; ++k) v.push_back(static_cast<uint8_t>((x >> (8 * k)) & 0xFF));
}
void put_str(std::vector<uint8_t>& v, const std::string& s) {
    put_u64(v, s.size());
    v.insert(v.end(), s.begin(), s.end());
}

std::string write_file(const std::vector<uint8_t>& bytes) {
    char tmpl[] = "/tmp/rt-gguf-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    CHECK(::write(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size()));
    ::close(fd);
    return tmpl;
}

std::vector<uint8_t> make_gguf(uint32_t type, uint64_t offset, uint64_t data_len,
                               bool bad_magic = false) {
    std::vector<uint8_t> v;
    put_u32(v, bad_magic ? 0x12345678u : 0x46554747u);
    put_u32(v, 3);
    put_u64(v, 1);
    put_u64(v, 2);
    put_str(v, "general.alignment");
    put_u32(v, 4);
    put_u32(v, 32);
    put_str(v, "general.architecture");
    put_u32(v, 8);
    put_str(v, "qwen35");
    put_str(v, "x");
    put_u32(v, 2);
    put_u64(v, 128);
    put_u64(v, 1);
    put_u32(v, type);
    put_u64(v, offset);
    while (v.size() % 32) v.push_back(0);
    std::vector<uint8_t> payload(static_cast<size_t>(data_len), 0);
    v.insert(v.end(), payload.begin(), payload.end());
    return v;
}

}  // namespace

static void check_f16() {
    CHECK(f32_to_f16(1.0f) == 0x3C00);
    CHECK(f32_to_f16(0.5f) == 0x3800);
    CHECK(f32_to_f16(65504.0f) == 0x7BFF);
    CHECK(f32_to_f16(1.0f / 1024.0f) == 0x1400);  // 2^-10
    CHECK(f32_to_f16(1e-6f) == 0x0011);      // субнормаль, шаг 2^-24
    CHECK(f32_to_f16(5.9604645e-8f) == 0x0001);
    for (float v : {0.015625f, 0.0236f, 1.0f, 3.5f, 1e-6f, 0.1f}) {
        const float back = f16_to_f32(f32_to_f16(v));
        CHECK(std::fabs(back - v) <= std::fabs(v) * 0.001f + 6e-8f);
    }
    CHECK(f16_to_f32(f32_to_f16(0.0f)) == 0.0f);
}

int main() {
    check_f16();
    {
        const std::string p = write_file(make_gguf(143, 0, 28));
        GgufFile g;
        std::string err;
        CHECK(g.open(p.c_str(), err));
        CHECK(g.version == 3 && g.alignment == 32);
        CHECK(g.tensors.size() == 1 && g.kv.size() == 2);
        const GgufTensor* t = g.find("x");
        CHECK(t && t->type == 143 && t->count() == 128 && t->nbytes() == 28);
        CHECK(g.find("y") == nullptr);
        CHECK(g.data(*t) != nullptr);
        CHECK(gguf_type_info(143).block_bytes == 28);
        CHECK(std::strcmp(gguf_type_info(143).name, "PTQ1_0") == 0);
        g.close();
        ::unlink(p.c_str());
    }
    {
        std::string err;
        const std::string p = write_file(make_gguf(143, 0, 28, true));
        GgufFile g;
        CHECK(!g.open(p.c_str(), err));
        ::unlink(p.c_str());
    }
    {
        std::string err;
        const std::string p = write_file(make_gguf(999, 0, 28));
        GgufFile g;
        CHECK(!g.open(p.c_str(), err));
        ::unlink(p.c_str());
    }
    {
        std::string err;
        const std::string p = write_file(make_gguf(143, 0, 4));
        GgufFile g;
        CHECK(!g.open(p.c_str(), err));
        ::unlink(p.c_str());
    }
    if (failures == 0) std::printf("OK: rt gguf\n");
    return failures == 0 ? 0 : 1;
}
