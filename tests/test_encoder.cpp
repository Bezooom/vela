// Тест адаптера энкодера на локальном Bonsai GGUF: имена -> страницы -> байты.
#include <vela/encoder.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

int main(int argc, char** argv) {
    const char* path = "/home/bezoom/storage/vela/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf";
    EncoderAdapter enc;
    std::string err;
    CHECK(enc.map(path, "blk.0.", err));
    CHECK(enc.ranges().size() >= 5);
    CHECK(enc.ranges()[0].name == "blk.0.attn_gate.weight");
    CHECK(enc.ranges()[0].file_off / kPageBytes == enc.ranges()[0].first_page);

    const int fd = ::open(path, O_RDONLY);
    CHECK(fd >= 0);
    std::vector<uint8_t> got(kPageBytes), want(kPageBytes);
    uint32_t n = 0;
    const uint32_t page = enc.ranges()[0].first_page;
    CHECK(enc.read_page(fd, page, got.data(), n, err));
    CHECK(n > 0 && n <= kPageBytes);
    CHECK(::pread(fd, want.data(), n, static_cast<off_t>(uint64_t(page) * kPageBytes)) == ssize_t(n));
    CHECK(std::memcmp(got.data(), want.data(), n) == 0);

    uint32_t bad = 0;
    CHECK(!enc.read_page(fd, 0xFFFFFFFFu, got.data(), bad, err));
    ::close(fd);

    // R4: CLI `vela map PREFIX FILE` печатает те же диапазоны, что API, и сокет
    // не открывает. Бинарник передаётся аргументом из CMake.
    if (argc > 1) {
        char cmd[1024];
        std::snprintf(cmd, sizeof(cmd), "%s map blk.0. %s", argv[1], path);
        FILE* p = ::popen(cmd, "r");
        CHECK(p != nullptr);
        size_t k = 0;
        unsigned b = 0, e = 0;
        unsigned long long bytes = 0;
        while (std::fscanf(p, "%u %u %llu", &b, &e, &bytes) == 3) {
            CHECK(k < enc.ranges().size());
            const EncoderRange& r = enc.ranges()[k];
            CHECK(b == r.first_page);
            CHECK(e == r.first_page + r.page_count - 1);
            CHECK(bytes == r.nbytes);
            ++k;
        }
        const int rc = ::pclose(p);
        CHECK(rc == 0);
        CHECK(k == enc.ranges().size());  // CLI напечатал столько же строк, сколько диапазонов
    }
    std::printf("OK: encoder slice 16, ranges=%zu page=%u bytes=%u\n", enc.ranges().size(), page, n);
    return 0;
}
