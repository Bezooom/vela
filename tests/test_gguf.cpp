// Разметка Bonsai GGUF: страницы 4 МиБ без дыр, хвост короткий, тензоры внутри файла.
#include <vela/gguf.hpp>

#include <cstdio>
#include <string>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static constexpr const char* kPath =
    "/home/bezoom/storage/vela/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf";
static constexpr uint64_t kBytes = 5993834848ull;

int main() {
    GgufMap map;
    std::string err;
    CHECK(read_gguf(kPath, map, err));
    CHECK(map.version == 3);
    CHECK(map.file_size == kBytes);
    CHECK(map.alignment != 0 && (map.alignment & (map.alignment - 1)) == 0);
    CHECK(map.data_start % map.alignment == 0);
    CHECK(map.data_start < map.file_size);
    CHECK(map.tensors.size() == 851);

    uint64_t covered = 0;
    for (const FilePage& p : map.pages) {
        CHECK(p.file_off == covered);
        CHECK(p.file_off % kAlign == 0);
        CHECK(p.nbytes > 0 && p.nbytes <= kPageBytes);
        if (p.file_off + kPageBytes <= map.file_size) CHECK(p.nbytes == kPageBytes);
        covered += p.nbytes;
    }
    uint64_t prev_end = map.data_start;
    for (const TensorSpan& t : map.tensors) {
        CHECK(t.file_off >= prev_end);
        CHECK(t.nbytes > 0);
        CHECK(t.file_off + t.nbytes <= map.file_size);
        prev_end = t.file_off + t.nbytes;
    }

    std::printf("OK: gguf map pages=%zu tail=%u tensors=%zu data_start=%llu\n",
                map.pages.size(), map.pages.back().nbytes, map.tensors.size(),
                (unsigned long long)map.data_start);
    return 0;
}
