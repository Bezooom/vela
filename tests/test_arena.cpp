// Срез 5, без GPU: формат шарда и LRU. Горячая страница не увеличивает счётчик чтения.
#include <vela/arena.hpp>
#include <vela/shard.hpp>

#include <cstdio>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static constexpr const char* kSrc =
    "/home/bezoom/storage/vela/models/nemotron_labs_image_30b_a3b_w5w4_gptq_24gb.safetensors";
static constexpr const char* kShard = "/home/bezoom/storage/vela/shards/nemotron-w5w4-prefix.shard";
static constexpr uint64_t kSourceSize = 24589186044ull;
static constexpr uint32_t kPages = 8;

static const uint8_t kSha[32] = {
    0xcf, 0x2a, 0xb0, 0x39, 0x60, 0x33, 0xf4, 0x44, 0xc3, 0x06, 0xc6, 0xc1, 0x5d, 0x0b, 0x35, 0x13,
    0x76, 0x7b, 0x1b, 0x5c, 0xf0, 0x1e, 0x8b, 0x5e, 0x76, 0x64, 0xc2, 0x17, 0x84, 0x41, 0xa5, 0xb1};

int main() {
    mkdir("/home/bezoom/storage/vela/shards", 0755);
    std::string err;
    CHECK(pack_shard(kSrc, kShard, kPages, kSourceSize, kSha, "nemotron-w5w4-prefix", err));

    ShardHeader hdr{};
    CHECK(read_shard_header(kShard, hdr, err));
    CHECK(hdr.page_count == kPages);
    CHECK(hdr.source_size == kSourceSize);
    CHECK(std::memcmp(hdr.source_sha, kSha, 32) == 0);
    for (uint32_t i = 0; i < kPages; ++i) CHECK(shard_page_off(i) % kAlign == 0);
    struct stat st {};
    CHECK(stat(kShard, &st) == 0);
    CHECK(uint64_t(st.st_size) == kShardHeaderBytes + uint64_t(kPages) * kPageBytes);

    FILE* src = std::fopen(kSrc, "rb");
    FILE* shard = std::fopen(kShard, "rb");
    CHECK(src && shard);
    std::vector<char> a(kPageBytes), b(kPageBytes);
    CHECK(std::fread(a.data(), 1, kPageBytes, src) == kPageBytes);
    CHECK(std::fseek(shard, static_cast<long>(shard_page_off(0)), SEEK_SET) == 0);
    CHECK(std::fread(b.data(), 1, kPageBytes, shard) == kPageBytes);
    CHECK(std::memcmp(a.data(), b.data(), kPageBytes) == 0);
    std::fclose(src);
    std::fclose(shard);

    ArenaCache cache(3);
    uint32_t disk = 0;
    uint32_t slot = 0;
    auto read = [&](uint32_t, uint32_t) { ++disk; return true; };
    CHECK(cache.fill(0, 10, 0, read, slot) == FillKind::Miss);
    CHECK(cache.fill(1, 11, 0, read, slot) == FillKind::Miss);
    CHECK(cache.fill(2, 12, 0, read, slot) == FillKind::Miss);
    CHECK(cache.fill(3, 13, 0, read, slot) == FillKind::Miss);
    CHECK(disk == 4);
    CHECK(cache.reads() == 4);
    CHECK(!cache.holds(0, 10));
    CHECK(cache.holds(1, 11));
    const uint32_t live = disk;
    CHECK(cache.fill(1, 11, 0, read, slot) == FillKind::Hit);
    CHECK(disk == live);
    CHECK(cache.fill(1, 99, 0, read, slot) == FillKind::Miss);
    CHECK(disk == live + 1);
    CHECK(cache.fill(0, 10, 0, read, slot) == FillKind::Miss);
    CHECK(disk == live + 2);
    ArenaCache owned(1);
    uint32_t owned_disk = 0;
    auto read_owned = [&](uint32_t, uint32_t) { ++owned_disk; return true; };
    CHECK(owned.fill(7, 1, 9, read_owned, slot) == FillKind::Miss);
    CHECK(owned.fill(8, 2, 0, read_owned, slot) == FillKind::NoSlot);
    CHECK(owned_disk == 1);
    CHECK(owned.holds(7, 1));
    owned.forget_owner(9);
    CHECK(!owned.holds(7, 1));
    CHECK(owned.fill(8, 2, 0, read_owned, slot) == FillKind::Miss);
    CHECK(owned_disk == 2);
    ArenaCache torn(1);
    uint32_t torn_disk = 0;
    auto torn_ok = [&](uint32_t, uint32_t) { ++torn_disk; return true; };
    auto torn_bad = [&](uint32_t, uint32_t) { return false; };
    CHECK(torn.fill(1, 1, 0, torn_ok, slot) == FillKind::Miss);
    CHECK(torn.fill(2, 2, 0, torn_bad, slot) == FillKind::Io);
    CHECK(!torn.holds(1, 1));
    CHECK(torn.fill(1, 1, 0, torn_ok, slot) == FillKind::Miss);
    CHECK(torn_disk == 2);
    std::printf("OK: arena map pages=%u reads=%u\n", kPages, disk);
    return 0;
}
