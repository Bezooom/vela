// Шард среза 5. ADR-0006. Без CUDA.
#pragma once

#include <vela/pager.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace vela {

inline constexpr uint32_t kShardMagic = 0x44524853u;  // 'SHRD' little-endian
inline constexpr uint16_t kShardVersion = 1;
inline constexpr uint32_t kShardHeaderBytes = 4096;
inline constexpr uint32_t kShardNameBytes = 64;

struct ShardHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t header_bytes;
    uint32_t page_bytes;
    uint32_t page_count;
    uint32_t graph_first;
    uint32_t graph_pages;
    uint64_t source_size;
    uint8_t source_sha[32];
    char graph_name[kShardNameBytes];
};

static_assert(sizeof(ShardHeader) <= kShardHeaderBytes);
static_assert(kShardHeaderBytes % kAlign == 0);
static_assert(kPageBytes % kAlign == 0);

inline uint64_t shard_page_off(uint32_t index) {
    return uint64_t(kShardHeaderBytes) + uint64_t(index) * kPageBytes;
}

// Копирует первые page_count полных страниц src в шард. Хвост короче 4 МиБ не пишет.
inline bool pack_shard(const char* src_path, const char* dst_path, uint32_t page_count,
                       uint64_t source_size, const uint8_t source_sha[32], const char* graph_name,
                       std::string& err) {
    if (page_count == 0 || graph_name == nullptr || std::strlen(graph_name) >= kShardNameBytes) {
        err = "bad pack args";
        return false;
    }
    FILE* src = std::fopen(src_path, "rb");
    if (!src) {
        err = "open src";
        return false;
    }
    FILE* dst = std::fopen(dst_path, "wb");
    if (!dst) {
        std::fclose(src);
        err = "open dst";
        return false;
    }
    ShardHeader hdr{};
    hdr.magic = kShardMagic;
    hdr.version = kShardVersion;
    hdr.header_bytes = kShardHeaderBytes;
    hdr.page_bytes = kPageBytes;
    hdr.page_count = page_count;
    hdr.graph_first = 0;
    hdr.graph_pages = page_count;
    hdr.source_size = source_size;
    std::memcpy(hdr.source_sha, source_sha, 32);
    std::strncpy(hdr.graph_name, graph_name, kShardNameBytes - 1);
    char header[kShardHeaderBytes] = {};
    std::memcpy(header, &hdr, sizeof(hdr));
    if (std::fwrite(header, 1, kShardHeaderBytes, dst) != kShardHeaderBytes) {
        err = "write header";
        std::fclose(src);
        std::fclose(dst);
        return false;
    }
    std::string buf(kPageBytes, '\0');
    for (uint32_t i = 0; i < page_count; ++i) {
        if (std::fseek(src, static_cast<long>(uint64_t(i) * kPageBytes), SEEK_SET) != 0 ||
            std::fread(buf.data(), 1, kPageBytes, src) != kPageBytes ||
            std::fwrite(buf.data(), 1, kPageBytes, dst) != kPageBytes) {
            err = "copy page";
            std::fclose(src);
            std::fclose(dst);
            return false;
        }
    }
    std::fclose(src);
    std::fclose(dst);
    return true;
}

inline bool read_shard_header(const char* path, ShardHeader& hdr, std::string& err) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        err = "open";
        return false;
    }
    char header[kShardHeaderBytes];
    const bool ok = std::fread(header, 1, kShardHeaderBytes, f) == kShardHeaderBytes;
    std::fclose(f);
    if (!ok) {
        err = "short header";
        return false;
    }
    std::memcpy(&hdr, header, sizeof(hdr));
    if (hdr.magic != kShardMagic || hdr.version != kShardVersion || hdr.header_bytes != kShardHeaderBytes ||
        hdr.page_bytes != kPageBytes || hdr.page_count == 0 || hdr.graph_pages == 0 ||
        uint64_t(hdr.graph_first) + hdr.graph_pages > hdr.page_count) {
        err = "bad header";
        return false;
    }
    return true;
}

}  // namespace vela
