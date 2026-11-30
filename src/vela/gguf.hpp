// Разметка GGUF на страницы контракта. Не грузит тензоры и не знает CUDA.
#pragma once

#include <vela/pager.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vela {
inline constexpr uint32_t kGgufMagic = 0x46554747u;  // 'GGUF'

struct TensorSpan {
    uint64_t file_off;  // абсолютное смещение в файле
    uint64_t nbytes;
    uint32_t type;
    std::string name;
};

struct FilePage {
    uint64_t file_off;
    uint32_t nbytes;  // 1..kPageBytes; хвост короче страницы
};

struct GgufMap {
    uint32_t version = 0;
    uint64_t alignment = 32;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
    std::vector<TensorSpan> tensors;
    std::vector<FilePage> pages;
};

namespace gguf_detail {

inline bool read_u32(FILE* f, uint32_t& v) { return std::fread(&v, 4, 1, f) == 1; }
inline bool read_u64(FILE* f, uint64_t& v) { return std::fread(&v, 8, 1, f) == 1; }

inline bool read_string(FILE* f, std::string& s, std::string& err) {
    uint64_t n = 0;
    if (!read_u64(f, n) || n > (1u << 20)) {
        err = "bad string";
        return false;
    }
    s.assign(static_cast<size_t>(n), '\0');
    if (n && std::fread(s.data(), 1, n, f) != n) {
        err = "short string";
        return false;
    }
    return true;
}

inline bool skip_value(FILE* f, uint32_t type, std::string& err) {
    switch (type) {
    case 0:
    case 1:
    case 7:
        return std::fseek(f, 1, SEEK_CUR) == 0;
    case 2:
    case 3:
        return std::fseek(f, 2, SEEK_CUR) == 0;
    case 4:
    case 5:
    case 6:
        return std::fseek(f, 4, SEEK_CUR) == 0;
    case 10:
    case 11:
    case 12:
        return std::fseek(f, 8, SEEK_CUR) == 0;
    case 8: {
        std::string s;
        return read_string(f, s, err);
    }
    case 9: {
        uint32_t et = 0;
        uint64_t n = 0;
        if (!read_u32(f, et) || !read_u64(f, n) || n > (1ull << 28)) {
            err = "bad array";
            return false;
        }
        for (uint64_t i = 0; i < n; ++i) {
            if (!skip_value(f, et, err)) return false;
        }
        return true;
    }
    default:
        err = "unknown gguf type";
        return false;
    }
}

}  // namespace gguf_detail

// Страницы покрывают файл без дыр. Смещения тензоров — из заголовка, размер
// тензора — до следующего (GGUF не хранит nbytes). Хвост короче 4 МиБ не добивается.
inline bool read_gguf(const char* path, GgufMap& out, std::string& err) {
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        err = "open";
        return false;
    }
    uint32_t magic = 0, ver = 0;
    uint64_t tensor_count = 0, meta_count = 0;
    if (!gguf_detail::read_u32(f, magic) || magic != kGgufMagic || !gguf_detail::read_u32(f, ver) ||
        ver < 2 || !gguf_detail::read_u64(f, tensor_count) || !gguf_detail::read_u64(f, meta_count)) {
        err = "header";
        std::fclose(f);
        return false;
    }
    out.version = ver;
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < meta_count; ++i) {
        std::string key;
        uint32_t typ = 0;
        if (!gguf_detail::read_string(f, key, err) || !gguf_detail::read_u32(f, typ)) {
            std::fclose(f);
            return false;
        }
        if (key == "general.alignment" && (typ == 4 || typ == 10)) {
            uint64_t a = 0;
            if (typ == 4) {
                uint32_t a32 = 0;
                if (!gguf_detail::read_u32(f, a32)) {
                    err = "alignment";
                    std::fclose(f);
                    return false;
                }
                a = a32;
            } else if (!gguf_detail::read_u64(f, a)) {
                err = "alignment";
                std::fclose(f);
                return false;
            }
            if (a == 0 || (a & (a - 1)) != 0) {
                err = "alignment";
                std::fclose(f);
                return false;
            }
            alignment = a;
        } else if (!gguf_detail::skip_value(f, typ, err)) {
            std::fclose(f);
            return false;
        }
    }

    struct Raw {
        uint64_t rel;
        uint32_t type;
        std::string name;
    };
    std::vector<Raw> raw;
    raw.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name;
        uint32_t n_dims = 0, typ = 0;
        uint64_t rel = 0;
        if (!gguf_detail::read_string(f, name, err) || !gguf_detail::read_u32(f, n_dims) || n_dims > 8) {
            std::fclose(f);
            return false;
        }
        if (std::fseek(f, static_cast<long>(n_dims) * 8, SEEK_CUR) != 0 ||
            !gguf_detail::read_u32(f, typ) || !gguf_detail::read_u64(f, rel)) {
            err = "tensor";
            std::fclose(f);
            return false;
        }
        raw.push_back({rel, typ, name});
    }
    const long header_end = std::ftell(f);
    if (header_end < 0 || std::fseek(f, 0, SEEK_END) != 0) {
        err = "tell";
        std::fclose(f);
        return false;
    }
    const long file_size = std::ftell(f);
    std::fclose(f);
    if (file_size < header_end) {
        err = "size";
        return false;
    }

    const uint64_t data_start = (uint64_t(header_end) + alignment - 1) & ~(alignment - 1);
    if (data_start > uint64_t(file_size)) {
        err = "data_start";
        return false;
    }
    out.alignment = alignment;
    out.data_start = data_start;
    out.file_size = uint64_t(file_size);

    std::sort(raw.begin(), raw.end(), [](const Raw& a, const Raw& b) { return a.rel < b.rel; });
    out.tensors.clear();
    out.tensors.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const uint64_t next = (i + 1 < raw.size()) ? raw[i + 1].rel : (out.file_size - data_start);
        if (next < raw[i].rel || data_start + next > out.file_size) {
            err = "tensor span";
            return false;
        }
        out.tensors.push_back({data_start + raw[i].rel, next - raw[i].rel, raw[i].type, raw[i].name});
    }

    out.pages.clear();
    const uint64_t npages = (out.file_size + kPageBytes - 1) / kPageBytes;
    out.pages.reserve(static_cast<size_t>(npages));
    for (uint64_t i = 0; i < npages; ++i) {
        const uint64_t off = i * kPageBytes;
        out.pages.push_back({off, uint32_t(std::min<uint64_t>(kPageBytes, out.file_size - off))});
    }
    return true;
}

}  // namespace vela
