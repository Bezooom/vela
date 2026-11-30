// Адаптер энкодера: имя тензора GGUF -> страницы 4 МиБ пейджера.
// Свой читатель, без внешних рантаймов; аллокации только на этапе map().
#pragma once

#include <vela/gguf.hpp>
#include <vela/pager.hpp>

#include <unistd.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vela {

struct EncoderRange {
    std::string name;
    uint64_t file_off = 0;
    uint64_t nbytes = 0;
    uint32_t first_page = 0;
    uint32_t page_count = 0;
};

class EncoderAdapter {
public:
    bool map(const char* path, const char* prefix, std::string& err) {
        if (!read_gguf(path, gguf_, err)) return false;
        ranges_.clear();
        const std::string p = prefix == nullptr ? "" : prefix;
        for (const TensorSpan& t : gguf_.tensors) {
            if (t.name.compare(0, p.size(), p) != 0 || t.nbytes == 0) continue;
            const uint64_t first = t.file_off / kPageBytes;
            const uint64_t last = (t.file_off + t.nbytes - 1) / kPageBytes;
            if (last >= (gguf_.file_size + kPageBytes - 1) / kPageBytes) {
                err = "tensor page out of file";
                ranges_.clear();
                return false;
            }
            ranges_.push_back(EncoderRange{t.name, t.file_off, t.nbytes, uint32_t(first),
                                           uint32_t(last - first + 1)});
        }
        if (ranges_.empty()) err = "no tensors match prefix";
        return !ranges_.empty();
    }

    // Прямое чтение страницы файла в буфер вызывающего. Хвост короче 4 МиБ.
    bool read_page(int fd, uint32_t page, void* buf, uint32_t& got, std::string& err) const {
        const uint64_t off = uint64_t(page) * kPageBytes;
        if (off >= gguf_.file_size) {
            err = "page out of file";
            return false;
        }
        uint32_t need = uint32_t(
            gguf_.file_size - off < kPageBytes ? gguf_.file_size - off : kPageBytes);
        auto* p = static_cast<uint8_t*>(buf);
        uint32_t have = 0;
        while (have < need) {
            const ssize_t n = ::pread(fd, p + have, need - have, static_cast<off_t>(off + have));
            if (n <= 0) {
                err = n == 0 ? "short page" : "pread";
                return false;
            }
            have += uint32_t(n);
        }
        got = have;
        return true;
    }

    const GgufMap& gguf() const { return gguf_; }
    const std::vector<EncoderRange>& ranges() const { return ranges_; }

private:
    GgufMap gguf_;
    std::vector<EncoderRange> ranges_;
};

}  // namespace vela
