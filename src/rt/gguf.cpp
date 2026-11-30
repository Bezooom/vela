#include <rt/gguf.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>

namespace vela::rt {

namespace {

struct Reader {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    bool ok = true;

    uint8_t u8() {
        if (end - p < 1) {
            ok = false;
            return 0;
        }
        return *p++;
    }
    uint16_t u16() {
        if (end - p < 2) {
            ok = false;
            return 0;
        }
        const uint16_t v = static_cast<uint16_t>(p[0] | (p[1] << 8));
        p += 2;
        return v;
    }
    uint32_t u32() {
        if (end - p < 4) {
            ok = false;
            return 0;
        }
        uint32_t v = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        p += 4;
        return v;
    }
    uint64_t u64() {
        if (end - p < 8) {
            ok = false;
            return 0;
        }
        uint64_t v = 0;
        for (int k = 0; k < 8; ++k) v |= static_cast<uint64_t>(p[k]) << (8 * k);
        p += 8;
        return v;
    }
    std::string str() {
        const uint64_t n = u64();
        if (!ok || static_cast<uint64_t>(end - p) < n || n > (1u << 20)) {
            ok = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        p += n;
        return s;
    }
    void skip(uint64_t n) {
        if (static_cast<uint64_t>(end - p) < n) {
            ok = false;
            return;
        }
        p += n;
    }
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

bool read_kv(Reader& r, GgufKv& kv) {
    kv.key = r.str();
    if (!r.ok) return false;
    kv.type = r.u32();
    if (!r.ok) return false;
    switch (kv.type) {
        case 0: kv.u = r.u8(); kv.kind = GgufKv::Kind::Int; break;
        case 1: kv.u = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(r.u8()))); kv.kind = GgufKv::Kind::Int; break;
        case 2: kv.u = r.u16(); kv.kind = GgufKv::Kind::Int; break;
        case 3: kv.u = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(r.u16()))); kv.kind = GgufKv::Kind::Int; break;
        case 4: kv.u = r.u32(); kv.kind = GgufKv::Kind::Int; break;
        case 5: kv.u = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(r.u32()))); kv.kind = GgufKv::Kind::Int; break;
        case 6: {
            const uint32_t bits = r.u32();
            float f;
            std::memcpy(&f, &bits, 4);
            kv.f = f;
            kv.kind = GgufKv::Kind::Float;
            break;
        }
        case 7: kv.b = r.u8() != 0; kv.kind = GgufKv::Kind::Bool; break;
        case 8: kv.s = r.str(); kv.kind = GgufKv::Kind::Str; break;
        case 9: {
            const uint32_t at = r.u32();
            const uint64_t n = r.u64();
            if (!r.ok || n > (1u << 24)) return false;
            if (at == 8) {
                kv.kind = GgufKv::Kind::StrArray;
                kv.strs.reserve(static_cast<size_t>(n));
                for (uint64_t k = 0; k < n && r.ok; ++k) kv.strs.push_back(r.str());
            } else if (at == 4 || at == 10 || at == 5 || at == 11) {
                kv.kind = GgufKv::Kind::IntArray;
                kv.ints.reserve(static_cast<size_t>(n));
                const uint32_t width = (at == 4 || at == 5) ? 4 : 8;
                for (uint64_t k = 0; k < n && r.ok; ++k) {
                    if (width == 4) {
                        const uint32_t v = r.u32();
                        kv.ints.push_back(at == 5 ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v))) : v);
                    } else {
                        kv.ints.push_back(r.u64());
                    }
                }
            } else {
                kv.kind = GgufKv::Kind::Other;
                const uint64_t width = (at <= 3) ? 1 : (at <= 9 || at == 12 ? (at == 12 ? 8 : 4) : 8);
                r.skip(n * width);
            }
            break;
        }
        case 10: kv.u = r.u64(); kv.kind = GgufKv::Kind::Int; break;
        case 11: kv.u = r.u64(); kv.kind = GgufKv::Kind::Int; break;
        case 12: {
            const uint64_t bits = r.u64();
            double d;
            std::memcpy(&d, &bits, 8);
            kv.f = d;
            kv.kind = GgufKv::Kind::Float;
            break;
        }
        default: return false;
    }
    return r.ok;
}

}  // namespace

GgufTypeInfo gguf_type_info(uint32_t id) {
    switch (id) {
        case 0: return {"F32", 1, 4};
        case 1: return {"F16", 1, 2};
        case 2: return {"Q4_0", 32, 18};
        case 3: return {"Q4_1", 32, 20};
        case 6: return {"Q5_0", 32, 22};
        case 7: return {"Q5_1", 32, 24};
        case 8: return {"Q8_0", 32, 34};
        case 9: return {"Q8_1", 32, 36};
        case 10: return {"Q2_K", 256, 84};
        case 11: return {"Q3_K", 256, 110};
        case 12: return {"Q4_K", 256, 144};
        case 13: return {"Q5_K", 256, 176};
        case 14: return {"Q6_K", 256, 210};
        case 15: return {"Q8_K", 256, 292};
        case 24: return {"I8", 1, 1};
        case 25: return {"I16", 1, 2};
        case 26: return {"I32", 1, 4};
        case 27: return {"I64", 1, 8};
        case 28: return {"F64", 1, 8};
        case 30: return {"BF16", 1, 2};
        case 34: return {"TQ1_0", 256, 56};
        case 35: return {"TQ2_0", 256, 66};
        case 39: return {"MXFP4", 32, 17};
        case 142: return {"PQ2_0", 128, 34};
        case 143: return {"PTQ1_0", 128, 28};
        default: return {"UNKNOWN", 1, 0};
    }
}

uint64_t GgufTensor::count() const {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}

uint64_t GgufTensor::nbytes() const {
    const GgufTypeInfo ti = gguf_type_info(type);
    if (ti.block_bytes == 0) return 0;
    if (count() % ti.block_elems != 0) return 0;
    return count() / ti.block_elems * ti.block_bytes;
}

bool GgufFile::open(const char* path, std::string& err) {
    close();
    fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "open: " + std::string(std::strerror(errno));
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = "fstat: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    size = static_cast<uint64_t>(st.st_size);
    if (size < 32) {
        err = "file too short";
        close();
        return false;
    }
    void* p = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        err = "mmap: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    base = static_cast<const uint8_t*>(p);
    Reader r{base, base + size, true};
    const uint32_t magic = r.u32();
    if (magic != 0x46554747u) {
        err = "bad magic";
        close();
        return false;
    }
    version = r.u32();
    if (version != 3) {
        err = "unsupported version " + std::to_string(version);
        close();
        return false;
    }
    const uint64_t n_tensors = r.u64();
    const uint64_t n_kv = r.u64();
    if (!r.ok || n_tensors > 100000 || n_kv > 100000) {
        err = "bad counts";
        close();
        return false;
    }
    kv.clear();
    kv.reserve(static_cast<size_t>(n_kv));
    for (uint64_t k = 0; k < n_kv; ++k) {
        GgufKv e;
        if (!read_kv(r, e)) {
            err = "bad kv at " + std::to_string(k);
            close();
            return false;
        }
        kv.push_back(std::move(e));
    }
    tensors.clear();
    tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t k = 0; k < n_tensors; ++k) {
        GgufTensor t;
        t.name = r.str();
        const uint32_t nd = r.u32();
        if (!r.ok || nd == 0 || nd > 8) {
            err = "bad tensor dims";
            close();
            return false;
        }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = r.u64();
        t.type = r.u32();
        t.offset = r.u64();
        if (!r.ok) {
            err = "truncated tensor table";
            close();
            return false;
        }
        tensors.push_back(std::move(t));
    }
    header_end = static_cast<uint64_t>(r.p - base);
    if (const GgufKv* a = find_kv("general.alignment")) {
        if (a->kind == GgufKv::Kind::Int && a->u >= 8 && a->u <= 4096) alignment = static_cast<uint32_t>(a->u);
    }
    data_start = align_up(header_end, alignment);
    if (data_start > size) {
        err = "data start past end of file";
        close();
        return false;
    }
    const uint64_t avail = size - data_start;
    for (const auto& t : tensors) {
        const uint64_t nb = t.nbytes();
        if (nb == 0) {
            err = "unknown type or bad shape for " + t.name;
            close();
            return false;
        }
        if (t.offset > avail || nb > avail - t.offset) {
            err = "tensor past end of file: " + t.name;
            close();
            return false;
        }
    }
    std::vector<const GgufTensor*> order;
    order.reserve(tensors.size());
    for (const auto& t : tensors) order.push_back(&t);
    std::sort(order.begin(), order.end(), [](const GgufTensor* a, const GgufTensor* b) { return a->offset < b->offset; });
    for (size_t k = 1; k < order.size(); ++k) {
        if (order[k]->offset < order[k - 1]->offset + order[k - 1]->nbytes()) {
            err = "overlapping tensors: " + order[k - 1]->name + " / " + order[k]->name;
            close();
            return false;
        }
    }
    return true;
}

void GgufFile::close() {
    if (base) {
        ::munmap(const_cast<uint8_t*>(base), static_cast<size_t>(size));
        base = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    size = data_start = header_end = 0;
    kv.clear();
    tensors.clear();
}

const GgufTensor* GgufFile::find(std::string_view name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const GgufKv* GgufFile::find_kv(std::string_view key) const {
    for (const auto& e : kv) {
        if (e.key == key) return &e;
    }
    return nullptr;
}

const uint8_t* GgufFile::data(const GgufTensor& t) const {
    if (!base) return nullptr;
    return base + data_start + t.offset;
}

}  // namespace vela::rt
