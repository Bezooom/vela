#include <rt/safetensors.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace vela::rt {

namespace {

struct SizeEntry {
    std::string_view name;
    DType t;
    uint32_t bytes;
};

constexpr SizeEntry kSizes[] = {
    {"F64", DType::F64, 8},   {"F32", DType::F32, 4},   {"F16", DType::F16, 2},
    {"BF16", DType::BF16, 2}, {"I64", DType::I64, 8},   {"I32", DType::I32, 4},
    {"I16", DType::I16, 2},   {"I8", DType::I8, 1},     {"U8", DType::U8, 1},
    {"BOOL", DType::Bool, 1}, {"F8_E4M3", DType::F8_E4M3, 1},
    {"F8_E5M2", DType::F8_E5M2, 1},
};

}  // namespace

const char* dtype_name(DType t) {
    for (const auto& e : kSizes) {
        if (e.t == t) return e.name.data();
    }
    return "UNKNOWN";
}

DType dtype_from(std::string_view name) {
    for (const auto& e : kSizes) {
        if (e.name == name) return e.t;
    }
    return DType::Unknown;
}

uint32_t dtype_bytes(DType t) {
    for (const auto& e : kSizes) {
        if (e.t == t) return e.bytes;
    }
    return 0;
}

uint64_t TensorInfo::count() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

bool SafeTensors::open(const char* path, std::string& err) {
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
    file_size = static_cast<uint64_t>(st.st_size);
    if (file_size < 9) {
        err = "file shorter than header length";
        close();
        return false;
    }
    uint8_t len8[8];
    if (::pread(fd, len8, 8, 0) != 8) {
        err = "short read of header length";
        close();
        return false;
    }
    uint64_t hlen = 0;
    for (int k = 0; k < 8; ++k) hlen |= static_cast<uint64_t>(len8[k]) << (8 * k);
    if (hlen == 0 || hlen > file_size - 8) {
        err = "header length out of file";
        close();
        return false;
    }
    if (hlen > (64u << 20)) {
        err = "header larger than 64 MiB";
        close();
        return false;
    }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    size_t got = 0;
    while (got < hdr.size()) {
        ssize_t n = ::pread(fd, hdr.data() + got, hdr.size() - got, static_cast<off_t>(8 + got));
        if (n <= 0) {
            err = "short read of header";
            close();
            return false;
        }
        got += static_cast<size_t>(n);
    }
    Json root;
    std::string perr;
    if (!json_parse(hdr, root, &perr)) {
        err = "header json: " + perr;
        close();
        return false;
    }
    if (root.type != Json::Type::Object) {
        err = "header is not a json object";
        close();
        return false;
    }
    header_bytes = hlen;
    data_bytes = file_size - 8 - hlen;
    const uint64_t block = 1u << 20;
    uint64_t map_bytes = (data_bytes + block - 1) / block * block;
    if (map_bytes == 0) map_bytes = 1;
    void* p = ::mmap(nullptr, static_cast<size_t>(map_bytes), PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
        err = "mmap: " + std::string(std::strerror(errno));
        close();
        return false;
    }
    base = static_cast<const uint8_t*>(p);
    tensors.clear();
    tensors.reserve(root.obj.size());
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const Json& v = kv.second;
        if (v.type != Json::Type::Object) {
            err = "tensor entry is not an object: " + kv.first;
            close();
            return false;
        }
        const Json* dt = v.get("dtype");
        const Json* sh = v.get("shape");
        const Json* off = v.get("data_offsets");
        if (!dt || dt->type != Json::Type::String || !sh || sh->type != Json::Type::Array || !off ||
            off->type != Json::Type::Array || off->arr.size() != 2) {
            err = "tensor missing fields: " + kv.first;
            close();
            return false;
        }
        TensorInfo t;
        t.name = kv.first;
        t.dtype = dtype_from(dt->str);
        for (const Json& d : sh->arr) {
            uint64_t dim = 0;
            if (!d.as_u64(dim)) {
                err = "bad shape dim: " + kv.first;
                close();
                return false;
            }
            t.shape.push_back(dim);
        }
        if (!off->arr[0].as_u64(t.begin) || !off->arr[1].as_u64(t.end)) {
            err = "bad data_offsets: " + kv.first;
            close();
            return false;
        }
        if (t.end < t.begin || t.end > data_bytes) {
            err = "data_offsets outside data area: " + kv.first;
            close();
            return false;
        }
        uint32_t eb = dtype_bytes(t.dtype);
        if (eb != 0) {
            uint64_t expect = t.count() * eb;
            if (expect != t.nbytes()) {
                err = "size mismatch for " + kv.first + ": shape gives " + std::to_string(expect) +
                      " bytes, offsets give " + std::to_string(t.nbytes());
                close();
                return false;
            }
        }
        tensors.push_back(std::move(t));
    }
    std::sort(tensors.begin(), tensors.end(),
              [](const TensorInfo& a, const TensorInfo& b) { return a.begin < b.begin; });
    for (size_t k = 1; k < tensors.size(); ++k) {
        if (tensors[k].begin < tensors[k - 1].end) {
            err = "overlapping tensors: " + tensors[k - 1].name + " / " + tensors[k].name;
            close();
            return false;
        }
    }
    return true;
}

void SafeTensors::close() {
    if (base) {
        uint64_t block = 1u << 20;
        uint64_t map_bytes = (data_bytes + block - 1) / block * block;
        if (map_bytes == 0) map_bytes = 1;
        ::munmap(const_cast<uint8_t*>(base), static_cast<size_t>(map_bytes));
        base = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
    file_size = header_bytes = data_bytes = 0;
    tensors.clear();
}

const TensorInfo* SafeTensors::find(std::string_view name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const uint8_t* SafeTensors::data(const TensorInfo& t) const {
    if (!base) return nullptr;
    return base + 8 + header_bytes + t.begin;
}

}  // namespace vela::rt
