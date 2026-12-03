// vela CLI: команды сокета v1 на одном соединении.
// Сборка: g++ -std=c++20 -Isrc src/vela/main.cpp -o vela
// Пример: vela stat alloc gpu0 stat free 3 stat
#include <vela/client.hpp>
#include <vela/encoder.hpp>
#include <vela/sha256.hpp>
#include <vela/shard.hpp>

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

using namespace vela;

namespace {

bool parse_device(const char* s, Device& d) {
    if (std::strcmp(s, "gpu0") == 0) { d = Device::Gpu0; return true; }
    if (std::strcmp(s, "gpu1") == 0) { d = Device::Gpu1; return true; }
    if (std::strcmp(s, "host") == 0) { d = Device::Host; return true; }
    return false;
}

// Офлайн-команды: сокет не открывают.
int run_map(int argc, char** argv, int i) {
    if (i + 2 >= argc) {
        std::fprintf(stderr, "usage: vela map PREFIX FILE\n");
        return 2;
    }
    const char* prefix = argv[i + 1];
    const char* file = argv[i + 2];
    EncoderAdapter enc;
    std::string err;
    if (!enc.map(file, prefix, err)) {
        std::fprintf(stderr, "map: %s\n", err.c_str());
        return 1;
    }
    for (const EncoderRange& r : enc.ranges()) {
        const uint32_t last = r.first_page + r.page_count - 1;
        std::printf("%u %u %" PRIu64 "\n", r.first_page, last, r.nbytes);
    }
    return 0;
}

int run_pack(int argc, char** argv, int i) {
    if (i + 2 >= argc) {
        std::fprintf(stderr, "usage: vela pack IN OUT [NAME]\n");
        return 2;
    }
    const char* in = argv[i + 1];
    const char* out = argv[i + 2];
    const char* name = (i + 3 < argc) ? argv[i + 3] : "graph";

    struct stat st {};
    if (::stat(in, &st) != 0 || !S_ISREG(st.st_mode)) {
        std::fprintf(stderr, "pack: stat %s: %s\n", in, std::strerror(errno));
        return 1;
    }
    const uint64_t size = uint64_t(st.st_size);
    const uint32_t pages = uint32_t(size / kPageBytes);  // хвост короче 4 МиБ не пишется
    if (pages == 0) {
        std::fprintf(stderr, "pack: файл короче страницы\n");
        return 1;
    }
    FILE* f = std::fopen(in, "rb");
    if (!f) {
        std::fprintf(stderr, "pack: open %s\n", in);
        return 1;
    }
    Sha256 sha;
    std::vector<uint8_t> buf(kPageBytes);
    uint64_t left = uint64_t(pages) * kPageBytes;  // хвост не хэшируем: он не попадёт в шард
    while (left != 0) {
        const size_t want = left < buf.size() ? size_t(left) : buf.size();
        if (std::fread(buf.data(), 1, want, f) != want) {
            std::fclose(f);
            std::fprintf(stderr, "pack: read\n");
            return 1;
        }
        sha.update(buf.data(), want);
        left -= want;
    }
    std::fclose(f);
    uint8_t digest[32];
    sha.final(digest);

    std::string err;
    if (!pack_shard(in, out, pages, size, digest, name, err)) {
        std::fprintf(stderr, "pack: %s\n", err.c_str());
        return 1;
    }
    char hex[65];
    for (int k = 0; k < 32; ++k) std::sprintf(hex + 2 * k, "%02x", digest[k]);
    std::printf("pack Ok pages=%u bytes=%" PRIu64 " sha=%s\n", pages,
                uint64_t(pages) * kPageBytes, hex);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = nullptr;
    int first = 1;
    if (argc > 1 && std::strcmp(argv[1], "--socket") == 0) {
        if (argc < 3) {
            std::fprintf(stderr, "--socket нужен путь\n");
            return 2;
        }
        path = argv[2];
        first = 3;
    }
    // map и pack сокет не открывают: это файловые операции.
    if (first < argc && std::strcmp(argv[first], "map") == 0) return run_map(argc, argv, first);
    if (first < argc && std::strcmp(argv[first], "pack") == 0) return run_pack(argc, argv, first);

    char def[512];
    if (path == nullptr && (path = default_socket(def, sizeof(def))) == nullptr) {
        std::fprintf(stderr, "XDG_RUNTIME_DIR не задан, укажите --socket\n");
        return 2;
    }
    if (first >= argc) {
        std::printf("usage: vela [--socket PATH] hello|stat|alloc [gpu0|gpu1|host]|free PAGE_ID|trace|sum PAGE|fill PAGE SHARD|hint SHARD|map PREFIX FILE|pack IN OUT [NAME]\n");
        return 2;
    }

    std::string err;
    const int fd = connect_daemon(path, err);
    if (fd < 0) {
        std::fprintf(stderr, "connect %s: %s\n", path, err.c_str());
        return 1;
    }

    // Все команды одного вызова идут через одно соединение: owner страниц —
    // этот conn_id, и при выходе демон вернёт незакрытые страницы в стек.
    int rc = 0;
    bool stop = false;
    for (int i = first; i < argc; ++i) {
        Frame req{};
        const char* cmd = argv[i];
        if (std::strcmp(cmd, "hello") == 0) {
            req = request(Op::Hello);
        } else if (std::strcmp(cmd, "stat") == 0) {
            req = request(Op::Stat);
        } else if (std::strcmp(cmd, "alloc") == 0) {
            Device dev = Device::Gpu0;
            if (i + 1 < argc && parse_device(argv[i + 1], dev)) ++i;
            req = request(Op::Alloc, 0, dev);
        } else if (std::strcmp(cmd, "free") == 0) {
            if (i + 1 >= argc || !std::isdigit(static_cast<unsigned char>(argv[i + 1][0]))) {
                std::fprintf(stderr, "free нужен page id\n");
                rc = 2;
                break;
            }
            req = request(Op::Free, (uint32_t)std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(cmd, "sum") == 0) {
            if (i + 1 >= argc || !std::isdigit(static_cast<unsigned char>(argv[i + 1][0]))) {
                std::fprintf(stderr, "sum нужен page id\n");
                rc = 2;
                break;
            }
            const uint32_t page = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            Frame reqs = request(Op::Sum, page);
            if (!exchange(fd, reqs, req, err)) {
                std::fprintf(stderr, "sum: %s\n", err.c_str());
                rc = 1;
                break;
            }
            const Status sst = Status(req.status);
            if (sst != Status::Ok) {
                rc = 1;
                std::printf("sum %s page=%u\n", status_name(sst), page);
                continue;
            }
            uint64_t total = 0;
            if (req.payload_len != 8 || !read_exact(fd, &total, 8, err)) {
                std::fprintf(stderr, "sum: payload %u\n", req.payload_len);
                rc = 1;
                break;
            }
            std::printf("sum Ok page=%u sum=%llu\n", page, (unsigned long long)total);
            continue;
        } else if (std::strcmp(cmd, "trace") == 0) {
            req = request(Op::Trace);
        } else if (std::strcmp(cmd, "hint") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "hint нужен индекс шарда\n");
                rc = 2;
                break;
            }
            const uint32_t shard = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            Frame reqh = request(Op::Hint);
            reqh.payload_len = 4;
            if (write(fd, &reqh, sizeof(reqh)) != (ssize_t)sizeof(reqh) ||
                write(fd, &shard, 4) != 4 || !read_exact(fd, &req, sizeof(req), err)) {
                std::fprintf(stderr, "hint: %s\n", err.empty() ? "write" : err.c_str());
                rc = 1;
                break;
            }
            const Status hst = Status(req.status);
            if (hst != Status::Ok) rc = 1;
            std::printf("hint %s shard=%u\n", status_name(hst), shard);
            continue;
        } else if (std::strcmp(cmd, "fill") == 0) {
            if (i + 2 >= argc) {
                std::fprintf(stderr, "fill нужен page и индекс шарда\n");
                rc = 2;
                break;
            }
            const uint32_t page = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            const uint32_t shard = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            Frame reqf = request(Op::Fill, page, Device::Gpu0);
            reqf.payload_len = 4;
            if (write(fd, &reqf, sizeof(reqf)) != (ssize_t)sizeof(reqf) ||
                write(fd, &shard, 4) != 4 ||
                !read_exact(fd, &req, sizeof(req), err)) {
                std::fprintf(stderr, "fill: %s\n", err.empty() ? "write" : err.c_str());
                rc = 1;
                break;
            }
            const Status fst = Status(req.status);
            if (fst != Status::Ok) rc = 1;
            std::printf("fill %s page=%u\n", status_name(fst), req.page_id);
            continue;
        } else {
            std::fprintf(stderr, "неизвестная команда: %s\n", cmd);
            rc = 2;
            break;
        }

        Frame resp{};
        if (!exchange(fd, req, resp, err)) {
            std::fprintf(stderr, "%s: %s\n", cmd, err.c_str());
            rc = 1;
            break;
        }
        const Status st = Status(resp.status);
        if (st != Status::Ok) rc = 1;
        switch (Op(req.op)) {
        case Op::Hello:
            std::printf("hello %s\n", status_name(st));
            break;
        case Op::Stat:
            std::printf("stat %s free=%u\n", status_name(st), resp.page_id);
            break;
        case Op::Alloc:
            std::printf("alloc %s page=%u device=%s\n", status_name(st), resp.page_id,
                        device_name(Device(resp.device)));
            break;
        case Op::Free:
            std::printf("free %s page=%u\n", status_name(st), resp.page_id);
            break;
        case Op::Trace: {
            if (st != Status::Ok) {
                std::printf("trace %s\n", status_name(st));
                break;
            }
            if (resp.payload_len > kTraceRing * kTraceWireBytes ||
                resp.payload_len % kTraceWireBytes != 0 ||
                resp.page_id != resp.payload_len / kTraceWireBytes) {
                std::fprintf(stderr, "trace: битый payload %u\n", resp.payload_len);
                rc = 1;
                stop = true;
                break;
            }
            uint8_t body[kTraceRing * kTraceWireBytes];
            if (resp.payload_len != 0 && !read_exact(fd, body, resp.payload_len, err)) {
                std::fprintf(stderr, "trace: %s\n", err.c_str());
                rc = 1;
                stop = true;
                break;
            }
            const uint32_t nrec = resp.payload_len / kTraceWireBytes;
            uint64_t ts[kTraceRing];
            uint32_t reads = 0;
            uint32_t evicts = 0;
            for (uint32_t k = 0; k < nrec; ++k) {
                const TraceRec rec = unpack_trace(body + k * kTraceWireBytes);
                ts[k] = rec.ns;
                if (rec.stage == kStageRead) ++reads;
                if (rec.stage == kStageEvict) ++evicts;
            }
            const GapStats p = gap_stats(ts, nrec);
            if (!p.ok) {
                std::printf("trace Ok records=%u gaps=0 p95_gap_us=na p99_gap_us=na reads=%u evicts=%u\n",
                            nrec, reads, evicts);
            } else {
                std::printf("trace Ok records=%u gaps=%u p95_gap_us=%llu p99_gap_us=%llu reads=%u evicts=%u\n",
                            nrec, p.gaps, (unsigned long long)(p.p95_ns / 1000ull),
                            (unsigned long long)(p.p99_ns / 1000ull), reads, evicts);
            }
            break;
        }
        case Op::Fill:
        case Op::Hint:
        case Op::Sum:
            break;
        }
        if (stop) break;
    }
    std::fflush(stdout);
    close(fd);
    return rc;
}
