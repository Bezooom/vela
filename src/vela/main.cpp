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

// Срез 3: офлайн-план ёмкости без старта демона. Считает по страницам 4 МиБ,
// поэтому цифры сходятся с тем, что реально выделит арена.
int run_plan(int argc, char** argv, int i) {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kPage = 4ull * kMiB;
    constexpr uint64_t kWeights = 5993834848ull;  // Ternary Bonsai 2.5 27B PTQ1_0
    constexpr uint64_t kSafety = 1ull * kGiB;     // активации, голова, запас
    constexpr uint64_t kSsmPerAgent = 192ull * kMiB;  // 48 страниц по 4 МиБ
    constexpr uint32_t kAttentionLayers = 16;
    constexpr uint64_t kKvF16 = 4096;   // 4 КиБ на токен на attention-слой
    constexpr uint64_t kKvF32 = 8192;
    constexpr uint64_t kKvK8V4 = 1568;  // 4 kv-головы x 392 байта (8+256+128)

    uint64_t vram = 0, ctx = 4096, want_agents = 0;
    uint64_t kv_layer = kKvF16;  // рантайм с 2026-12-08 держит KV в f16
    const char* kv_name = "f16";
    for (int k = i + 1; k < argc; ++k) {
        const char* a = argv[k];
        if (std::strcmp(a, "--vram") == 0 && k + 1 < argc) {
            char* endp = nullptr;
            const double v = std::strtod(argv[++k], &endp);
            if (!(v > 0.0) || (*endp != '\0' && *endp != 'G' && *endp != 'g')) {
                std::fprintf(stderr, "plan: bad --vram\n");
                return 2;
            }
            // Без суффикса — МиБ, с G — ГиБ: 24576 и 24G дают одно и то же.
            const bool gib = (*endp == 'G' || *endp == 'g');
            vram = static_cast<uint64_t>(v * static_cast<double>(gib ? kGiB : kMiB));
        } else if (std::strcmp(a, "--ctx") == 0 && k + 1 < argc) {
            ctx = std::strtoull(argv[++k], nullptr, 10);
        } else if (std::strcmp(a, "--agents") == 0 && k + 1 < argc) {
            want_agents = std::strtoull(argv[++k], nullptr, 10);
        } else if (std::strcmp(a, "--kv") == 0 && k + 1 < argc) {
            const char* v = argv[++k];
            if (std::strcmp(v, "f16") == 0) {
                kv_layer = kKvF16;
                kv_name = "f16";
            } else if (std::strcmp(v, "f32") == 0) {
                kv_layer = kKvF32;
                kv_name = "f32";
            } else if (std::strcmp(v, "k8v4") == 0) {
                kv_layer = kKvK8V4;
                kv_name = "k8v4";
            } else {
                std::fprintf(stderr, "plan: --kv expects f16|f32|k8v4\n");
                return 2;
            }
        } else {
            std::fprintf(stderr,
                         "usage: vela plan --vram 12G|24G|48G [--ctx TOKENS] [--kv f16|f32|k8v4] "
                         "[--agents N]\n");
            return 2;
        }
    }
    if (vram == 0 || ctx == 0) {
        std::fprintf(stderr, "plan: --vram is required\n");
        return 2;
    }
    if (vram <= kWeights + kSafety) {
        std::printf("fits=no reason=weights+safety\n");
        return 1;
    }
    const uint64_t arena = vram - kWeights - kSafety;
    const uint64_t kv_per_layer = (ctx * kv_layer + kPage - 1) / kPage * kPage;
    const uint64_t kv_agent = kv_per_layer * kAttentionLayers;
    const uint64_t per_agent = kSsmPerAgent + kv_agent;
    const uint64_t max_agents = arena / per_agent;

    std::printf("vram_mib=%llu\n", static_cast<unsigned long long>(vram >> 20));
    std::printf("weights_mib=%llu\n", static_cast<unsigned long long>(kWeights >> 20));
    std::printf("safety_mib=%llu\n", static_cast<unsigned long long>(kSafety >> 20));
    std::printf("arena_mib=%llu\n", static_cast<unsigned long long>(arena >> 20));
    std::printf("ctx=%llu\n", static_cast<unsigned long long>(ctx));
    std::printf("kv=%s\n", kv_name);
    std::printf("ssm_mib=%llu\n", static_cast<unsigned long long>(kSsmPerAgent >> 20));
    std::printf("kv_mib=%llu\n", static_cast<unsigned long long>(kv_agent >> 20));
    std::printf("per_agent_mib=%llu\n", static_cast<unsigned long long>(per_agent >> 20));
    std::printf("max_agents=%llu\n", static_cast<unsigned long long>(max_agents));
    if (want_agents) {
        if (want_agents <= max_agents) {
            const uint64_t slack = arena - want_agents * per_agent;
            std::printf("agents=%llu fits=yes slack_mib=%llu\n",
                        static_cast<unsigned long long>(want_agents),
                        static_cast<unsigned long long>(slack >> 20));
        } else {
            const uint64_t missing = want_agents * per_agent - arena;
            std::printf("agents=%llu fits=no missing_mib=%llu\n",
                        static_cast<unsigned long long>(want_agents),
                        static_cast<unsigned long long>(missing >> 20));
            return 1;
        }
    }
    return 0;
}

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
    if (first < argc && std::strcmp(argv[first], "plan") == 0) return run_plan(argc, argv, first);

    char def[512];
    if (path == nullptr && (path = default_socket(def, sizeof(def))) == nullptr) {
        std::fprintf(stderr, "XDG_RUNTIME_DIR не задан, укажите --socket\n");
        return 2;
    }
    if (first >= argc) {
        std::printf("usage: vela [--socket PATH] hello|stat|alloc [gpu0|gpu1|host]|free PAGE_ID|trace|sum PAGE|fill PAGE SHARD|hint SHARD|map PREFIX FILE|pack IN OUT [NAME]|plan --vram 12G|24G|48G [--ctx T] [--kv f16|f32] [--agents N]\n");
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
