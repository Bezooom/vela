// Срез 13: упреждающая загрузка страницы N+1. Проверка через след v1.
// Без CUDA в этом процессе: демон velad_cuda делает prefetch и копию.
#include <vela/client.hpp>

#include <cstdio>
#include <string>

using namespace vela;

namespace {

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                      \
        }                                                                  \
    } while (0)

struct Counts {
    uint32_t reads = 0;
    uint32_t h2d = 0;
};

bool do_touch(int fd, uint32_t page, Status& out, std::string& err) {
    Frame req = request(Op::Touch, page);
    Frame resp{};
    if (!exchange(fd, req, resp, err)) return false;
    out = Status(resp.status);
    return true;
}

bool do_trace(int fd, Counts& out, std::string& err) {
    Frame req = request(Op::Trace);
    Frame resp{};
    if (!exchange(fd, req, resp, err)) return false;
    if (resp.status != int(Status::Ok) ||
        resp.payload_len > kTraceRing * kTraceWireBytes ||
        resp.payload_len % kTraceWireBytes != 0) {
        err = "bad trace reply";
        return false;
    }
    uint8_t body[kTraceRing * kTraceWireBytes];
    if (resp.payload_len != 0 && !read_exact(fd, body, resp.payload_len, err)) return false;
    for (uint32_t i = 0; i < resp.payload_len / kTraceWireBytes; ++i) {
        const TraceRec r = unpack_trace(body + i * kTraceWireBytes);
        if (r.status != int(Status::Ok)) continue;
        if (r.stage == kStageRead) ++out.reads;
        if (r.stage == kStageH2D) ++out.h2d;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_prefetch SOCKET\n");
        return 2;
    }
    std::string err;
    const int fd = connect_daemon(argv[1], err);
    CHECK(fd >= 0);

    Status st = Status::BadOp;
    Counts a{}, b{}, c{}, d{}, e{};

    // Touch 0 грузит 0 и упреждающе 1: две записи Read и две H2D.
    CHECK(do_touch(fd, 0, st, err));
    CHECK(st == Status::Ok);
    CHECK(do_trace(fd, a, err));
    CHECK(a.reads == 2 && a.h2d == 2);

    // Touch 1 попал в кэш: только один новый Read/H2D для упреждённой страницы 2.
    CHECK(do_touch(fd, 1, st, err));
    CHECK(st == Status::Ok);
    CHECK(do_trace(fd, b, err));
    CHECK(b.reads == a.reads + 1 && b.h2d == a.h2d + 1);

    CHECK(do_touch(fd, 2, st, err));
    CHECK(st == Status::Ok);
    CHECK(do_trace(fd, c, err));
    CHECK(c.reads == b.reads + 1 && c.h2d == b.h2d + 1);

    // Страница 4 за пределом шарда: prefetch не выдаётся, счётчики стоят.
    CHECK(do_touch(fd, 3, st, err));
    CHECK(st == Status::Ok);
    CHECK(do_trace(fd, d, err));
    CHECK(d.reads == c.reads && d.h2d == c.h2d);

    CHECK(do_touch(fd, 99, st, err));
    CHECK(st == Status::BadId);
    CHECK(do_trace(fd, e, err));
    CHECK(e.reads == d.reads && e.h2d == d.h2d);

    std::printf("OK: prefetch slice 13 reads=%u h2d=%u\n", e.reads, e.h2d);
    close(fd);
    return 0;
}
