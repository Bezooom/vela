// H2D идёт из Fill в страницу клиента. Клиент читает след, сам CUDA не вызывает.
#include <vela/client.hpp>

#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

using namespace vela;

namespace {

#define CHECK(cond)                                                   \
    do {                                                              \
        if (!(cond)) {                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                 \
        }                                                             \
    } while (0)

struct Counts {
    uint32_t reads = 0;
    uint32_t h2d = 0;
    uint64_t last_read_ns = 0;
    uint64_t last_h2d_ns = 0;
};

bool write_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = write(fd, p + sent, n - sent);
        if (w > 0) {
            sent += size_t(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

bool do_fill(int fd, uint32_t page, uint32_t shard, Status& out, std::string& err) {
    Frame req = request(Op::Fill, page, Device::Gpu0);
    req.payload_len = 4;
    if (!write_all(fd, &req, sizeof(req)) || !write_all(fd, &shard, 4)) return false;
    Frame resp{};
    if (!read_exact(fd, &resp, sizeof(resp), err)) return false;
    out = Status(resp.status);
    return true;
}

bool do_trace(int fd, Counts& out, std::string& err) {
    Frame req = request(Op::Trace);
    Frame resp{};
    if (!exchange(fd, req, resp, err)) return false;
    if (resp.status != int(Status::Ok) ||
        resp.payload_len > kTraceRing * kTraceWireBytes ||
        resp.payload_len % kTraceWireBytes != 0 ||
        resp.page_id != resp.payload_len / kTraceWireBytes) {
        err = "bad trace reply";
        return false;
    }
    uint8_t body[kTraceRing * kTraceWireBytes];
    if (resp.payload_len != 0 && !read_exact(fd, body, resp.payload_len, err)) return false;
    for (uint32_t i = 0; i < resp.payload_len / kTraceWireBytes; ++i) {
        const TraceRec r = unpack_trace(body + i * kTraceWireBytes);
        if (r.status != int(Status::Ok)) continue;
        if (r.stage == kStageRead) { ++out.reads; out.last_read_ns = r.ns; }
        if (r.stage == kStageH2D) { ++out.h2d; out.last_h2d_ns = r.ns; }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_h2d SOCKET\n");
        return 2;
    }
    std::string err;
    const int fd = connect_daemon(argv[1], err);
    CHECK(fd >= 0);

    Frame resp{};
    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    const uint32_t page = resp.page_id;

    Status st = Status::BadOp;
    CHECK(do_fill(fd, page, 0, st, err));
    CHECK(st == Status::Ok);
    Counts a{};
    CHECK(do_trace(fd, a, err));
    CHECK(a.reads >= 1 && a.h2d >= 1);
    CHECK(a.last_h2d_ns >= a.last_read_ns);

    CHECK(do_fill(fd, page, 1, st, err));
    CHECK(st == Status::Ok);
    Counts c{};
    CHECK(do_trace(fd, c, err));
    CHECK(c.reads >= a.reads + 1 && c.h2d >= a.h2d + 1);

    CHECK(do_fill(fd, page, 99, st, err));
    CHECK(st == Status::BadId);

    std::printf("OK: h2d slice 10 reads=%u h2d=%u\n", c.reads, c.h2d);
    close(fd);
    return 0;
}
