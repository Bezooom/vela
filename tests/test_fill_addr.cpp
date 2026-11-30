// Сокетный Sum против velad_cuda. Считает байты страницы на GPU, не host-источник.
#include <vela/client.hpp>

#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <string>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static bool write_all(int fd, const void* data, size_t n) {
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

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: test_fill_addr SOCKET\n");
        return 2;
    }
    std::string err;
    const int fd = connect_daemon(argv[1], err);
    CHECK(fd >= 0);

    Frame resp{};
    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.device == uint32_t(Device::Gpu0));
    const uint32_t page = resp.page_id;

    Frame fill = request(Op::Fill, page, Device::Gpu0);
    fill.payload_len = 4;
    const uint32_t shard_ix = 0;
    CHECK(write_all(fd, &fill, sizeof(fill)));
    CHECK(write_all(fd, &shard_ix, 4));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 0);

    Frame sum = request(Op::Sum, page);
    CHECK(write_all(fd, &sum, sizeof(sum)));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 8);
    uint64_t got = 0;
    CHECK(read_exact(fd, &got, 8, err));
    const uint64_t word = 0x44444444ull;
    const uint64_t expect = word * (uint64_t(kPageBytes) / 4ull);
    CHECK(got == expect);
    close(fd);
    std::printf("OK: fill addr\n");
    return 0;
}
