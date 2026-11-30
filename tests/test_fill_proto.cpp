// Сокетный Fill/Sum. Адрес GPU клиенту не отдаётся.
#include <vela/client.hpp>
#include <vela/shard.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static pid_t g_kid = -1;

static uint64_t sum_words(const uint8_t* p) {
    uint64_t s = 0;
    for (uint32_t i = 0; i < kPageBytes / 4; ++i) {
        uint32_t w = 0;
        std::memcpy(&w, p + i * 4, 4);
        s += w;
    }
    return s;
}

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

int main() {
    const char* velad = std::getenv("VELAD_BIN");
    const char* xrd = std::getenv("XDG_RUNTIME_DIR");
    CHECK(velad && xrd);

    char dir[512];
    std::snprintf(dir, sizeof(dir), "%s/vela-fill-%d", xrd, getpid());
    CHECK(mkdir(dir, 0700) == 0);
    char src[512], shard[512], sock[512];
    std::snprintf(src, sizeof(src), "%s/src.bin", dir);
    std::snprintf(shard, sizeof(shard), "%s/t.shard", dir);
    std::snprintf(sock, sizeof(sock), "%s/vela.sock", dir);

    FILE* f = std::fopen(src, "wb");
    CHECK(f);
    std::string page0(kPageBytes, '\x11');
    std::string page1(kPageBytes, '\x22');
    CHECK(std::fwrite(page0.data(), 1, kPageBytes, f) == kPageBytes);
    CHECK(std::fwrite(page1.data(), 1, kPageBytes, f) == kPageBytes);
    std::fclose(f);
    const uint64_t expect0 = sum_words(reinterpret_cast<const uint8_t*>(page0.data()));
    const uint64_t expect1 = sum_words(reinterpret_cast<const uint8_t*>(page1.data()));
    CHECK(expect0 != expect1);

    uint8_t sha[32] = {};
    std::string err;
    CHECK(pack_shard(src, shard, 2, 2ull * kPageBytes, sha, "fill-test", err));

    const pid_t kid = fork();
    CHECK(kid >= 0);
    g_kid = kid;
    if (kid == 0) {
        execl(velad, "velad", "--pages", "4", "--socket", sock, "--shard", shard, (char*)nullptr);
        _exit(127);
    }
    std::atexit([] {
        if (g_kid > 0) {
            kill(g_kid, SIGKILL);
            waitpid(g_kid, nullptr, 0);
        }
    });

    int fd = -1;
    for (int i = 0; i < 400 && fd < 0; ++i) {
        usleep(50 * 1000);
        fd = connect_daemon(sock, err);
    }
    CHECK(fd >= 0);

    Frame resp{};
    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu1), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.device == uint32_t(Device::Gpu1));
    CHECK(resp.payload_len == 0);

    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.device == uint32_t(Device::Gpu0));
    const uint32_t mine = resp.page_id;

    Frame bad = request(Op::Fill, mine, Device::Gpu0);
    bad.payload_len = 0;
    CHECK(exchange(fd, bad, resp, err));
    CHECK(resp.status == int32_t(Status::BadOp));
    CHECK(exchange(fd, request(Op::Stat), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));

    Frame fill = request(Op::Fill, mine, Device::Gpu0);
    fill.payload_len = 4;
    const uint32_t shard_ix = 0;
    CHECK(write_all(fd, &fill, sizeof(fill)));
    CHECK(write_all(fd, &shard_ix, 4));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 0);
    CHECK(resp.page_id == mine);
    CHECK(resp.device == uint32_t(Device::Gpu0));

    Frame sum = request(Op::Sum, mine);
    CHECK(write_all(fd, &sum, sizeof(sum)));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 8);
    uint64_t got = 0;
    CHECK(read_exact(fd, &got, 8, err));
    CHECK(got == expect0);

    Frame split = request(Op::Fill, mine, Device::Gpu0);
    split.payload_len = 4;
    const uint32_t shard_ix1 = 1;
    CHECK(write_all(fd, &split, sizeof(split)));
    usleep(200 * 1000);
    CHECK(write_all(fd, &shard_ix1, 4));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 0);
    Frame sum1 = request(Op::Sum, mine);
    CHECK(write_all(fd, &sum1, sizeof(sum1)));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 8);
    uint64_t got1 = 0;
    CHECK(read_exact(fd, &got1, 8, err));
    CHECK(got1 == expect1);

    int fd2 = connect_daemon(sock, err);
    CHECK(fd2 >= 0);
    Frame deny = request(Op::Fill, mine, Device::Gpu0);
    deny.payload_len = 4;
    CHECK(write_all(fd2, &deny, sizeof(deny)));
    CHECK(write_all(fd2, &shard_ix, 4));
    CHECK(read_exact(fd2, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Denied));
    close(fd2);

    const int sfd = open(shard, O_RDWR);
    CHECK(sfd >= 0);
    CHECK(ftruncate(sfd, kShardHeaderBytes + 100) == 0);
    close(sfd);
    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    const uint32_t cold = resp.page_id;
    Frame fill_short = request(Op::Fill, cold, Device::Gpu0);
    fill_short.payload_len = 4;
    const uint32_t shard0 = 0;
    CHECK(write_all(fd, &fill_short, sizeof(fill_short)));
    CHECK(write_all(fd, &shard0, 4));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::BadOp));
    CHECK(exchange(fd, request(Op::Free, cold), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));

    const int sfd2 = open(shard, O_RDWR);
    CHECK(sfd2 >= 0);
    CHECK(ftruncate(sfd2, kShardHeaderBytes + kPageBytes) == 0);
    CHECK(pwrite(sfd2, page0.data(), kPageBytes, kShardHeaderBytes) == (ssize_t)kPageBytes);
    close(sfd2);
    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    const uint32_t again = resp.page_id;
    Frame fill_ok = request(Op::Fill, again, Device::Gpu0);
    fill_ok.payload_len = 4;
    CHECK(write_all(fd, &fill_ok, sizeof(fill_ok)));
    CHECK(write_all(fd, &shard0, 4));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    close(fd);

    kill(g_kid, SIGTERM);
    waitpid(g_kid, nullptr, 0);
    g_kid = -1;
    std::printf("OK: fill proto\n");
    return 0;
}
