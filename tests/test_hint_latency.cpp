// R6: Hint отвечает сразу, диск читает кольцо, а не поток демона.
// Порог 5 мс на ответ Alloc держится и при 100 мс задержке pread (LD_PRELOAD).
#include <vela/client.hpp>
#include <vela/shard.hpp>

#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static double now_ms() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) * 1000.0 + double(ts.tv_nsec) / 1e6;
}

static bool write_all(int fd, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < n) {
        const ssize_t w = write(fd, p + sent, n - sent);
        if (w > 0) { sent += size_t(w); continue; }
        return false;
    }
    return true;
}

static uint64_t sum_words(const std::string& page) {
    uint64_t s = 0;
    for (uint32_t i = 0; i < kPageBytes / 4; ++i) {
        uint32_t w = 0;
        std::memcpy(&w, page.data() + i * 4, 4);
        s += w;
    }
    return s;
}

// Hint: кадр + u32 индекс шарда, ответ сразу.
static bool hint(int fd, uint32_t ix, Frame& resp, std::string& err, double& ms) {
    Frame h = request(Op::Hint);
    h.payload_len = 4;
    const double t0 = now_ms();
    if (!write_all(fd, &h, sizeof(h))) return false;
    if (!write_all(fd, &ix, 4)) return false;
    if (!read_exact(fd, &resp, sizeof(resp), err)) return false;
    ms = now_ms() - t0;
    return true;
}

static bool fill(int fd, uint32_t page, uint32_t ix, Frame& resp, std::string& err, double& ms) {
    Frame f = request(Op::Fill, page, Device::Gpu0);
    f.payload_len = 4;
    const double t0 = now_ms();
    if (!write_all(fd, &f, sizeof(f))) return false;
    if (!write_all(fd, &ix, 4)) return false;
    if (!read_exact(fd, &resp, sizeof(resp), err)) return false;
    ms = now_ms() - t0;
    return true;
}

int main() {
    const char* velad = std::getenv("VELAD_BIN");
    const char* xrd = std::getenv("XDG_RUNTIME_DIR");
    const char* shim = std::getenv("VELA_SLOW_PREAD");
    CHECK(velad && xrd && shim);

    char dir[512];
    std::snprintf(dir, sizeof(dir), "%s/vela-hint-%d", xrd, getpid());
    CHECK(mkdir(dir, 0700) == 0);
    char src[512], shard[512], sock[512];
    std::snprintf(src, sizeof(src), "%s/src.bin", dir);
    std::snprintf(shard, sizeof(shard), "%s/t.shard", dir);
    std::snprintf(sock, sizeof(sock), "%s/vela.sock", dir);

    std::string page0(kPageBytes, '\x11');
    std::string page1(kPageBytes, '\x22');
    FILE* f = std::fopen(src, "wb");
    CHECK(f);
    CHECK(std::fwrite(page0.data(), 1, kPageBytes, f) == kPageBytes);
    CHECK(std::fwrite(page1.data(), 1, kPageBytes, f) == kPageBytes);
    std::fclose(f);

    uint8_t sha[32] = {};
    std::string err;
    CHECK(pack_shard(src, shard, 2, 2ull * kPageBytes, sha, "hint-test", err));

    g_kid = fork();
    CHECK(g_kid >= 0);
    if (g_kid == 0) {
        ::setenv("LD_PRELOAD", shim, 1);  // каждое pread в демоне спит 100 мс
        execl(velad, "velad", "--pages", "4", "--socket", sock, "--shard", shard,
              (char*)nullptr);
        _exit(127);
    }
    std::atexit([] {
        if (g_kid > 0) { kill(g_kid, SIGKILL); waitpid(g_kid, nullptr, 0); }
    });

    int fd = -1;
    for (int i = 0; i < 400 && fd < 0; ++i) {
        usleep(50 * 1000);
        fd = connect_daemon(sock, err);
    }
    CHECK(fd >= 0);

    Frame resp{};
    // Три подсказки, берём лучшую: один провал планировщика под нагрузкой не
    // валит тест, а блокирующая реализация не даст ни одного быстрого ответа.
    double ms = 1e9;
    for (int i = 0; i < 3; ++i) {
        double sample = 0;
        CHECK(hint(fd, 1, resp, err, sample));
        CHECK(resp.status == int32_t(Status::Ok));
        CHECK(resp.payload_len == 0);
        if (sample < ms) ms = sample;
    }
    CHECK(ms < 5.0);  // ответ не ждёт диска

    // Дать кольцу дочитать 4 МиБ: страница мала, 60 мс с запасом.
    usleep(60 * 1000);

    double alloc_ms = 1e9;
    uint32_t page = 0;
    uint32_t spare[2] = {0, 0};
    for (int i = 0; i < 3; ++i) {
        const double t0 = now_ms();
        CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
        const double sample = now_ms() - t0;
        CHECK(resp.status == int32_t(Status::Ok));
        if (sample < alloc_ms) alloc_ms = sample;
        if (i == 0) page = resp.page_id;
        else spare[i - 1] = resp.page_id;
    }
    CHECK(alloc_ms < 5.0);  // демон не занят чтением подсказки
    for (uint32_t p : spare) {
        CHECK(exchange(fd, request(Op::Free, p), resp, err));
        CHECK(resp.status == int32_t(Status::Ok));
    }

    double hit_ms = 0;
    CHECK(fill(fd, page, 1, resp, err, hit_ms));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(hit_ms < 60.0);  // попадание в подсказку: диска нет (промах был бы >= 90)

    Frame sum = request(Op::Sum, page);
    CHECK(write_all(fd, &sum, sizeof(sum)));
    CHECK(read_exact(fd, &resp, sizeof(resp), err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(resp.payload_len == 8);
    uint64_t got = 0;
    CHECK(read_exact(fd, &got, 8, err));
    CHECK(got == sum_words(page1));  // байты именно второй страницы шарда

    CHECK(exchange(fd, request(Op::Free, page), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(exchange(fd, request(Op::Alloc, 0, Device::Gpu0), resp, err));
    CHECK(resp.status == int32_t(Status::Ok));
    const uint32_t other = resp.page_id;

    double miss_ms = 0;
    CHECK(fill(fd, other, 0, resp, err, miss_ms));
    CHECK(resp.status == int32_t(Status::Ok));
    CHECK(miss_ms >= 90.0);  // диск реально замедлен: путь miss держит 100 мс

    CHECK(exchange(fd, request(Op::Free, other), resp, err));
    close(fd);

    printf("OK: hint reply=%.1fms alloc=%.1fms hit=%.1fms miss=%.1fms\n", ms, alloc_ms,
           hit_ms, miss_ms);
    kill(g_kid, SIGTERM);
    waitpid(g_kid, nullptr, 0);
    g_kid = -1;
    return 0;
}
