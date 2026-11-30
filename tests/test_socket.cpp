// Срез 3: сокет v1 — два клиента, BadOp/Denied/Full, очистка по обрыву.
// Сборка: g++ -std=c++20 -Isrc tests/test_socket.cpp (velad собрать отдельно).
#include <vela/pager.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static const char* kSockName = "vela-test.sock";
static pid_t g_kid = -1;
static char g_path[512];

struct Client {
    int fd = -1;
    bool open(const char* path) {
        fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;
        // Мёртвый демон не должен вешать тест: чтение ждём максимум 3 с.
        const timeval tv{3, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, path, sizeof(sa.sun_path) - 1);
        return connect(fd, (sockaddr*)&sa, sizeof(sa)) == 0;
    }
    bool call(Frame req, Frame& resp) {
        req.magic = kMagic;
        req.version = kVersion;
        if (write(fd, &req, sizeof(req)) != (ssize_t)sizeof(req)) return false;
        size_t got = 0;
        while (got < sizeof(resp)) {
            const ssize_t r = read(fd, (uint8_t*)&resp + got, sizeof(resp) - got);
            if (r <= 0) return false;
            got += (size_t)r;
        }
        return resp.magic == kMagic && resp.op == 0xFFFF;
    }
    bool read_resp(Frame& resp) {
        size_t got = 0;
        while (got < sizeof(resp)) {
            const ssize_t r = read(fd, (uint8_t*)&resp + got, sizeof(resp) - got);
            if (r <= 0) return false;
            got += (size_t)r;
        }
        return resp.magic == kMagic && resp.op == 0xFFFF;
    }
};

int main() {
    const char* xrd = getenv("XDG_RUNTIME_DIR");
    CHECK(xrd != nullptr);
    std::snprintf(g_path, sizeof(g_path), "%s/%s", xrd, kSockName);
    // Ребёнок убирается на любом пути выхода (CHECK возвращает из main).
    std::atexit([] {
        if (g_kid > 0) {
            kill(g_kid, SIGKILL);
            waitpid(g_kid, nullptr, 0);
        }
        unlink(g_path);
    });
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s", xrd, kSockName);
    unlink(path);

    // velad должен быть собран: /tmp/velad (см. команду сборки в заголовке).
    const char* daemon_path = getenv("VELAD_BIN");
    CHECK(daemon_path != nullptr);
    const pid_t kid = fork();
    CHECK(kid >= 0);
    g_kid = kid;
    if (kid == 0) {
        execl(daemon_path, "velad", "--pages", "4", "--socket", path, (char*)nullptr);
        _exit(127);
    }

    // Ждём сокет и готовности.
    bool up = false;
    for (int i = 0; i < 100 && !up; ++i) {
        usleep(50 * 1000);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, path, sizeof(sa.sun_path) - 1);
        const int t = socket(AF_UNIX, SOCK_STREAM, 0);
        up = t >= 0 && connect(t, (sockaddr*)&sa, sizeof(sa)) == 0;
        if (t >= 0) close(t);
    }
    if (!up) {
        kill(kid, SIGKILL);
        waitpid(kid, nullptr, 0);
        std::printf("FAIL: velad not up\n");
        return 1;
    }

    Client a, b;
    CHECK(a.open(path));
    CHECK(b.open(path));
    Frame r{};

    // Hello v1 -> Ok
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Hello), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));
    CHECK(b.call(Frame{0, 0, uint16_t(Op::Hello), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));

    // BadOp: payload_len != 0
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 1, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::BadOp));

    // Stat: 4 страницы
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok) && r.page_id == 4);

    // Alloc x2 (A), alloc x2 (B) -> арена из 4 пуста; ещё Alloc(A) -> Full
    uint32_t a0 = 0, a1 = 0, b0 = 0;
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 1}, r));
    CHECK(r.status == int32_t(Status::Ok));
    a0 = r.page_id;
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 1}, r));
    CHECK(r.status == int32_t(Status::Ok));
    a1 = r.page_id;
    CHECK(b.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 2}, r));
    CHECK(r.status == int32_t(Status::Ok));
    b0 = r.page_id;
    CHECK(b.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 2}, r));
    CHECK(r.status == int32_t(Status::Ok));
    const uint32_t b1 = r.page_id;
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 1}, r));
    CHECK(r.status == int32_t(Status::Full));

    // Free чужой страницы: Denied (соединения разные — id разные)
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Free), 0, 0, b0, 0}, r));
    CHECK(r.status == int32_t(Status::Denied));

    // Free своей: Ok
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Free), 0, 0, a0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));

    // Обрыв клиента B: её страница возвращается стеком (Stat растёт на 1).
    uint32_t free_before = 0;
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));
    free_before = r.page_id;
    close(b.fd);
    b.fd = -1;
    bool reclaimed = false;
    for (int i = 0; i < 100 && !reclaimed; ++i) {
        usleep(20 * 1000);
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0}, r));
        reclaimed = r.page_id == free_before + 2;
    }
    CHECK(reclaimed);

    // Возврат после обрыва: следующий alloc отдаёт id, который держала B (LIFO).
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 1}, r));
    CHECK(r.status == int32_t(Status::Ok));
    CHECK(r.page_id == b0 || r.page_id == b1);
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Free), 0, 0, r.page_id, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));

    // Клиент A жив, BadOp не убил соединение
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 7, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::BadOp));
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Hello), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));

    // Половина кадра и молчание: другие клиенты обслуживаются, кадр
    // досылается — ответ приходит (socket_loop копит partial non-blocking).
    Client slow;
    CHECK(slow.open(path));
    Frame half{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0};
    half.magic = kMagic;
    half.version = kVersion;
    CHECK(write(slow.fd, &half, 12) == 12);
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));
    CHECK(write(slow.fd, (uint8_t*)&half + 12, 12) == 12);
    Frame sr{};
    CHECK(slow.read_resp(sr));
    CHECK(sr.status == int32_t(Status::Ok));
    close(slow.fd);

    // Полное кольцо: больше 256 alloc/free, Trace отдаёт ровно 4096 байт,
    // порядок от старой записи к новой (время не убывает, хвост — Free).
    for (int i = 0; i < 300; ++i) {
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 1}, r));
        CHECK(r.status == int32_t(Status::Ok));
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Free), 0, 0, r.page_id, 0}, r));
        CHECK(r.status == int32_t(Status::Ok));
    }
    CHECK(a.call(Frame{0, 0, uint16_t(Op::Trace), 0, 0, 0, 0}, r));
    CHECK(r.status == int32_t(Status::Ok));
    CHECK(r.payload_len == kTraceRing * kTraceWireBytes);
    CHECK(r.page_id == kTraceRing);
    uint8_t body[kTraceRing * kTraceWireBytes];
    size_t got = 0;
    while (got < r.payload_len) {
        const ssize_t n = read(a.fd, body + got, r.payload_len - got);
        CHECK(n > 0);
        got += size_t(n);
    }
    uint64_t prev_ns = 0;
    uint8_t prev_stage = 0xFF;
    for (uint32_t i = 0; i < kTraceRing; ++i) {
        const TraceRec rec = unpack_trace(body + i * kTraceWireBytes);
        CHECK(rec.status == int(Status::Ok));
        CHECK(rec.stage == kStageAlloc || rec.stage == kStageFree);
        if (i != 0) {
            CHECK(rec.ns >= prev_ns);
            CHECK(rec.stage != prev_stage);
        }
        prev_ns = rec.ns;
        prev_stage = rec.stage;
    }
    CHECK(unpack_trace(body + (kTraceRing - 1) * kTraceWireBytes).stage == kStageFree);


    close(a.fd);
    kill(kid, SIGTERM);
    int st = 0;
    waitpid(kid, &st, 0);
    g_kid = -1;  // уже похоронен
    unlink(path);

    std::printf("OK: socket slice 3\n");
    return 0;
}
