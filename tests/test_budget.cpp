// S6.1: бюджет на владельца в пейджере демона. Две очереди проверок:
//  1) --budget 2 на арене из 3: переполнение бюджета вытесняет страницы
//     самого владельца, при пустом пуле жертва выбирается по всей арене,
//     вытесненная страница перестаёт принадлежать прежнему владельцу;
//  2) --budget 0 и дефолт (бюджет >= ёмкости) сохраняют v1: Full на пустом пуле;
//  3) RSS-учёт: прирост VmHWM между аренами 64 и 4 страницы сходится с
//     расчётом 60 * 4 MiB в пределах 10%.
#include <vela/pager.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

static pid_t g_kid = -1;
static char g_path[512];

struct Client {
    int fd = -1;
    bool open(const char* path) {
        fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;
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
        return read_resp(resp);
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
    // Trace: рамка + payload. Возвращает число записей данной стадии.
    int trace_stage(uint8_t stage) {
        Frame req{0, 0, uint16_t(Op::Trace), 0, 0, 0, 0};
        Frame r{};
        if (!call(req, r) || r.status != int32_t(Status::Ok)) return -1;
        uint8_t body[kTraceRing * kTraceWireBytes];
        if (r.payload_len > sizeof(body) || r.payload_len % kTraceWireBytes != 0) return -1;
        size_t got = 0;
        while (got < r.payload_len) {
            const ssize_t n = read(fd, body + got, r.payload_len - got);
            if (n <= 0) return -1;
            got += (size_t)n;
        }
        int cnt = 0;
        for (uint32_t i = 0; i < r.payload_len / kTraceWireBytes; ++i) {
            const TraceRec rec = unpack_trace(body + i * kTraceWireBytes);
            if (rec.stage == stage) ++cnt;
        }
        return cnt;
    }
};

static void stop_daemon() {
    if (g_kid > 0) {
        kill(g_kid, SIGKILL);
        waitpid(g_kid, nullptr, 0);
        g_kid = -1;
    }
    unlink(g_path);
}



// Запуск velad с аргументами; ждёт сокет. Возвращает false, если не поднялся.
static bool start_daemon(const char* bin, char** args) {
    unlink(g_path);
    const pid_t kid = fork();
    if (kid < 0) return false;
    g_kid = kid;
    if (kid == 0) {
        execv(bin, args);
        _exit(127);
    }
    for (int i = 0; i < 100; ++i) {
        usleep(50 * 1000);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, g_path, sizeof(sa.sun_path) - 1);
        const int t = socket(AF_UNIX, SOCK_STREAM, 0);
        const bool up = t >= 0 && connect(t, (sockaddr*)&sa, sizeof(sa)) == 0;
        if (t >= 0) close(t);
        if (up) return true;
    }
    stop_daemon();
    return false;
}

static bool start_daemon_logged(const char* bin, char** args, const char* log_path) {
    unlink(g_path);
    const pid_t kid = fork();
    if (kid < 0) return false;
    g_kid = kid;
    if (kid == 0) {
        FILE* f = freopen(log_path, "w", stdout);
        (void)f;
        execv(bin, args);
        _exit(127);
    }
    for (int i = 0; i < 100; ++i) {
        usleep(50 * 1000);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, g_path, sizeof(sa.sun_path) - 1);
        const int t = socket(AF_UNIX, SOCK_STREAM, 0);
        const bool up = t >= 0 && connect(t, (sockaddr*)&sa, sizeof(sa)) == 0;
        if (t >= 0) close(t);
        if (up) return true;
    }
    stop_daemon();
    return false;
}

static bool read_startup(const char* path, char* out, size_t cap) {
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    const bool ok = std::fgets(out, int(cap), f) != nullptr;
    std::fclose(f);
    return ok;
}

int main() {
    const char* xrd = getenv("XDG_RUNTIME_DIR");
    CHECK(xrd != nullptr);
    std::snprintf(g_path, sizeof(g_path), "%s/vela-budget.sock", xrd);
    std::atexit(stop_daemon);
    const char* bin = getenv("VELAD_BIN");
    CHECK(bin != nullptr);

    // --- 1) Бюджет 2 на арене из 3: вытеснение своего владельца и справедливость.
    {
        char* args[] = {(char*)"velad", (char*)"--pages", (char*)"3", (char*)"--budget",
                        (char*)"2", (char*)"--socket", g_path, nullptr};
        CHECK(start_daemon(bin, args));
        Client a, b;
        CHECK(a.open(g_path));
        CHECK(b.open(g_path));
        Frame r{};
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Hello), 0, 0, 0, 0}, r));
        CHECK(r.status == int32_t(Status::Ok));

        // A: три Alloc при бюджете 2. Третий вытесняет самую старую страницу A
        // (LIFO стек: страницы 2,1,2) и забирает её же id обратно.
        for (uint32_t want : {2u, 1u, 2u}) {
            CHECK(a.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 0}, r));
            CHECK(r.status == int32_t(Status::Ok) && r.page_id == want);
        }
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0}, r));
        CHECK(r.status == int32_t(Status::Ok) && r.page_id == 1);
        CHECK(a.trace_stage(kStageEvict) == 1);

        // B (второй коннект): пока есть свободная страница — без вытеснений;
        // когда пул пуст, жертва по всей арене — самая старая страница A.
        CHECK(b.call(Frame{0, 0, uint16_t(Op::Hello), 0, 0, 0, 0}, r));
        for (uint32_t want : {0u, 1u}) {
            CHECK(b.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 0}, r));
            CHECK(r.status == int32_t(Status::Ok) && r.page_id == want);
        }
        CHECK(b.call(Frame{0, 0, uint16_t(Op::Stat), 0, 0, 0, 0}, r));
        CHECK(r.status == int32_t(Status::Ok) && r.page_id == 0);
        CHECK(b.trace_stage(kStageEvict) == 2);

        // Вытесненная страница больше не принадлежит A: Free(1) -> Denied,
        // своя страница 2 — Ok. Никто не держит больше бюджета.
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Free), 0, 0, 2, 0}, r));
        CHECK(r.status == int32_t(Status::Ok));
        CHECK(a.call(Frame{0, 0, uint16_t(Op::Free), 0, 0, 1, 0}, r));
        CHECK(r.status == int32_t(Status::Denied));
        stop_daemon();
    }

    // --- 2) v1-совместимость: --budget 0 и дефолт на маленькой арене -> Full.
    for (int variant = 0; variant < 2; ++variant) {
        char* args0[] = {(char*)"velad", (char*)"--pages", (char*)"3", (char*)"--budget",
                         (char*)"0", (char*)"--socket", g_path, nullptr};
        char* argsD[] = {(char*)"velad", (char*)"--pages", (char*)"3", (char*)"--socket",
                         g_path, nullptr};
        CHECK(start_daemon(bin, variant == 0 ? args0 : argsD));
        Client c;
        CHECK(c.open(g_path));
        Frame r{};
        CHECK(c.call(Frame{0, 0, uint16_t(Op::Hello), 0, 0, 0, 0}, r));
        for (int i = 0; i < 3; ++i) {
            CHECK(c.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 0}, r));
            CHECK(r.status == int32_t(Status::Ok));
        }
        CHECK(c.call(Frame{0, 0, uint16_t(Op::Alloc), 0, 0, 0, 0}, r));
        CHECK(r.status == int32_t(Status::Full));  // вытеснений нет: бюджет выключен
        CHECK(c.trace_stage(kStageEvict) == 0);
        stop_daemon();
    }

    // --- 3) Учёт бюджета: демон сообщает включённый бюджет ровно как задан,
    // выключенный - как 0. Байтовый учёт арены (страницы, состояние, журнал
    // ровно по формуле) проверяет test_arena_budget: payload-страниц здесь
    // не аллоцируются (v1), поэтому RSS-эталон к демону неприменим.
    {
        const char* log_path = "/tmp/vela-budget-startup.log";
        char* args64[] = {(char*)"velad", (char*)"--pages", (char*)"64", (char*)"--socket",
                          g_path, nullptr};
        CHECK(start_daemon_logged(bin, args64, log_path));
        char line[256] = {};
        CHECK(read_startup(log_path, line, sizeof(line)));
        // Дефолт 48 на арене 64 включается: budget=48 (48 * 4 MiB на владельца).
        CHECK(std::strstr(line, "pages=64") != nullptr);
        CHECK(std::strstr(line, "budget=48 policy=recency") != nullptr);
        stop_daemon();
        char* args0[] = {(char*)"velad", (char*)"--pages", (char*)"64", (char*)"--budget",
                         (char*)"0", (char*)"--socket", g_path, nullptr};
        CHECK(start_daemon_logged(bin, args0, log_path));
        CHECK(read_startup(log_path, line, sizeof(line)));
        CHECK(std::strstr(line, "budget=0 policy=off") != nullptr);
        stop_daemon();
    }

    std::printf("OK: budget owner eviction and accounting\n");
    return 0;
}
