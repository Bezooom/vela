// Срез 8: velad --shard, промах пишет Read, повтор не читает диск снова.
#include <vela/shard.hpp>

#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>

#include <csignal>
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

static bool run_cli(const char* bin, char* const* args, std::string& out, int& status) {
    int fds[2];
    if (pipe(fds) != 0) return false;
    const pid_t p = fork();
    if (p < 0) return false;
    if (p == 0) {
        dup2(fds[1], STDOUT_FILENO);
        close(fds[0]);
        close(fds[1]);
        execv(bin, args);
        _exit(127);
    }
    close(fds[1]);
    char buf[512];
    ssize_t n = 0;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) out.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int st = 0;
    if (waitpid(p, &st, 0) < 0) return false;
    status = st;
    return true;
}

int main() {
    const char* velad = std::getenv("VELAD_BIN");
    const char* vela = std::getenv("VELA_BIN");
    const char* xrd = std::getenv("XDG_RUNTIME_DIR");
    CHECK(velad && vela && xrd);

    char dir[512];
    std::snprintf(dir, sizeof(dir), "%s/vela-touch-%d", xrd, getpid());
    CHECK(mkdir(dir, 0700) == 0);
    char src[512], shard[512], sock[512];
    std::snprintf(src, sizeof(src), "%s/src.bin", dir);
    std::snprintf(shard, sizeof(shard), "%s/t.shard", dir);
    std::snprintf(sock, sizeof(sock), "%s/vela.sock", dir);

    FILE* f = std::fopen(src, "wb");
    CHECK(f);
    std::string page(kPageBytes, '\x5a');
    CHECK(std::fwrite(page.data(), 1, kPageBytes, f) == kPageBytes);
    page.assign(kPageBytes, '\xa5');
    CHECK(std::fwrite(page.data(), 1, kPageBytes, f) == kPageBytes);
    std::fclose(f);

    uint8_t sha[32] = {};
    std::string err;
    CHECK(pack_shard(src, shard, 2, 2ull * kPageBytes, sha, "touch-test", err));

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

    bool up = false;
    for (int i = 0; i < 400 && !up; ++i) {
        usleep(50 * 1000);
        const int t = socket(AF_UNIX, SOCK_STREAM, 0);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, sock, sizeof(sa.sun_path) - 1);
        up = t >= 0 && connect(t, (sockaddr*)&sa, sizeof(sa)) == 0;
        if (t >= 0) close(t);
    }
    CHECK(up);

    char* fill_args[] = {const_cast<char*>(vela), const_cast<char*>("--socket"), sock,
                         const_cast<char*>("alloc"), const_cast<char*>("gpu0"),
                         const_cast<char*>("fill"), const_cast<char*>("3"),
                         const_cast<char*>("0"),
                         const_cast<char*>("fill"), const_cast<char*>("3"),
                         const_cast<char*>("0"), const_cast<char*>("trace"), nullptr};
    std::string out;
    int st = 0;
    CHECK(run_cli(vela, fill_args, out, st));
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    CHECK(out.find("alloc Ok page=3 ") == 0);
    CHECK(out.find("fill Ok page=3\n") != std::string::npos);
    CHECK(out.find("reads=1 evicts=") != std::string::npos);

    char* bad_args[] = {const_cast<char*>(vela), const_cast<char*>("--socket"), sock,
                        const_cast<char*>("alloc"), const_cast<char*>("gpu0"),
                        const_cast<char*>("fill"), const_cast<char*>("3"),
                        const_cast<char*>("9"), nullptr};
    out.clear();
    CHECK(run_cli(vela, bad_args, out, st));
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 1);
    CHECK(out.find("fill BadId page=3\n") != std::string::npos);

    kill(g_kid, SIGTERM);
    waitpid(g_kid, nullptr, 0);
    g_kid = -1;

    char sock_none[512];
    std::snprintf(sock_none, sizeof(sock_none), "%s/none.sock", dir);
    const pid_t bare = fork();
    CHECK(bare >= 0);
    g_kid = bare;
    if (bare == 0) {
        execl(velad, "velad", "--pages", "4", "--socket", sock_none, (char*)nullptr);
        _exit(127);
    }
    up = false;
    for (int i = 0; i < 400 && !up; ++i) {
        usleep(50 * 1000);
        const int t = socket(AF_UNIX, SOCK_STREAM, 0);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, sock_none, sizeof(sa.sun_path) - 1);
        up = t >= 0 && connect(t, (sockaddr*)&sa, sizeof(sa)) == 0;
        if (t >= 0) close(t);
    }
    CHECK(up);
    char* none_args[] = {const_cast<char*>(vela), const_cast<char*>("--socket"), sock_none,
                         const_cast<char*>("fill"), const_cast<char*>("0"),
                         const_cast<char*>("0"), nullptr};
    out.clear();
    CHECK(run_cli(vela, none_args, out, st));
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 1);
    CHECK(out == "fill BadOp page=0\n");
    kill(g_kid, SIGTERM);
    waitpid(g_kid, nullptr, 0);
    g_kid = -1;

    const int tfd = open(shard, O_RDWR);
    CHECK(tfd >= 0);
    CHECK(ftruncate(tfd, kShardHeaderBytes) == 0);
    close(tfd);
    char sock_short[512];
    std::snprintf(sock_short, sizeof(sock_short), "%s/short.sock", dir);
    const pid_t short_kid = fork();
    CHECK(short_kid >= 0);
    g_kid = short_kid;
    if (short_kid == 0) {
        execl(velad, "velad", "--pages", "4", "--socket", sock_short, "--shard", shard, (char*)nullptr);
        _exit(127);
    }
    up = false;
    for (int i = 0; i < 400 && !up; ++i) {
        usleep(50 * 1000);
        const int t = socket(AF_UNIX, SOCK_STREAM, 0);
        struct sockaddr_un sa{};
        sa.sun_family = AF_UNIX;
        std::strncpy(sa.sun_path, sock_short, sizeof(sa.sun_path) - 1);
        up = t >= 0 && connect(t, (sockaddr*)&sa, sizeof(sa)) == 0;
        if (t >= 0) close(t);
    }
    CHECK(up);
    char* short_args[] = {const_cast<char*>(vela), const_cast<char*>("--socket"), sock_short,
                          const_cast<char*>("alloc"), const_cast<char*>("gpu0"),
                          const_cast<char*>("fill"), const_cast<char*>("3"),
                          const_cast<char*>("0"), nullptr};
    out.clear();
    CHECK(run_cli(vela, short_args, out, st));
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 1);
    CHECK(out.find("fill BadOp page=3\n") != std::string::npos);

    kill(g_kid, SIGTERM);
    waitpid(g_kid, nullptr, 0);
    g_kid = -1;
    std::printf("OK: shard touch reads=1\n");
    return 0;
}
