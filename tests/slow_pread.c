// LD_PRELOAD-заглушка для теста R6: каждое pread спит 100 мс.
// Нужна, чтобы отличать «чтение шло в потоке демона» от «чтение шло кольцом».
#define _GNU_SOURCE
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

static ssize_t (*real_pread)(int, void*, size_t, off_t);

static void slow_down(void) {
    struct timespec ts = {0, 100 * 1000 * 1000};
    nanosleep(&ts, nullptr);
}

ssize_t pread(int fd, void* buf, size_t n, off_t off) {
    if (real_pread == nullptr) real_pread = dlsym(RTLD_NEXT, "pread");
    slow_down();
    return real_pread(fd, buf, n, off);
}

ssize_t pread64(int fd, void* buf, size_t n, off64_t off) {
    if (real_pread == nullptr) real_pread = dlsym(RTLD_NEXT, "pread64");
    slow_down();
    return real_pread(fd, buf, n, off);
}
