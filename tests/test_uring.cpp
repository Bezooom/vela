// Свой io_uring без liburing: чтение страницы 4 МиБ с O_DIRECT и сверка байт.
#include <vela/pager.hpp>
#include <vela/uring.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vela;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                   \
        }                                                               \
    } while (0)

int main() {
    const char* path = "/home/bezoom/storage/vela/vela_uring_test.raw";
    const size_t total = size_t(4) * kPageBytes;
    std::vector<uint8_t> expect(total);
    for (size_t i = 0; i < total; ++i) expect[i] = uint8_t((i * 37u + 11u) & 0xffu);
    int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    CHECK(fd >= 0);
    CHECK(::write(fd, expect.data(), total) == ssize_t(total));
    ::close(fd);

    void* buf = nullptr;
    CHECK(::posix_memalign(&buf, kAlign, kPageBytes) == 0);
    fd = ::open(path, O_RDONLY | O_DIRECT);
    CHECK(fd >= 0);

    char err[256] = {};
    UringReader u;
    CHECK(u.init(4, err, sizeof(err)));
    CHECK(u.ready());
    CHECK(u.read(fd, buf, kPageBytes, 2ull * kPageBytes, err, sizeof(err)));
    CHECK(std::memcmp(buf, expect.data() + 2 * kPageBytes, kPageBytes) == 0);

    // Короткое чтение за концом файла не должно считаться успехом.
    const bool short_read = u.read(fd, buf, kPageBytes, 8ull * kPageBytes, err, sizeof(err));
    CHECK(!short_read);

    ::close(fd);
    ::free(buf);
    ::unlink(path);
    std::printf("OK: uring slice 14, own syscalls, no liburing\n");
    return 0;
}
