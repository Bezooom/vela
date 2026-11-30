// Клиент сокета v1. Без CUDA и без аллокаций на пути кадра, кроме запуска.
// Контракт: docs/contract.md.
#pragma once

#include <vela/pager.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace vela {

inline const char* status_name(Status s) {
    switch (s) {
    case Status::Ok: return "Ok";
    case Status::Full: return "Full";
    case Status::BadId: return "BadId";
    case Status::BadOp: return "BadOp";
    case Status::Denied: return "Denied";
    case Status::Busy: return "Busy";
    }
    return "Unknown";
}

inline const char* device_name(Device d) {
    switch (d) {
    case Device::Host: return "host";
    case Device::Gpu0: return "gpu0";
    case Device::Gpu1: return "gpu1";
    }
    return "bad";
}

inline const char* default_socket(char* buf, size_t n) {
    const char* xrd = std::getenv("XDG_RUNTIME_DIR");
    if (xrd == nullptr || std::snprintf(buf, n, "%s/vela/vela.sock", xrd) >= int(n)) return nullptr;
    return buf;
}

inline int connect_daemon(const char* path, std::string& err) {
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        err = "socket";
        return -1;
    }
    struct sockaddr_un sa{};
    sa.sun_family = AF_UNIX;
    if (std::strlen(path) >= sizeof(sa.sun_path)) {
        err = "socket path too long";
        close(fd);
        return -1;
    }
    std::strncpy(sa.sun_path, path, sizeof(sa.sun_path) - 1);
    if (connect(fd, (sockaddr*)&sa, sizeof(sa)) != 0) {
        err = std::strerror(errno);
        close(fd);
        return -1;
    }
    return fd;
}

inline bool read_exact(int fd, void* dst, size_t n, std::string& err) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t have = 0;
    while (have < n) {
        const ssize_t r = read(fd, p + have, n - have);
        if (r > 0) {
            have += size_t(r);
            continue;
        }
        if (r < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        err = r == 0 ? "eof" : std::strerror(errno);
        return false;
    }
    return true;
}

// Один запрос — один ответ ровно 24 байта. Кадры не копируются лишний раз.
inline bool exchange(int fd, Frame req, Frame& resp, std::string& err) {
    req.status = 0;  // поле ответа; page_id и device — полезная нагрузка запроса
    const auto* p = reinterpret_cast<const uint8_t*>(&req);
    size_t sent = 0;
    while (sent < sizeof(Frame)) {
        const ssize_t w = write(fd, p + sent, sizeof(Frame) - sent);
        if (w > 0) {
            sent += size_t(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        err = "write: " + std::string(std::strerror(errno));
        return false;
    }
    if (!read_exact(fd, &resp, sizeof(Frame), err)) return false;
    if (resp.magic != kMagic || resp.version != kVersion) {
        err = "bad reply frame";
        return false;
    }
    return true;
}

inline Frame request(Op op, uint32_t page_id = 0, Device device = Device::Host) {
    Frame f{};
    f.magic = kMagic;
    f.version = kVersion;
    f.op = uint16_t(op);
    f.payload_len = 0;
    f.page_id = page_id;
    f.device = uint8_t(device);
    return f;
}

}  // namespace vela
