// Свой io_uring на системных вызовах: без liburing и без внешних рантаймов.
#include <vela/uring.hpp>

#include <linux/io_uring.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>

namespace vela {
namespace {

void seterr(char* err, size_t len, const char* msg) {
    if (err != nullptr && len != 0) std::snprintf(err, len, "%s", msg);
}

}  // namespace

UringReader::~UringReader() {
    if (cq_mem_ != nullptr && cq_mem_ != sq_mem_) ::munmap(cq_mem_, cq_mem_size_);
    if (sqes_ != nullptr) {
        ::munmap(sqes_, size_t(sq_entries_) * sizeof(io_uring_sqe));
    }
    if (sq_mem_ != nullptr) ::munmap(sq_mem_, sq_mem_size_);
    if (ring_fd_ >= 0) ::close(ring_fd_);
}

bool UringReader::init(unsigned entries, char* err, size_t err_len) {
    struct io_uring_params p{};
    const int fd = int(::syscall(__NR_io_uring_setup, entries, &p));
    if (fd < 0) {
        seterr(err, err_len, "io_uring_setup: errno");
        return false;
    }
    ring_fd_ = fd;
    sq_entries_ = p.sq_entries;
    sq_mask_ = p.sq_entries - 1;
    cq_mask_ = p.cq_entries - 1;
    sq_off_tail_ = p.sq_off.tail;
    sq_off_array_ = p.sq_off.array;
    cq_off_head_ = p.cq_off.head;
    cq_off_tail_ = p.cq_off.tail;
    cq_off_cqes_ = p.cq_off.cqes;

    const size_t sq_size = size_t(p.sq_off.array) + size_t(p.sq_entries) * sizeof(uint32_t);
    const size_t cq_size = size_t(p.cq_off.cqes) + size_t(p.cq_entries) * sizeof(io_uring_cqe);
    if ((p.features & IORING_FEAT_SINGLE_MMAP) != 0) {
        const size_t both = sq_size > cq_size ? sq_size : cq_size;
        void* m = ::mmap(nullptr, both, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd_, IORING_OFF_SQ_RING);
        if (m == MAP_FAILED) {
            seterr(err, err_len, "mmap SQ/CQ failed");
            return false;
        }
        sq_mem_ = cq_mem_ = m;
        sq_mem_size_ = cq_mem_size_ = both;
    } else {
        void* s = ::mmap(nullptr, sq_size, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd_, IORING_OFF_SQ_RING);
        if (s == MAP_FAILED) {
            seterr(err, err_len, "mmap SQ failed");
            return false;
        }
        void* c = ::mmap(nullptr, cq_size, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd_, IORING_OFF_CQ_RING);
        if (c == MAP_FAILED) {
            ::munmap(s, sq_size);
            seterr(err, err_len, "mmap CQ failed");
            return false;
        }
        sq_mem_ = s;
        cq_mem_ = c;
        sq_mem_size_ = sq_size;
        cq_mem_size_ = cq_size;
    }
    void* q = ::mmap(nullptr, size_t(sq_entries_) * sizeof(io_uring_sqe), PROT_READ | PROT_WRITE,
                     MAP_SHARED, ring_fd_, IORING_OFF_SQES);
    if (q == MAP_FAILED) {
        seterr(err, err_len, "mmap SQE failed");
        return false;
    }
    sqes_ = q;
    return true;
}

bool UringReader::read(int fd, void* buf, size_t len, uint64_t off, char* err, size_t err_len) {
    if (ring_fd_ < 0 || buf == nullptr || len == 0) {
        seterr(err, err_len, "uring not ready");
        return false;
    }
    auto* tailp = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uint8_t*>(sq_mem_) + sq_off_tail_);
    auto* array = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sq_mem_) + sq_off_array_);
    auto* sqes = reinterpret_cast<io_uring_sqe*>(sqes_);

    const uint32_t tail = tailp->load(std::memory_order_relaxed);
    const uint32_t index = tail & sq_mask_;
    io_uring_sqe& sqe = sqes[index];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_READ;
    sqe.flags = 0;
    sqe.fd = fd;
    sqe.off = off;
    sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(buf));
    sqe.len = uint32_t(len);
    sqe.user_data = next_user_data_++;
    array[index] = index;
    tailp->store(tail + 1, std::memory_order_release);

    const int submitted = int(::syscall(__NR_io_uring_enter, ring_fd_, 1u, 1u,
                                       IORING_ENTER_GETEVENTS, nullptr, 0));
    if (submitted < 0) {
        seterr(err, err_len, "io_uring_enter failed");
        return false;
    }
    auto* chead = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uint8_t*>(cq_mem_) + cq_off_head_);
    auto* ctail = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uint8_t*>(cq_mem_) + cq_off_tail_);
    auto* cqes = reinterpret_cast<io_uring_cqe*>(static_cast<uint8_t*>(cq_mem_) + cq_off_cqes_);
    uint32_t head = chead->load(std::memory_order_relaxed);
    for (unsigned spin = 0; head == ctail->load(std::memory_order_acquire) && spin < 1000; ++spin) {
        sched_yield();
        head = chead->load(std::memory_order_relaxed);
    }
    if (head == ctail->load(std::memory_order_acquire)) {
        seterr(err, err_len, "no CQE");
        return false;
    }
    const io_uring_cqe& cqe = cqes[head & cq_mask_];
    const int res = cqe.res;
    chead->store(head + 1, std::memory_order_release);
    if (res < 0) {
        seterr(err, err_len, std::strerror(-res));
        return false;
    }
    if (size_t(res) != len) {
        seterr(err, err_len, "short io_uring read");
        return false;
    }
    return true;
}

bool UringReader::submit_op(uint8_t opcode, int fd, void* buf, size_t len, uint64_t off,
                            char* err, size_t err_len) {
    if (ring_fd_ < 0 || in_flight_) {
        seterr(err, err_len, "ring busy");
        return false;
    }
    auto* tailp = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uint8_t*>(sq_mem_) + sq_off_tail_);
    auto* array = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sq_mem_) + sq_off_array_);
    auto* sqes = reinterpret_cast<io_uring_sqe*>(sqes_);

    const uint32_t tail = tailp->load(std::memory_order_relaxed);
    const uint32_t index = tail & sq_mask_;
    io_uring_sqe& sqe = sqes[index];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = opcode;
    sqe.flags = 0;
    sqe.fd = fd;
    sqe.off = off;
    sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(buf));
    sqe.len = uint32_t(len);
    sqe.user_data = next_user_data_++;
    array[index] = index;
    tailp->store(tail + 1, std::memory_order_release);

    // Без IORING_ENTER_GETEVENTS: только выдача, ожидания нет.
    const int submitted = int(::syscall(__NR_io_uring_enter, ring_fd_, 1u, 0u, 0u, nullptr, 0));
    if (submitted < 0) {
        seterr(err, err_len, "io_uring_enter submit failed");
        return false;
    }
    in_flight_ = true;
    return true;
}

bool UringReader::submit_read(int fd, void* buf, size_t len, uint64_t off, char* err,
                              size_t err_len) {
    return submit_op(IORING_OP_READ, fd, buf, len, off, err, err_len);
}

bool UringReader::submit_write(int fd, const void* buf, size_t len, uint64_t off, char* err,
                               size_t err_len) {
    return submit_op(IORING_OP_WRITE, fd, const_cast<void*>(buf), len, off, err, err_len);
}

int UringReader::poll_read(int* result) {
    if (ring_fd_ < 0) return -1;
    auto* chead = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uint8_t*>(cq_mem_) + cq_off_head_);
    auto* ctail = reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uint8_t*>(cq_mem_) + cq_off_tail_);
    auto* cqes = reinterpret_cast<io_uring_cqe*>(static_cast<uint8_t*>(cq_mem_) + cq_off_cqes_);
    const uint32_t head = chead->load(std::memory_order_relaxed);
    if (head == ctail->load(std::memory_order_acquire)) return 0;
    const io_uring_cqe& cqe = cqes[head & cq_mask_];
    if (result != nullptr) *result = cqe.res;
    chead->store(head + 1, std::memory_order_release);
    in_flight_ = false;
    return 1;
}

}  // namespace vela
