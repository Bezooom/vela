// Минимальный io_uring-читатель без liburing: только UAPI ядра и syscall.
// Контракт: docs/contract.md, «Диск». Один запрос в полёте, без malloc на пути.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vela {

class UringReader {
public:
    UringReader() = default;
    UringReader(const UringReader&) = delete;
    UringReader& operator=(const UringReader&) = delete;
    ~UringReader();

    // Один вызов на старте: создаёт кольцо на entries запросов и mmap-ит его.
    bool init(unsigned entries, char* err, size_t err_len);

    // Синхронная выдача IORING_OP_READ: submit + wait одного CQE.
    // buf должен быть выровнен на kAlign при O_DIRECT, как и для pread.
    bool read(int fd, void* buf, size_t len, uint64_t off, char* err, size_t err_len);

    // Асинхронная выдача без ожидания: true — запрос ушёл в кольцо.
    // Завершение забирает poll_read() в том же потоке.
    bool submit_read(int fd, void* buf, size_t len, uint64_t off, char* err, size_t err_len);

    // То же для записи: завершение также забирает poll_read().
    bool submit_write(int fd, const void* buf, size_t len, uint64_t off, char* err,
                      size_t err_len);

    // Неблокирующая проверка: 1 — готово (res в *result, 0 = ok), 0 — ещё нет,
    // -1 — ошибка кольца. Syscall не делает: читает CQ в общей памяти.
    int poll_read(int* result);

    bool busy() const { return in_flight_; }

    bool ready() const { return ring_fd_ >= 0; }

private:
    bool submit_op(uint8_t opcode, int fd, void* buf, size_t len, uint64_t off, char* err,
                   size_t err_len);

    int ring_fd_ = -1;
    void* sq_mem_ = nullptr;
    void* sqes_ = nullptr;        // отдельный mmap массива SQE, без liburing
    void* cq_mem_ = nullptr;  // при IORING_FEAT_SINGLE_MMAP совпадает с sq_mem_
    size_t sq_mem_size_ = 0;
    size_t cq_mem_size_ = 0;
    unsigned sq_entries_ = 0;
    unsigned sq_mask_ = 0;
    unsigned cq_mask_ = 0;
    unsigned sq_off_tail_ = 0;
    unsigned sq_off_array_ = 0;
    unsigned cq_off_head_ = 0;
    unsigned cq_off_tail_ = 0;
    unsigned cq_off_cqes_ = 0;
    uint64_t next_user_data_ = 1;
    bool in_flight_ = false;
};

}  // namespace vela
