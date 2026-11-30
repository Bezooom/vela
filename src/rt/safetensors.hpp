// Свой ридер safetensors: mmap + шапка JSON + проверка смещений.
// Не грузит тензоры целиком и не копирует данные: отдаёт указатель по (tensor, offset).
#pragma once

#include <rt/json.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vela::rt {

enum class DType : uint8_t {
    Unknown,
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8_E4M3,
    F8_E5M2,
};

const char* dtype_name(DType t);
DType dtype_from(std::string_view name);
// Байт на элемент, 0 для Unknown.
uint32_t dtype_bytes(DType t);

struct TensorInfo {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;  // от начала области данных
    uint64_t end = 0;
    uint64_t nbytes() const { return end - begin; }
    // Число элементов по shape; 1 для скаляра.
    uint64_t count() const;
};

struct SafeTensors {
    int fd = -1;
    const uint8_t* base = nullptr;
    uint64_t file_size = 0;
    uint64_t header_bytes = 0;
    uint64_t data_bytes = 0;
    std::vector<TensorInfo> tensors;

    bool open(const char* path, std::string& err);
    void close();
    const TensorInfo* find(std::string_view name) const;
    // Указатель на начало тензора; nullptr, если файл закрыт.
    const uint8_t* data(const TensorInfo& t) const;
};

}  // namespace vela::rt
