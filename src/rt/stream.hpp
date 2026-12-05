// Единый поток рантайма: все ядра и копии идут в него, чтобы шаг можно было
// захватить в CUDA graph. По умолчанию - legacy default stream (тесты и CLI без графа).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace vela::rt {

inline cudaStream_t& stream_slot() {
    static cudaStream_t s = nullptr;
    return s;
}

inline cudaStream_t rt_stream() { return stream_slot(); }

inline void rt_set_stream(cudaStream_t s) { stream_slot() = s; }

inline bool rt_copy_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind) {
    return cudaMemcpyAsync(dst, src, bytes, kind, stream_slot()) == cudaSuccess;
}

}  // namespace vela::rt
