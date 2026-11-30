// Хостовая сборка без CUDA: интерфейс есть, реализации нет.
// velad без --cuda работает как раньше; --cuda честно сообщает об отсутствии.
#include <vela/cuda_pool.hpp>

#include <cstdio>

namespace vela {

bool cuda_pools_init(CudaPool pools[2], bool, char* err, size_t err_len) {
    pools[0] = CudaPool{};
    pools[1] = CudaPool{};
    if (err != nullptr && err_len != 0) {
        std::snprintf(err, err_len, "daemon built without CUDA: rebuild with -DVELA_CUDA=ON");
    }
    return false;
}

void cuda_pools_free(CudaPool pools[2]) {
    (void)pools;
}

void* cuda_host_slot(uint32_t slot) {
    (void)slot;
    return nullptr;
}

bool cuda_h2d(uint32_t host_slot, uint64_t dev_addr) {
    (void)host_slot;
    (void)dev_addr;
    return false;
}

bool cuda_h2d_async(uint32_t host_slot, uint64_t dev_addr) {
    (void)host_slot;
    (void)dev_addr;
    return false;
}

bool cuda_h2d_wait(uint32_t host_slot) {
    return host_slot < kH2dHostSlots;
}

bool cuda_h2d_pending(uint32_t) {
    return false;
}

bool cuda_d2h(uint64_t, void*) { return false; }

bool cuda_sum_init() { return false; }

bool cuda_page_sum(uint64_t, uint64_t*) {
    return false;
}

}  // namespace vela
