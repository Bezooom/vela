// Старт CUDA для демона. Интерфейс без CUDA-заголовков: main.cpp остаётся C++.
// Контракт: docs/contract.md, «Старт CUDA». Реализация: cuda_pool.cu (nvcc).
#pragma once

#include <cstddef>
#include <cstdint>

namespace vela {

// Заглушки бюджета, не замер. GPU1 — резидент Bonsai, GPU0 — арена.
inline constexpr uint32_t kGpu0BudgetPages = 8192;  // 32 GiB
inline constexpr uint32_t kGpu1BudgetPages = 2048;  // 8 GiB

// Арена-кэш шарда: три host-слота, два GPU-слота из хвоста пула GPU0.
// Host-слот i пишется в GPU-слот i % kH2dGpuSlots.
inline constexpr uint32_t kH2dHostSlots = 3;
inline constexpr uint32_t kH2dGpuSlots = 2;

struct CudaPool {
    int device = -1;
    uint32_t pages = 0;
    void* base = nullptr;       // одно cudaMalloc на карту, слот id = base + id * kPageBytes
    uint64_t free_bytes = 0;    // free после прогрева primary context
    uint64_t total_bytes = 0;
};

// Один вызов до старта потоков. Заполняет pools[0] и pools[1].
// Предупреждение по умолчанию, отказ только при strict. err — буфер вызывающего.
bool cuda_pools_init(CudaPool pools[2], bool strict, char* err, size_t err_len);

// Освобождает обе карты. Идемпотентно.
void cuda_pools_free(CudaPool pools[2]);

// Два GPU-слота позволяют асинхронную выдачу: пока идёт копия слота 0, диск
// читает слот 1. Событие завершения привязано к host-слоту-источнику.
void* cuda_host_slot(uint32_t slot);

// Асинхронная выдача 4 МиБ host->GPU0 без ожидания завершения.
bool cuda_h2d_async(uint32_t host_slot, uint64_t dev_addr);

// Ждёт завершения предыдущей копии из host-слота. true, если ждать нечего
// или копия завершилась. Перед повторным pread в этот слот — обязательно.
bool cuda_h2d_wait(uint32_t host_slot);

// true, если копия из host-слота ещё в полёте (event не готов). Для проб.
bool cuda_h2d_pending(uint32_t host_slot);

// Синхронная обёртка: выдача + ожидание. Оставлена для проб и совместимости.
bool cuda_h2d(uint32_t host_slot, uint64_t dev_addr);

// Читает 4 МиБ с адреса страницы в host_ptr. Не читает host-источник копии.
bool cuda_d2h(uint64_t dev_addr, void* host_ptr);

// Скаляр суммы на GPU0: один cudaMalloc на старте пула. Идемпотентно.
bool cuda_sum_init();

// Сумма всех u32 страницы считается ядром на месте; в хост едет только u64.
bool cuda_page_sum(uint64_t dev_addr, uint64_t* out);

}  // namespace vela
