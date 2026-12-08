# Стенд

Замеры 2026-11-26 на этой машине. Числа моделей из переписки здесь не повторяются как факты.

| Проверка | Вердикт | Факт |
| --- | --- | --- |
| Плата | PASS | ASUS X99-E WS/USB 3.1, BIOS 4001 |
| GPU | PASS | 2× RTX 3090, 24576 МиБ, sm_86, драйвер 595.112.07 (2026-12-05; установка CUDA его не меняла) |
| CPU | PASS как стенд, не как в переписке | Xeon E5-2696 v4, 22 ядра / 44 потока, 1 NUMA. В переписке был E5-2699 v3 |
| RAM | PARTIAL | MemTotal 125.7 ГиБ. ECC без root не прочитан |
| OS | PASS как стенд | Ubuntu 26.04.1, ядро 7.0.0-44. В переписке была 24.04 |
| GPU0 линк | PASS | Корень `00:03.0` gen3 x16, мост `04:10.0` max x16. Под копированием gen3 x16 |
| GPU1 линк | ограничение | Корень `00:02.0` gen3 x16, мост `08:11.0` max x8. Под H2D/D2H gen3 x8 |
| NVMe | PASS | Gigabyte 954 ГБ на `02:00.0`, gen3 x4, порт `00:01.1`. Toshiba 477 ГБ на `09:00.0`, gen3 x4, тот же PLX, что GPU1 |
| P2P | нет | `nvidia-smi topo`: PHB. NVLink нет |
| CUDA | PASS | 2026-12-05: пакет `nvidia-cuda-toolkit` 12.4.131, `/usr/bin/nvcc` 12.4; `ctest` в `build-cuda` 43/43. `/usr/local/cuda` нет; 13.0 пробник не собирал |
| GGUF K-quant деквант (Q4_K/Q6_K) | PASS | 2026-12-08: `ctest -R rt_dequant_q4k` с `VELA_GGUF_GOLDEN`: rel maxdiff 0 / 0 против пакета `gguf` на реальных тензорах `blk.0.attn_k.weight` / `blk.0.attn_v.weight` Qwen3-4B-Instruct-2507; синтетический Q4_K maxdiff 0; host ctest 27/27 |
| Санитайзеры | PASS | 2026-11-27: ASan+UBSan – pager, gguf, arena, socket, touch, все rc=0; TSan socket – 0 предупреждений после замены `g_conns` на `std::atomic<int>`. До правки TSan находил гонку между socket_loop и daemon_loop |
| io_uring | PASS, свой бэкенд | `CONFIG_IO_URING=y`, `io_uring_disabled=0`, `liburing.h` нет; свой `uring.cpp` на `io_uring_setup`/`mmap`/`io_uring_enter` читает 4 МиБ с O_DIRECT и работает в `velad --shard --uring`. Чужая библиотека не нужна |
| cudaMallocHost | PASS | При `ulimit -l` = 8192 КБ: 64 МиБ, 8 ГиБ и 32 ГиБ, `err=0`. Memlock пейджер не блокирует |
| Пропускная способность | PASS, замер | 2026-11-27: `cudaMemcpyAsync` 256 МиБ × 6, pinned host, stream на той же карте – GPU0 H2D 12.00 ГБ/с, D2H 11.98 ГБ/с; GPU1 H2D 6.50, D2H 6.50 ГБ/с. Потолки линка: x8 около 7.9 ГБ/с, x16 около 15.8 ГБ/с; замер ниже потолка, но сохраняет отношение примерно 2:1. Измерено ad-hoc пробой на `/usr/bin/nvcc` 12.4, файлы удалены |
| O_DIRECT | PASS на 512 и 4096 | ext4 Gigabyte: `pread` 512/512, 4096/4096 и 512 со смещения 512, все `ok`. `STATX_DIOALIGN` в маске нет (`0x17ff`), ноль в полях это «ФС не ответила», не «ограничений нет». Logical block обоих NVMe = 512, `stx_blksize` = 4096. Fallback контракта 4096 |
| /run | root | `drwxr-xr-x root root`. Пользовательский runtime: `/run/user/1000`, режим `0700` |
| VRAM карт | 24 ГиБ, Strata нет | 2026-11-27 после остановки Strata пользователем: GPU0 занято 1339 МиБ / свободно 22785, GPU1 15 / 24112, всего по 24576. `strata` в compute-apps нет. На GPU0 мелочь рабочего стола (ptyxis, OpenBot, nautilus, telegram, yandex). |
| Размеры весов (HF API) | Bonsai и GPTQ локально, MAGI вне проекта | 2026-11-27: Nemotron BF16 124 ГиБ и NVFP4 22.7 ГиБ – справка HF, не качаем. MAGI-2-preview 285.7 ГиБ – факт HF, не цель. `hf` CLI сломан, `curl -C -` работает |
| Nemotron W5W4 GPTQ локально | PASS | 2026-11-27: `/home/bezoom/storage/vela/models/nemotron_labs_image_30b_a3b_w5w4_gptq_24gb.safetensors` ровно 24 589 186 044 байт, sha256 `cf2ab0396033f444c306c6c15d0b3513767b1b5cf01e8b5e7664c2178441a5b1` = HF tree. Качка рвалась (curl 92, 56, 28, 6), докачана `--http1.1` + `-C -` |
| Nemotron упаковка | PARTIAL | 2026-11-27: заголовок safetensors 76752 байт, 655 тензоров, формат `yebisu_mixed_convrot`, не канонический GPTQ `qweight`. F32-кодбук `[196560, 24]`, коды U8/I8, w4/w4, w5/w4, w5/w5 по слоям, shared experts int8 group 64, BF16 lm_head. Marlin напрямую не прочитает, нужен конвертер |
| Bonsai PTQ1_0 локально | PASS | 2026-11-27: `/home/bezoom/storage/vela/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` ровно 5 993 834 848 байт, sha256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` = `lfs.oid` из HF tree |

| Подсказка `Hint` | PASS, замер | 2026-11-27, `hint_latency` с LD_PRELOAD (каждое `pread` демона спит 100 мс): ответ `Hint` 0.2 мс, следующий `Alloc` 0.2 мс, `Fill` по подсказке 2.9 мс, промах 101.2 мс. Чтение подсказки идёт своим io_uring, поток демона диск не ждёт |
| Сумма страницы на GPU | PASS, замер | `page_sum` на GPU0: ядро по 1 048 576 u32, скаляр выделен один раз, повторный вызов даёт то же значение; `Sum` по сокету на странице из `0xA1` дал `0xA1A1A1A1 × 1M` |
| Резидентная GPU-сессия | PASS, замер | 2026-12-05: `velart_gpu generate` на Bonsai (64 слоя): веса в VRAM 1,3 с, TTFT 80,8 мс на префикс 4 токена, decode 48,9 tok/s (19,2 мс/токен), шаг в CUDA graph; top-1 prefill и decode-шага совпал с host `logits`; `ctest rt_session_gpu`, CUDA 43/43. Первая итерация была 22,6 tok/s / 171 мс; host-forward около 40 с на токен |
| Вытеснение GPU-арены | PASS, замер | 2026-12-08, GPU1, Bonsai, слои 0..15, ctx=16: `--arena-mib 32` (8 страниц при demand 16) ушёл в `arena mode=streaming`, `arena_faults=64`, `arena_evicts=56`; top-1 на 4 токенах совпал с `--arena` один в один. Decode 37,8 против 183,4 tok/s на 16 слоях: цена подъёма run 8 МиБ на слой, на GPU1 6,5 ГБ/с это около 20 мс на токен (расчёт, не отдельный замер), плюс пропуск CUDA graph в streaming. `rt_gpu_arena`: узор в 2 страницы пережил два вытеснения байт-в-байт. `rt_session_gpu` 160,6 с, проходит |
| Батчевый decode | PASS, замер | 2026-12-08, GPU1, Bonsai, 64 слоя, ctx=24, 15 decode-шагов: одиночный прогон 55,3 tok/s (18,1 мс/шаг); B=2 – 97,0 tok/s агрегатно (1,75×, 20,7 мс/шаг, latency 1,14×); B=4 – 161,2 (2,91×, 24,8 мс, 1,37×); B=8 – 228,7 (4,14×, 34,9 мс, 1,93×). Парный прогон той же сессии до правки: single 18,5 мс, B=8 37,9 мс (211,5 tok/s). Шаг GDN – обновление и выход одним столбцовым проходом, раскладка состояния [i][j] та же: 0,094 против 0,158 мс/запуск (hv=48, hk=16, s=128, B=8), токены бит-в-бит. Проекции – GEMM N=1/2/4/8; N=8 – 2 строки x 4 токена на поток с шарингом декода через `__shfl_xor_sync(...,4)`, 0,089 против 0,108 мс на FFN, бит-в-бит. `rt_matvec_chunk_gpu` держит совпадение бакетов 1/2/4/8 со split4. TTFT B=8 438 мс: prefill последовательностей идёт друг за другом, батчевого prefill нет. Latency ≤2× взята на B=2, B=4 и B=8 (1,93×) |
| bf16-состояние GDN | отклонено, замер | 2026-12-08, GPU1, Bonsai: замер скорости на 64 слоях, ctx=24, 15 шагов, состояние GDN в bf16 при fp32-аккумуляции, история свёртки f32. B=8 – 217,6 против 202,1 tok/s (36,8 против 39,6 мс/шаг, −7,1%); одиночный на 16 слоях 187,3 против 182,4. Quality gate на 24 токенах, слои 0..15, провален: `5,6,7,8` разошёлся на 4-м токене (`2957` → `82`), `1,2,3,4` – на 11-м (`1873` → `11`); `rt_session_gpu` на 9 токенах проходит. Код откатан, f32-бинарь воспроизводит эталон |

Оба NVMe на корневых портах CPU, не за PCH. Потолок стриминга не DMI.

После освобождения RAM `MemAvailable` 110 785 448 КиБ (~105.6 ГиБ) на 2026-11-27. Раньше было 38 ГиБ, и 32 ГиБ pinned тогда не стоило пробовать.
