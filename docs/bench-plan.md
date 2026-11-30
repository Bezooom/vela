# Сравнение нагрузок: Bonsai+MTP против Inkling+DSpark

Цель: на одном стенде и одном наборе команд измерить, какая схема даёт больше токен/с и лучше ложится на арену Vela. Решение про Vela: decoding остаётся в движке, Vela отвечает за страницы и след; этот документ — вход в отдельный трек замеров, не срез 0–6.

## Факты из источников

| Факт | Источник |
| --- | --- |
| Bonsai 2.5 27B — 1.76 бит/вес, 5.93 ГБ, 262K контекст, гибридное внимание; обычный `PTQ1_0` требует PrismML-форка llama.cpp | [docs.prismml.com](https://docs.prismml.com/models/bonsai-2-5-27b) |
| Существуют отдельные GGUF с MTP-головой; заявленный прирост декодирования 1.5–1.8× на NVIDIA; запуск через `--spec-type draft-mtp --spec-draft-n-max 3` | [docs.prismml.com](https://docs.prismml.com/models/bonsai-2-5-27b), [карточка PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-gguf) |
| Официальный репозиторий `-mtp`PrismML отдаёт `Invalid username or password` через API — нужен доступ; публичное зеркало с тем же файлом есть у kelsey1337 | HF API, проверено 2026-11-27 |
| DFlash2 — отдельный обученный драфтер: локальные свёртки и candidate selector; в vLLM требует полной неквантованной lm_head верификатора | [vLLM speculators](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/), [NeMo](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/dflash-speculative-decoding) |
| llama.cpp умеет `draft-dflash2` только с подходящим чекпоинтом DFlash2; `draft-dspark` — с DSpark-чеком; `draft-mtp` — с MTP-головой в самой модели | [llama.cpp speculative.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) |
| Inkling 2 Mini — 26.4B, 24 слоя, middle 12 повторяются трижды, 128 экспертов на слой (8 активных), 1M контекст | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) |
| GSQ-RCO IQ3_S: 3.50 бит/вес, 11 425 259 648 байт, 99.2% среднего по задачам базовой модели — цифры авторов, не наши замеры | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) |
| Для Inkling есть готовый DSpark-драфтер Q8_0 (404 128 576 байт); минимальная версия llama.cpp — b12611 | HF API, [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) |

DFlash2 в первую матрицу не входит: для Bonsai нет совместимого чекпоинта, а квантованный `PTQ1_0` не даёт полной lm_head, которую требует путь vLLM. Утверждение о «приклеивании» DFlash2 к любому GGUF найдено только в [wiki](https://github.com/trail-b1az3r/HyperNix-pip/wiki/Dflash2) стороннего репозитория; это непроверенный источник, не доказательство совместимости.

## Матрица

Все прогоны на GPU1, один и тот же промпт, `-n 256`, `-fa on`, по 2 повтора. DSpark/MTP включаются только в своих строках.

| Строка | Движок | Модель | Спекуляция |
| --- | --- | --- | --- |
| B0 | PrismML `prism-b12232-f702476` | локальный `PTQ1_0` 5 993 834 848 B | нет |
| B1 | PrismML `prism-b12232-f702476` | `Uncensored-PTQ1_0-mtp` 6 232 818 944 B | `--spec-type draft-mtp`, max 3 |
| I0 | upstream `b12611` | GSQ-RCO `IQ3_S` 11 425 259 648 B | нет |
| I1 | upstream `b12611` | GSQ-RCO `IQ3_S` + `dspark-Q8_0` | `--spec-type draft-dspark`, max 3 |

B0 и B1 используют разные веса (обычные и uncensored), поэтому сравнение B0↔B1 показывает цену/выигрыш MTP на близкой, но не тождественной модели. Для строгого A/B нужен доступ к официальному `-mtp` репозиторию PrismML.

## Измерено 2026-11-27

| Строка | tok/s декодирования | tok/s prefill |
| --- | --- | --- |
| B0 Bonsai без MTP | 74,5 (2 повтора: 74,5 / 74,5) | 144,1 |
| B1 Bonsai + MTP | 85,6 (85,2 / 85,9) | 109,6 |
| I0 Inkling без DSpark | 78,5 (78,6 / 78,5) | 62,9 |
| I1 Inkling + DSpark, n=3 | 72,6 | ~50 |

Все строки при `temp 1.0`, `top-k 0`, `-n 256`, `--ignore-eos`, GPU1. При `temp 0`, `top-k 1`: B0 93,5, B1 129,8 tok/s. DSpark с черновиком на GPU (среднее `i1-ngld-1` 61,6 и `i1-ngld-2` 58,6) дал 60,1, с `n=8` — 54,5 tok/s. DSpark заработал только на llama.cpp b12810; на b12611 драфтер ISTA-DASLab не грузится из-за несовместимого формата `joint_proj`.

Итог: на этом стенде MTP у Bonsai даёт выигрыш, DSpark у Inkling — потерю. Оба профиля всё равно имеют смысл как нагрузки для арены: у них разная форма хранения драфтера и разные требования к памяти.

## Что считается результатом

- tok/s декодирования из лога `llama-cli`, по два повтора на строку.
- Длительность prefill отдельно, если движок её печатает.
- Отказ строки не заменяется оценкой: если бинарник или веса не запустились, в результат пишется причина.

## Что реализуем в Vela

Само спекулятивное декодирование — работа движка, не пейджера. В Vela относится:

1. Готовые скрипты загрузки и прогона (`bench/`), фиксация хэшей и результатов.
2. GGUF уже режется на страницы 4 МиБ (`read_gguf`). Мост `.strata` не писать, пока нет файла и раскладки. Вместо него демон открывает шард: [ADR-0009](adr/0009-shard-touch.md).
3. След `Alloc/Free/Read/H2D` открыт командой `vela trace`: один ответ, p95/p99 на клиенте. См. [ADR-0008](adr/0008-trace-payload.md).
