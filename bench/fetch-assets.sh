#!/usr/bin/env bash
# Скачивание ассетов для сравнения Bonsai+MTP и Inkling+DSpark.
# Все веса остаются на DataDrive (/home/bezoom/storage), не на SATA/Toshiba.
set -euo pipefail

ROOT=/home/bezoom/storage/vela/bench
ASSETS="$ROOT/assets"
BIN="$ROOT/bin"
mkdir -p "$ASSETS" "$BIN"
cd "$ASSETS"

fetch() {  # URL, имя, ожидаемый размер в байтах (0 = не проверять)
    local url="$1" name="$2" want="$3" part="$2.part"
    if [ -f "$name" ]; then
        local have
        have=$(stat -c %s "$name")
        if [ "$want" -eq 0 ] || [ "$have" -eq "$want" ]; then
            echo "SKIP $name ($have bytes)"
            return 0
        fi
    fi
    echo "GET $name from $url"
    curl --http1.1 -L -C - --retry 10 --retry-all-errors --retry-delay 5 \
         --connect-timeout 20 --speed-time 60 --speed-limit 1024 \
         -o "$part" "$url"
    local have
    have=$(stat -c %s "$part")
    if [ "$want" -ne 0 ] && [ "$have" -ne "$want" ]; then
        echo "FAIL size $part: $have, want $want" >&2
        return 1
    fi
    mv "$part" "$name"
    if [ "$want" -ne 0 ]; then echo "OK size $name $have"; fi
}

# Движки. Оба готовых образа, сборка из исходников не нужна.
fetch 'https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12232-f702476/llama-prism-b12232-f702476-bin-linux-cuda-12.4-x64.tar.gz' \
      prism-cuda12.tar.gz 0
fetch 'https://github.com/ggml-org/llama.cpp/releases/download/b12611/llama-b12611-bin-ubuntu-cuda-12.8-x64.tar.gz' \
      upstream-b12611-cuda12.tar.gz 0

# Модели. Bonsai без MTP уже лежит в ../models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf.
fetch 'https://huggingface.co/kelsey1337/Ternary-Bonsai-2.5-27B-Uncensored-MTP-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf' \
      Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf 6232818944
fetch 'https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf' \
      Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf 11425259648
fetch 'https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0.gguf' \
      dspark-Inkling-2-Mini-Q8_0.gguf 404128576

mkdir -p "$BIN/prism" "$BIN/upstream"
tar -xzf prism-cuda12.tar.gz -C "$BIN/prism"
tar -xzf upstream-b12611-cuda12.tar.gz -C "$BIN/upstream"

# Фиксируем фактические хэши: HF API не отдал lfs.sha256 для этих файлов.
( cd "$ASSETS" && sha256sum *.gguf *.tar.gz ) > "$ROOT/SHA256SUMS.local"
echo "OK: assets ready; hashes in $ROOT/SHA256SUMS.local"
