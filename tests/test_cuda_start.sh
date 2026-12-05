#!/usr/bin/env bash
# Приёмка старта CUDA в демоне: реальные device-страницы, счётчик alloc,
# откат VRAM после выхода и отказ --strict при чужих compute-процессах.
set -euo pipefail

nvis=${CUDA_VISIBLE_DEVICES:-}
if [ -n "$nvis" ]; then
    nvis=$(awk -F, '{print NF}' <<<"$nvis")
else
    nvis=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
if [ "${nvis:-0}" -lt 2 ]; then
    echo "SKIP: нужно две видимые CUDA-карты (видно ${nvis:-0})"
    exit 77
fi


VELAD="$1"
VELA="$2"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-cuda-test-$$"
mkdir -p "$DIR"
SOCK="$DIR/vela.sock"
SOCK2="$DIR/strict.sock"
LOG="$DIR/velad.log"
LOG2="$DIR/strict.log"
PID=""
cleanup() {
    if [ -n "$PID" ]; then kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; fi
    rm -rf "$DIR"
}
trap cleanup EXIT

used() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
        awk -F, '{gsub(/[ \t]/, "", $1); print $1}'
}
mapfile -t base < <(used)
[ "${#base[@]}" -ge 2 ] || { echo "FAIL: нужно две карты"; exit 1; }

# --strict отказывает, если на картах есть чужие compute-процессы.
# Проверяем до старта основного демона: тот резервирует почти всю GPU0,
# и второму CUDA-процессу не хватит VRAM даже на создание контекста.
# timeout страхует случай, когда чужих процессов нет и демон ушёл в работу.
set +e
timeout 10 "$VELAD" --cuda --strict --socket "$SOCK2" >"$LOG2" 2>&1
strict_rc=$?
set -e
if [ "$strict_rc" -eq 124 ]; then
    echo "NOTE: --strict не нашёл чужих процессов, отказ не проверен"
elif [ "$strict_rc" -ne 1 ] || ! grep -q "foreign compute apps" "$LOG2"; then
    echo "FAIL: --strict rc=$strict_rc"; cat "$LOG2"; exit 1
fi

"$VELAD" --cuda --socket "$SOCK" >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 400); do [ -S "$SOCK" ] && break; sleep 0.05; done
[ -S "$SOCK" ] || { echo "FAIL: сокет не появился"; cat "$LOG"; exit 1; }
grep -q "velad cuda pools" "$LOG" || { echo "FAIL: пулы не созданы"; cat "$LOG"; exit 1; }

mapfile -t during < <(used)
for d in 0 1; do
    delta=$(( during[d] - base[d] ))
    echo "gpu$d: резерв $delta MiB (было ${base[d]} MiB)"
    if [ "$delta" -lt 1024 ]; then
        echo "FAIL: gpu$d занял $delta MiB, ждали >= 1024"; cat "$LOG"; exit 1
    fi
done

out="$("$VELA" --socket "$SOCK" alloc gpu0 alloc gpu1 stat trace)"
l1="$(printf '%s\n' "$out" | sed -n 1p)"
l2="$(printf '%s\n' "$out" | sed -n 2p)"
l3="$(printf '%s\n' "$out" | sed -n 3p)"
case "$l1" in "alloc Ok page="*" device=gpu0") ;; *) echo "FAIL: alloc gpu0: $l1"; exit 1 ;; esac
case "$l2" in "alloc Ok page="*" device=gpu1") ;; *) echo "FAIL: alloc gpu1: $l2"; exit 1 ;; esac
case "$l3" in "stat Ok free="*) ;; *) echo "FAIL: stat: $l3"; exit 1 ;; esac
printf '%s\n' "$out" | grep -q "trace Ok records=" || { echo "FAIL: trace: $out"; exit 1; }

kill "$PID" 2>/dev/null || true
wait "$PID" 2>/dev/null || true
PID=""
mapfile -t after < <(used)
for d in 0 1; do
    delta=$(( after[d] - base[d] ))
    if [ "$delta" -gt 256 ]; then
        echo "FAIL: gpu$d не вернул VRAM, дельта $delta MiB"; exit 1
    fi
done

echo "OK: cuda start slices 9"
