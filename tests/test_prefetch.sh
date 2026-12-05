#!/usr/bin/env bash
# --prefetch выключен, пока нет Hint. Демон не должен поднимать сокет.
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
TESTBIN="$2"
XRD="${XDG_RUNTIME_DIR:-/tmp}"
DIR="$XRD/vela-prefetch-test-$$"
mkdir -p "$DIR"
SOCK="$DIR/vela.sock"
SHARD="$DIR/t.shard"
LOG="$DIR/velad.log"
PID=""
cleanup() {
    if [ -n "$PID" ]; then kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; fi
    rm -rf "$DIR"
}
trap cleanup EXIT

python3 - "$SHARD" <<'PY'
import struct, sys
page = 4 * 1024 * 1024
n = 4
hdr = struct.pack('<IHHIIIIQ', 0x44524853, 1, 4096, page, n, 0, n, page * n)
hdr += b'\x00' * 32 + b'prefetch-test'.ljust(64, b'\0')
hdr += b'\0' * (4096 - len(hdr))
with open(sys.argv[1], 'wb') as f:
    f.write(hdr)
    for i in range(n):
        f.write(bytes([0xA5 + i]) * page)
PY

"$VELAD" --cuda --shard "$SHARD" --prefetch --socket "$SOCK" --pages 4 >"$LOG" 2>&1 || rc=$?
rc=${rc:-0}
[ "$rc" = 2 ] || { echo "FAIL: rc=$rc"; cat "$LOG"; exit 1; }
grep -q "prefetch disabled until Hint" "$LOG" || { echo "FAIL: нет отказа"; cat "$LOG"; exit 1; }
[ ! -S "$SOCK" ] || { echo "FAIL: сокет поднялся"; exit 1; }
echo "OK: prefetch disabled"
