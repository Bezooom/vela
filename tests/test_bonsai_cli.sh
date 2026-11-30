#!/usr/bin/env bash
# bolt: gguf-inspect / gguf-verify на синтетическом PTQ1_0 и отказы.
set -euo pipefail
VELART=${1:?usage: test_bonsai_cli.sh VELART}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

python3 - "$tmp" <<'PY'
import struct, sys, os
d = sys.argv[1]
def u32(x): return struct.pack('<I', x)
def u64(x): return struct.pack('<Q', x)
def s(x): b = x.encode(); return u64(len(b)) + b
def gguf(block, tf='blk.0.attn_gate.weight'):
    out = u32(0x46554747) + u32(3) + u64(1) + u64(2)
    out += s('general.alignment') + u32(4) + u32(32)
    out += s('general.architecture') + u32(8) + s('qwen35')
    out += s(tf) + u32(2) + u64(128) + u64(1) + u32(143) + u64(0)
    out += b'\x00' * ((32 - len(out) % 32) % 32)
    return out + block
# блок "все +1", d = 1.0
block = bytes([255] * 24) + bytes([253, 253]) + struct.pack('<e', 1.0)
open(os.path.join(d, 'ok.gguf'), 'wb').write(gguf(block))
# скейл 0 -> проверка обязана упасть
bad = bytes([255] * 24) + bytes([253, 253]) + struct.pack('<e', 0.0)
open(os.path.join(d, 'bad.gguf'), 'wb').write(gguf(bad))
PY

out=$("$VELART" gguf-inspect "$tmp/ok.gguf")
echo "$out" | grep -q 'PTQ1_0'
echo "$out" | grep -q 'payload'
"$VELART" gguf-verify "$tmp/ok.gguf" --tensor blk.0.attn_gate.weight

if "$VELART" gguf-verify "$tmp/bad.gguf" >/dev/null 2>&1; then
  echo "FAIL: zero scale accepted"
  exit 1
fi
set +e
"$VELART" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" = 2 ] || { echo "FAIL: usage exit $rc"; exit 1; }
echo "OK: bonsai cli"
