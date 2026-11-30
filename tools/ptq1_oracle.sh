#!/usr/bin/env bash
# Ручная сверка нашего PTQ1_0-декода с независимой реализацией (Rust crate mahbot-rlx-gguf).
# В ctest не входит: нужен cargo и сеть. Запуск: tools/ptq1_oracle.sh MODEL.gguf TENSOR [BLOCKS]
set -euo pipefail
MODEL=${1:?model}; TENSOR=${2:?tensor}; BLOCKS=${3:-8192}
VELART=${VELART:-build/velart}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT

python3 - "$MODEL" "$TENSOR" "$BLOCKS" "$work" <<'PY'
import struct, sys
model, tensor, blocks, work = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
f = open(model, 'rb')
def rd(n):
    b = f.read(n); assert len(b) == n; return b
rd(8); n_t, n_kv = struct.unpack('<QQ', rd(16))
def s():
    n, = struct.unpack('<Q', rd(8)); return rd(n).decode()
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,10:8,11:8,12:8}
for _ in range(n_kv):
    s(); t, = struct.unpack('<I', rd(4))
    if t in SZ: rd(SZ[t])
    elif t == 7: rd(1)
    elif t == 8: s()
    elif t == 9:
        at, = struct.unpack('<I', rd(4)); n, = struct.unpack('<Q', rd(8))
        if at == 8:
            for _ in range(n): s()
        else: rd(n * SZ[at])
off = {}
for _ in range(n_t):
    name = s(); nd, = struct.unpack('<I', rd(4)); dims = struct.unpack('<%dQ' % nd, rd(8*nd))
    t, = struct.unpack('<I', rd(4)); o, = struct.unpack('<Q', rd(8))
    off[name] = o
data = (f.tell() + 31) // 32 * 32
f.seek(data + off[tensor])
open(work + '/blocks.bin', 'wb').write(rd(blocks * 28))
PY

"$VELART" gguf-dump "$MODEL" --tensor "$TENSOR" --blocks "$BLOCKS" --out "$work/ours.f32"
cargo new -q "$work/orc"
cd "$work/orc"
cargo add -q mahbot-rlx-gguf
cat > src/main.rs <<'RS'
use std::fs;
fn main() {
    let bytes = fs::read("../blocks.bin").unwrap();
    let n = bytes.len() / 28 * 128;
    let out = rlx_gguf::ptq1_dequant::dequant_ptq1_0(&bytes, n).expect("dequant");
    let mut buf = Vec::with_capacity(out.len() * 4);
    for v in out { buf.extend_from_slice(&v.to_le_bytes()); }
    fs::write("../oracle.f32", &buf).unwrap();
}
RS
cargo run --release -q
cd "$work"
cmp ours.f32 oracle.f32 && echo "OK: декод совпал побайтово ($(sha256sum ours.f32 | cut -d' ' -f1))"
