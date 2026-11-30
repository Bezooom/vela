#!/usr/bin/env bash
# velart: inspect/verify/dump на синтетической модели и отказы на битом файле.
set -euo pipefail
VELART=${1:?usage: test_rt_cli.sh VELART}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

python3 - "$tmp" <<'PY'
import json, struct, sys, os
d = sys.argv[1]
def write(path, tensors):
    header = {}
    off = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    blob = json.dumps(header).encode()
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(blob)))
        f.write(blob)
        for _, (_, _, raw) in tensors.items():
            f.write(raw)
# layer 0: nvfp4, 1 эксперт, 2 строки по 32 значения; max|w| = 6*448/2688 = 1.0 = amax
rows, cols, exp = 2, 32, 1
t = {}
t["model.llm.layers.0.mlp.experts.w13_weight"] = ("U8", [exp, rows, cols // 2], bytes([0x77] * (rows * cols // 2)))
t["model.llm.layers.0.mlp.experts.w13_weight_scale"] = ("F8_E4M3", [exp, rows, cols // 16], bytes([0x7E] * (rows * cols // 16)))
t["model.llm.layers.0.mlp.experts.w13_weight_amax"] = ("F32", [exp], struct.pack('<f', 1.0))
t["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"] = ("F32", [1], struct.pack('<f', 2688.0))
t["model.llm.layers.0.mlp.experts.w2_weight"] = ("U8", [exp, rows, cols // 2], bytes([0x77] * (rows * cols // 2)))
t["model.llm.layers.0.mlp.experts.w2_weight_scale"] = ("F8_E4M3", [exp, rows, cols // 16], bytes([0x7E] * (rows * cols // 16)))
t["model.llm.layers.0.mlp.experts.w2_weight_amax"] = ("F32", [exp], struct.pack('<f', 1.0))
t["model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator"] = ("F32", [1], struct.pack('<f', 2688.0))
# layer 20: mxfp8, 1 эксперт, 1 строка 64 значения
rows2, cols2 = 1, 64
t["model.llm.layers.20.mlp.experts.w13_weight"] = ("F8_E4M3", [1, rows2, cols2], bytes([0x38] * (rows2 * cols2)))
t["model.llm.layers.20.mlp.experts.w13_weight_scale"] = ("U8", [1, rows2, cols2 // 32], bytes([127, 129]))
t["model.llm.layers.20.mlp.experts.w2_weight"] = ("F8_E4M3", [1, rows2, cols2], bytes([0x38] * (rows2 * cols2)))
t["model.llm.layers.20.mlp.experts.w2_weight_scale"] = ("U8", [1, rows2, cols2 // 32], bytes([127, 129]))
write(os.path.join(d, "m.safetensors"), t)
open(os.path.join(d, "bad.safetensors"), 'wb').write(b'\x10\x00\x00\x00\x00\x00\x00\x00{}')
PY

out=$("$VELART" inspect "$tmp/m.safetensors")
echo "$out" | grep -q 'expert weights total'
echo "$out" | grep -q 'nvfp4'
echo "$out" | grep -q 'mxfp8'

"$VELART" verify "$tmp/m.safetensors" --layer 0 --expert 0
"$VELART" verify "$tmp/m.safetensors" --layer 20 --expert 0
"$VELART" dump "$tmp/m.safetensors" --layer 0 --expert 0 --row 1 --n 2 | grep -q '1.00000000'

# битый файл: ненулевой код возврата
if "$VELART" inspect "$tmp/bad.safetensors" >/dev/null 2>&1; then
  echo "FAIL: bad file accepted"
  exit 1
fi
# неверные аргументы: код 2
set +e
"$VELART" >/dev/null 2>&1
rc=$?
set -e
[ "$rc" = 2 ] || { echo "FAIL: usage exit $rc"; exit 1; }
echo "OK: rt cli"
