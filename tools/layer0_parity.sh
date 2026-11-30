#!/usr/bin/env bash
# S5 шаг 1: embedding -> unfold -> RMSNorm -> attn_norm -> fold -> attn_qkv против Prism.
# usage: tools/layer0_parity.sh MODEL PROMPT [PROMPT ...]
set -euo pipefail
MODEL=${1:?model}; shift
[ $# -gt 0 ] || { echo "usage: $0 MODEL PROMPT [PROMPT ...]"; exit 2; }
PRISM=${PRISM:-/home/bezoom/storage/vela/bench/bin/prism/llama-prism-b12232-f702476}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VELART=${VELART:-$ROOT/build/velart}

for prompt in "$@"; do
  ids=$("$PRISM/llama-tokenize" -m "$MODEL" -p "$prompt" 2>/dev/null | grep -oE '^ *[0-9]+ ->' | tr -dc '0-9\n')
  count=$(printf '%s\n' "$ids" | grep -c . || true)
  if [ "$count" != 1 ]; then echo "SKIP '$prompt': токенов $count"; continue; fi
  log=$(mktemp); trap 'rm -f "$log"' EXIT
  "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v > "$log" 2>&1
  ours=$("$VELART" layer0 "$MODEL" --token "$ids")
  python3 - "$log" "$ids" "$prompt" "$ours" <<'PY'
import re, sys
log, tok, prompt, ours = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
lines = open(log).read().splitlines()

def engine(marker):
    for i, l in enumerate(lines):
        if marker not in l: continue
        rows, total = [], None
        for x in lines[i+1:i+30]:
            if 'sum =' in x:
                total = float(re.search(r'sum\s*=\s*(-?[0-9.]+)', x).group(1)); break
            if '...' in x:
                v = [float(a) for a in re.findall(r'-?\d+\.\d+', x)]
                if len(v) >= 6: rows.append(v[:3] + v[-3:])
        if rows: return rows[0], total
    return None, None

def mine(prefix):
    for l in ours.splitlines():
        if l.startswith(prefix + ' '):
            v = [float(x) for x in re.findall(r'-?\d+\.\d+', l)]
            return v[:6], (float(v[6]) if len(v) > 6 else None)
    return None, None

ok = True
for name, marker, pref, tol in (
        ('norm-0', ' norm-0 = (f32)', 'norm-0', 1e-3),
        ('attn_norm-0', ' attn_norm-0 = (f32)', 'attn_norm-0', 1e-3),
        ('qkv-0 (q8)', ' node_23 = (f32)', 'qkv-0q8', 2e-3),
        ('conv_raw-0', ' conv_output_raw-0 = (f32)', 'conv_raw-0', 2e-3),
        ('conv_silu-0', ' conv_output_silu-0 = (f32)', 'conv_silu-0', 2e-3)):
    ev, esum = engine(marker)
    mv, msum = mine(pref)
    if not ev or not mv:
        print(f'FAIL {name}: нет дампа или строки'); ok = False; continue
    worst = max(abs(a - b) for a, b in zip(ev, mv))
    print(f'{name:12s} max|d| {worst:.6f} (допуск {tol})')
    if worst > tol: ok = False

# отдельно: наш exact-float путь против Q8-ядра движка — это ожидаемое расхождение, не провал
ev, _ = engine(' node_23 = (f32)')
mv, _ = mine('qkv-0')
if ev and mv:
    fw = max(abs(a - b) for a, b in zip(ev, mv))
    bounded = fw <= 0.01 * max(1.0, max(abs(v) for v in ev))
    print(f'info: float-путь qkv max|d| {fw:.4f} (движок квантует активацию в Q8_0; {"" if bounded else "ВНЕ"}ожидаемо до 1%)')
    if not bounded: ok = False
print(f"prompt '{prompt}' token {tok} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
