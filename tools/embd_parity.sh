#!/usr/bin/env bash
# Сверка декода + FWHT + знаков с Prism-движком на нескольких токенах.
# Сравниваются все 5 блоков узлов [1024,5] (30 чисел на узел), плоский срез и суммы.
# usage: tools/embd_parity.sh MODEL PROMPT [PROMPT ...]
set -euo pipefail
MODEL=${1:?model}; shift
[ $# -gt 0 ] || { echo "usage: $0 MODEL PROMPT [PROMPT ...]"; exit 2; }
PRISM=${PRISM:-/home/bezoom/storage/vela/bench/bin/prism/llama-prism-b12232-f702476}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VELART=${VELART:-$ROOT/build/velart}
[ -x "$VELART" ] || VELART=$ROOT/build-cuda/velart

for prompt in "$@"; do
  ids=$("$PRISM/llama-tokenize" -m "$MODEL" -p "$prompt" 2>/dev/null | grep -oE '^ *[0-9]+ ->' | tr -dc '0-9\n')
  count=$(printf '%s\n' "$ids" | grep -c . || true)
  if [ "$count" != 1 ]; then
    echo "SKIP '$prompt': токенов $count, нужен один (промпт обязан быть одним токеном)"
    continue
  fi
  tok=$ids
  log=$(mktemp)
  "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v > "$log" 2>&1
  ours=$("$VELART" embd "$MODEL" --token "$tok")
  python3 - "$log" "$tok" "$prompt" "$ours" <<'PY'
import re, sys
log, tok, prompt, ours = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
lines = open(log).read().splitlines()

def engine_rows(marker):
    # маркер может встретиться в графовом логе раньше дампа: берём первое вхождение,
    # после которого действительно идут строки с данными
    for i, line in enumerate(lines):
        if marker not in line:
            continue
        rows, total = [], None
        for l in lines[i+1:i+40]:
            if 'sum =' in l:
                total = float(re.search(r'sum\s*=\s*(-?[0-9.]+)', l).group(1))
                break
            if '...' in l:
                v = [float(x) for x in re.findall(r'-?\d+\.\d+', l)]
                if len(v) >= 6:
                    rows.append(v[:3] + v[-3:])
        if rows:
            return rows, total
    return [], None

def our_rows(prefix, kind=None):
    out = []
    for l in ours.splitlines():
        if l.startswith(prefix):
            v = [float(x) for x in re.findall(r'-?\d+\.\d+', l)]
            if len(v) >= 6:
                out.append(v[:6])
    return out

def our_sum(name):
    for l in ours.splitlines():
        if l.startswith('sum ' + name + ' '):
            return float(re.findall(r'-?\d+\.\d+', l)[0])
    return None

checks = []
ez, ezsum = engine_rows('node_0 (reshaped)')
eh, ehsum = engine_rows('node_3 = (f32)')
es, essum = engine_rows('model.input_embed = (f32')
checks.append(('z  blocks', ez, our_rows('z b'), ezsum, our_sum('z')))
checks.append(('hz blocks', eh, our_rows('hz b'), ehsum, our_sum('hz')))
checks.append(('hs flat  ', es, our_rows('hs flat'), essum, our_sum('hs')))

ok = True
for name, eng, mine, esum, msum in checks:
    if not eng or not mine or len(eng) != len(mine):
        print(f'FAIL {name}: engine rows {len(eng) if eng else 0}, ours {len(mine)}'); ok = False; continue
    worst = max(abs(a - b) for er, mr in zip(eng, mine) for a, b in zip(er, mr))
    dsum = abs(esum - msum) if esum is not None and msum is not None else float('nan')
    good = worst <= 5e-4 and dsum <= 2e-3
    ok &= good
    print(f"{name} {'OK' if good else 'FAIL'}: {len(eng)} rows, max|d| {worst:.4f}, dsum {dsum:.6f}")
print(f"prompt '{prompt}' token {tok} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
  rm -f "$log"
done
