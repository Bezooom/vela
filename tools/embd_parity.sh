#!/usr/bin/env bash
# Сверка декода + FWHT + знаков с самим Prism-движком на одном токене.
# Движок печатает узлы GET_ROWS(token_embd), MUL_MAT(H) и MUL(signs); мы считаем те же
# величины и сравниваем (движок печатает 4 знака, суммы — 6).
# usage: tools/embd_parity.sh MODEL PROMPT [PRISM_DIR]
set -euo pipefail
MODEL=${1:?model}; PROMPT=${2:?prompt}
PRISM=${3:-/home/bezoom/storage/vela/bench/bin/prism/llama-prism-b12232-f702476}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VELART=${VELART:-$ROOT/build/velart}
[ -x "$VELART" ] || VELART=$ROOT/build-cuda/velart

tok=$("$PRISM/llama-tokenize" -m "$MODEL" -p "$PROMPT" 2>/dev/null | grep -oE '^ *[0-9]+ ->' | tr -dc '0-9')
[ -n "$tok" ] || { echo "FAIL: tokenize"; exit 1; }
log=$(mktemp); trap 'rm -f "$log"' EXIT
"$PRISM/llama-eval-callback" -m "$MODEL" -p "$PROMPT" -n 1 -c 128 -v > "$log" 2>&1

ours=$("$VELART" embd "$MODEL" --token "$tok")
python3 - "$log" "$tok" "$ours" <<'PY'
import re, sys
log, tok, ours = sys.argv[1], sys.argv[2], sys.argv[3]

def node_values(lines, marker):
    for i, line in enumerate(lines):
        if marker in line:
            blob = "\n".join(lines[i+1:i+12])
            m = re.search(r'sum\s*=\s*(-?[0-9.]+)', blob)
            vals = re.findall(r'-?\d+\.\d{4}', blob)
            if m and len(vals) >= 6:
                vals = vals[:6]  # сумма тоже похожа на 4-знаковое число, её отрезаем
                return [float(v) for v in vals[:3]], [float(v) for v in vals[3:6]], float(m.group(1))
    return None

text = open(log).read().splitlines()
engine = {
    'z': node_values(text, 'GET_ROWS(token_embd'),
    's*H(z)': node_values(text, 'model.input_embed'),
}
rows = {}
for name in ('z', 'H(z)', 's*H(z)'):
    for line in ours.splitlines():
        if line.startswith(name.ljust(8)) or line.startswith(name + ' '):
            f = re.findall(r'-?\d+\.\d+', line)
            head = [float(x) for x in f[:3]]
            tail = [float(x) for x in f[3:6]]
            sums = [float(x) for x in f[6:8]]
            rows[name] = (head, tail, sums[0])
            break

ok = True
for name in ('z', 's*H(z)'):
    e = engine[name]
    if not e:
        print(f'FAIL: no {name} dump in engine log'); ok = False; continue
    eh, et, esum = e
    oh, ot, osum = rows[name]
    worst = max(abs(a - b) for a, b in zip(eh + et, oh + ot))
    dsum = abs(esum - osum)
    verdict = 'OK' if worst <= 5e-4 and dsum <= 1e-3 else 'FAIL'
    if verdict == 'FAIL': ok = False
    print(f'{name:7s} {verdict}: max|Δ| {worst:.4f}, Δsum {dsum:.6f} '
          f'(engine sum {esum:.6f}, ours {osum:.6f})')
print('token', tok, '->', 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
PY
