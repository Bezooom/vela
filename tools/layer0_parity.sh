#!/usr/bin/env bash
# S5: весь forward слоя 0 Bonsai против дампа Prism (llama-eval-callback).
# Токены промпта подаются одним батчем: проверяются и рекуррентность GDN (нулевое
# состояние у первого токена), и перенос состояния/истории свёртки на следующих.
# usage: tools/layer0_parity.sh MODEL PROMPT [PROMPT ...]
set -euo pipefail
MODEL=${1:?model}; shift
[ $# -gt 0 ] || { echo "usage: $0 MODEL PROMPT [PROMPT ...]"; exit 2; }
PRISM=${PRISM:-/home/bezoom/storage/vela/bench/bin/prism/llama-prism-b12232-f702476}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VELART=${VELART:-$ROOT/build/velart}
NGL=${NGL:-0}  # 0 — CPU-бэкенд движка: эталон «как с как» для нашего хостового Q8-пути

for prompt in "$@"; do
  ids=$("$PRISM/llama-tokenize" -m "$MODEL" -p "$prompt" 2>/dev/null | grep -oE '^ *[0-9]+ ->' | tr -dc '0-9\n')
  count=$(printf '%s\n' "$ids" | grep -c . || true)
  [ "$count" -ge 1 ] || { echo "SKIP '$prompt': нет токенов"; continue; }
  list=$(printf '%s\n' "$ids" | paste -sd, -)
  log=$(mktemp); trap 'rm -f "$log"' EXIT
  "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v -ngl "$NGL" > "$log" 2>&1
  ours=$("$VELART" layers "$MODEL" --tokens "$list" --last 0)
  python3 - "$log" "$list" "$prompt" "$ours" <<'PY'
import re, sys
log, toks, prompt, ours = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
lines = open(log).read().splitlines()

def engine_sum(marker=None, arg=None):
    """Сумма узла по точному имени или по подстроке аргумента операции."""
    for i, l in enumerate(lines):
        if 'common_debug_cb_eval:' not in l: continue
        body = l.split('common_debug_cb_eval:')[1]
        if ' = (' not in body: continue
        if arg is not None:
            if not all(a in body for a in arg.split('|')): continue
        else:
            nm = body.split(' = (')[0].strip()
            nm = re.sub(r'\s*\((?:view|reshaped|permuted|cont|copy of [^)]*)\)', '', nm).strip()
            if nm != marker: continue
        for x in lines[i+1:i+300]:
            if 'common_debug_cb_eval:' in x: break
            if 'sum =' in x:
                return float(re.search(r'sum\s*=\s*(-?[0-9.]+)', x).group(1))
    return None

def mine(name):
    for l in ours.splitlines():
        if l.startswith(name + ' '):
            s = float(re.search(r'\bsum\s+(-?[0-9.eE+]+)', l).group(1))
            a = float(re.search(r'\babs\s+(-?[0-9.eE+]+)', l).group(1))
            return s, a
    return None, None

# sub — уникальный фрагмент строки определения; tol — относительный допуск.
# Числа движка — его Q8-ядра, наше — свой Q8-путь; допуски разнесены по классам.
checks = [
    ('node_41', 'alpha-0', 0.002),
    ('node_44', 'beta-0', 0.002),
    ('node_23', 'qkv_q8-0', 0.002),
    ('conv_output_silu-0', 'conv_silu-0', 0.005),
    ('qk_conv_l2-0', 'qk_l2-0', 0.01),
    ('conv_output_raw-0', 'conv_raw-0', 0.005),
    ('attn_output-0', 'attn_output-0', 0.02),
    ('node_55', 'gate-0', 0.01),
    ('node_56', 'y-0', 0.01),
    ('final_output-0', 'final_output-0', 0.01),
    ('linear_attn_out-0', 'linear_attn_out-0', 0.01),
    ('attn_residual-0', 'attn_residual-0', 0.01),
    ('attn_post_norm-0', 'attn_post_norm-0', 0.01),
    ('ffn_gate-0', 'ffn_gate-0', 0.01),
    ('ffn_up-0', 'ffn_up-0', 0.01),
    ('ffn_swiglu-0', 'ffn_swiglu-0', 0.02),
    ('l_out-0', 'l_out-0', 0.02),
]
# у узлов с именем norm-0 в дампе три штуки: различаем по аргументу RMS_NORM
special = [
    ('RMS_NORM|attn_output-0', 'norm_o-0', 0.005),
    ('RMS_NORM|attn_residual-0', 'norm_r-0', 0.005),
]

ok = True
# Критерий: |наш - движок| <= tol * max(|движок|, L1 узла).
# Сумма годится не для всех узлов: у ffn_up сумма около нуля от сокращений, а L1 — тысячи.
def report(name, e, m, l1, tol):
    global ok
    if e is None or m is None:
        print(f'FAIL {name:20s}: нет строки (engine={e}, ours={m})'); ok = False; return
    d = abs(m - e)
    budget = tol * max(abs(e), l1)
    print(f'{name:20s} engine {e:12.6f} ours {m:12.6f} |d| {d:10.6f} '
          f'бюджет {budget:10.6f} ({tol*100:.2f}% от max(sum,L1)) {"ok" if d <= budget else "FAIL"}')
    if d > budget: ok = False

for sub, name, tol in special:
    e = engine_sum(arg=sub); m, l1 = mine(name)
    report(name, e, m, l1, tol)
for sub, name, tol in checks:
    e = engine_sum(marker=sub); m, l1 = mine(name)
    report(name, e, m, l1, tol)
print(f"prompt '{prompt}' tokens [{toks}] -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
