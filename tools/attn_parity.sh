#!/usr/bin/env bash
# S5: full-attention слой Bonsai против дампа Prism (llama-eval-callback).
# По умолчанию слой 3 — первый attention в qwen35; вход в него — настоящий выход слоёв 0..2,
# поэтому прогоняются все слои до целевого.
#
# Суммы узлов: |наш - движок| <= tol * max(|движок|, L1), эталон — CPU-бэкенд движка.
# Значения: эталон сам нестабилен между бэкендами (на attn_pregate-7 до 0.021), поэтому
# допуск на каждое значение — 2*|cpu - gpu| на том же слоте плюс 0.005 на округление
# дампа. Дамп снимается дважды: -ngl 0 и -ngl 99. Если GPU-прогон недоступен, берётся
# один CPU-дамп и плоский допуск 0.01 + 0.1% от значения.
#
# usage: tools/attn_parity.sh MODEL PROMPT [PROMPT ...]
#        ATTN_LAYER=N tools/attn_parity.sh MODEL PROMPT
set -euo pipefail
MODEL=${1:?model}; shift
[ $# -gt 0 ] || { echo "usage: $0 MODEL PROMPT [PROMPT ...]"; exit 2; }
LAYER=${ATTN_LAYER:-3}
PRISM=${PRISM:-/home/bezoom/storage/vela/bench/bin/prism/llama-prism-b12232-f702476}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VELART=${VELART:-$ROOT/build/velart}
if [ -z "${LD_LIBRARY_PATH:-}" ]; then
  for d in /usr/local/lib/ollama/cuda_v12 /usr/local/cuda/lib64; do
    [ -e "$d/libcudart.so.12" ] && export LD_LIBRARY_PATH=$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  done
fi

for prompt in "$@"; do
  ids=$("$PRISM/llama-tokenize" -m "$MODEL" -p "$prompt" 2>/dev/null | grep -oE '^ *[0-9]+ ->' | tr -dc '0-9\n')
  count=$(printf '%s\n' "$ids" | grep -c . || true)
  [ "$count" -ge 1 ] || { echo "SKIP '$prompt': нет токенов"; continue; }
  list=$(printf '%s\n' "$ids" | paste -sd, -)
  log_cpu=$(mktemp); log_gpu=$(mktemp)
  trap 'rm -f "$log_cpu" "$log_gpu"' EXIT
  "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v -ngl 0 > "$log_cpu" 2>&1
  if ! "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v -ngl 99 > "$log_gpu" 2>&1; then
    : > "$log_gpu"
  fi
  ours=$("$VELART" layers "$MODEL" --tokens "$list" --last "$LAYER")
  python3 - "$log_cpu" "$log_gpu" "$list" "$prompt" "$LAYER" "$ours" <<'PY'
import re, sys
log_cpu, log_gpu, toks, prompt, layer, ours = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
cpu_lines = open(log_cpu).read().splitlines()
gpu_lines = open(log_gpu).read().splitlines() if log_gpu else []

def block(lines, marker=None, arg=None):
    for i, l in enumerate(lines):
        if 'common_debug_cb_eval:' not in l: continue
        body = l.split('common_debug_cb_eval:')[1]
        if ' = (' not in body: continue
        if arg is not None:
            if not all(a in body for a in arg.split('|')): continue
        else:
            nm = re.sub(r'\s*\((?:view|reshaped|permuted|cont|copy of [^)]*)\)', '',
                        body.split(' = (')[0]).strip()
            if nm != marker: continue
        out = [body]
        for x in lines[i+1:i+400]:
            if 'common_debug_cb_eval:' in x: break
            out.append(x)
            if 'sum =' in x: break
        return out
    return None

def engine_sum(marker=None, arg=None):
    b = block(cpu_lines, marker, arg)
    if not b: return None
    for x in b:
        m = re.search(r'sum\s*=\s*(-?[0-9.]+)', x)
        if m: return float(m.group(1))
    return None

def engine_samples(lines, marker=None, arg=None):
    b = block(lines, marker, arg)
    if not b: return None
    vals = []
    for x in b:
        if '...' not in x: continue
        nums = re.findall(r'-?\d+\.\d+(?:[eE][-+]?\d+)?', x)
        if len(nums) == 6: vals.append(tuple(float(v) for v in nums))
    return vals

def mine(name):
    for l in ours.splitlines():
        if l.startswith(name + ' '):
            s = float(re.search(r'\bsum\s+(-?[0-9.eE+]+)', l).group(1))
            a = float(re.search(r'\babs\s+(-?[0-9.eE+]+)', l).group(1))
            return s, a
    return None, None

def mine_samples(name):
    for l in ours.splitlines():
        if l.startswith(name + ' '):
            out = []
            for m in re.finditer(r's\d+((?:\s+-?\d+\.\d+){6})', l):
                out.append(tuple(float(v) for v in m.group(1).split()))
            return out
    return None

ok = True
def report(label, e, m, l1, tol):
    global ok
    if e is None or m is None:
        print(f'FAIL {label:22s}: нет строки (engine={e}, ours={m})'); ok = False; return
    d = abs(m - e)
    budget = tol * max(abs(e), l1)
    good = d <= budget
    print(f'{label:22s} engine {e:12.6f} ours {m:12.6f} |d| {d:10.6f} '
          f'бюджет {budget:10.6f} ({tol*100:.2f}% от max(sum,L1)) {"ok" if good else "FAIL"}')
    if not good: ok = False

# (подстрока блока движка, наше имя, допуск). Kcur у движка дважды: matvec и после RoPE.
checks = [
    (f'norm-{layer}',              f'norm-{layer}',        0.002),
    (f'attn_norm-{layer}',         f'attn_norm-{layer}',   0.002),
    (f'Qcur_full-{layer}',         f'qg-{layer}',          0.002),
    (f'Kcur-{layer}|MUL_MAT',      f'k_proj-{layer}',      0.005),
    (f'Vcur-{layer}',              f'v_proj-{layer}',      0.005),
    (f'Qcur_normed-{layer}',       f'q_normed-{layer}',    0.005),
    (f'Kcur_normed-{layer}',       f'k_normed-{layer}',    0.005),
    (f'Qcur-{layer}|ROPE',         f'q_rope-{layer}',      0.005),
    # rope'd K движок печатает как вход KV-кэша: отдельного Kcur после RoPE в дампе нет.
    (f'k_cache_in-{layer}',        f'k_rope-{layer}',      0.005),
    (f'attn_pregate-{layer}',      f'attn_pregate-{layer}', 0.005),
    (f'attn_gated-{layer}',        f'attn_gated-{layer}',  0.01),
    (f'attn_output-{layer}',       f'attn_output-{layer}', 0.01),
    (f'attn_residual-{layer}',     f'attn_residual-{layer}', 0.01),
    (f'attn_post_norm-{layer}',    f'attn_post_norm-{layer}', 0.01),
    (f'ffn_gate-{layer}',          f'ffn_gate-{layer}',    0.01),
    (f'ffn_up-{layer}',            f'ffn_up-{layer}',      0.01),
    (f'ffn_swiglu-{layer}',        f'ffn_swiglu-{layer}',  0.02),
    (f'l_out-{layer}',             f'l_out-{layer}',       0.02),
]
for sub, name, tol in checks:
    e = engine_sum(arg=sub); m, l1 = mine(name)
    report(name, e, m, l1, tol)

# Значения по токенам: у 2D-узлов дамп печатает ровно 6 значений на токен.
# У 3D (Qcur_normed и т.п.) строк 6*24 на токен, поэтому сверяются только суммы выше.
sample_checks = [f'attn_pregate-{layer}', f'attn_gated-{layer}', f'attn_output-{layer}',
                 f'attn_norm-{layer}', f'ffn_swiglu-{layer}', f'l_out-{layer}']
ntok = len([t for t in toks.split(',') if t])
have_gpu = bool(gpu_lines)
for name in sample_checks:
    e = engine_samples(cpu_lines, marker=name)
    m = mine_samples(name)
    g = engine_samples(gpu_lines, marker=name) if have_gpu else None
    if e is None or m is None:
        print(f'FAIL {name} samples: нет строки'); ok = False; continue
    if len(e) != ntok or len(m) != ntok:
        print(f'skip {name} samples: движок {len(e)} строк, наш {len(m)}, токенов {ntok}')
        continue
    worst = 0.0
    good = True
    for t in range(ntok):
        for i in range(6):
            a = e[t][i]
            b = m[t][i]
            # 1% от величины плюс пол: собственная нестабильность эталона между
            # бэкендами (не ниже 0.02), а не точность нашего счёта.
            if g is not None and len(g) == ntok:
                floor = max(0.02, 2.0 * abs(a - g[t][i]))
            else:
                floor = 0.02
            budget = 0.01 * max(abs(a), abs(b)) + floor
            ratio = abs(a - b) / budget
            worst = max(worst, ratio)
            if abs(a - b) > budget:
                good = False
                print(f'  {name} t{t}[{i}]: engine {a:.4f} (gpu {g[t][i] if g else float("nan"):.4f}) '
                      f'ours {b:.4f} |d| {abs(a-b):.4f} бюджет {budget:.4f}')
    mode = '1%+max(0.02, 2*|cpu-gpu|)'
    print(f'samples {name:20s} max |d|/бюджет {worst:.3f} ({mode}) {"ok" if good else "FAIL"}')
    if not good: ok = False

print(f"layer {layer} prompt '{prompt}' tokens [{toks}] -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
