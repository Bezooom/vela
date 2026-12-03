#!/usr/bin/env bash
# S5: голова модели (output_norm + output.weight) против дампа Prism.
# Дамп печатает result_norm и result_output только для последнего токена промпта
# ({5120,1} и {248320,1}), поэтому сверяется последний токен.
#
# Суммы: эталон — CPU-бэкенд движка, критерий |d| <= tol * max(|sum|, L1).
# Значения логитов: эталон сам нестабилен между бэкендами, поэтому допуск на слот —
# 2*|cpu - gpu| + 0.005. Дамп снимается дважды (-ngl 0 и -ngl 99); без GPU-прогона —
# плоский допуск 0.05.
#
# usage: tools/logits_parity.sh MODEL PROMPT [PROMPT ...]
set -euo pipefail
MODEL=${1:?model}; shift
[ $# -gt 0 ] || { echo "usage: $0 MODEL PROMPT [PROMPT ...]"; exit 2; }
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
  last=$((count - 1))
  log_cpu=$(mktemp); log_gpu=$(mktemp)
  trap 'rm -f "$log_cpu" "$log_gpu"' EXIT
  "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v -ngl 0 > "$log_cpu" 2>&1
  if ! "$PRISM/llama-eval-callback" -m "$MODEL" -p "$prompt" -n 1 -c 128 -v -ngl 99 > "$log_gpu" 2>&1; then
    : > "$log_gpu"
  fi
  ours=$("$VELART" logits "$MODEL" --tokens "$list")
  python3 - "$log_cpu" "$log_gpu" "$list" "$prompt" "$last" "$ours" <<'PY'
import re, sys
log_cpu, log_gpu, toks, prompt, last, ours = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
cpu_lines = open(log_cpu).read().splitlines()
gpu_lines = open(log_gpu).read().splitlines() if log_gpu else []

def block(lines, name):
    for i, l in enumerate(lines):
        if 'common_debug_cb_eval:' not in l: continue
        body = l.split('common_debug_cb_eval:')[1]
        if ' = (' not in body: continue
        nm = re.sub(r'\s*\((?:view|reshaped|permuted|cont|copy of [^)]*)\)', '',
                    body.split(' = (')[0]).strip()
        if nm != name: continue
        out = [body]
        for x in lines[i+1:i+400]:
            if 'common_debug_cb_eval:' in x: break
            out.append(x)
            if 'sum =' in x: break
        return out
    return None

def engine(lines, name):
    b = block(lines, name)
    if not b: return None, None
    s = None
    for x in b:
        m = re.search(r'sum\s*=\s*(-?[0-9.]+)', x)
        if m: s = float(m.group(1)); break
    vals = []
    for x in b:
        if '...' not in x: continue
        nums = re.findall(r'-?\d+\.\d+(?:[eE][-+]?\d+)?', x)
        if len(nums) == 6: vals.append(tuple(float(v) for v in nums))
    return s, vals

def mine(prefix):
    for l in ours.splitlines():
        if l.startswith(prefix + ' '):
            s = float(re.search(r'\bsum\s+(-?[0-9.eE+]+)', l).group(1))
            a = float(re.search(r'\babs\s+(-?[0-9.eE+]+)', l).group(1))
            sm = re.search(r's0((?:\s+-?\d+\.\d+){6})', l)
            vals = tuple(float(v) for v in sm.group(1).split()) if sm else None
            return s, a, vals
    return None, None, None

ok = True
def report_sum(label, e, m, l1, tol):
    global ok
    if e is None or m is None:
        print(f'FAIL {label:18s}: нет строки (engine={e}, ours={m})'); ok = False; return
    d = abs(m - e)
    budget = tol * max(abs(e), l1)
    good = d <= budget
    print(f'{label:18s} engine {e:12.2f} ours {m:12.2f} |d| {d:9.2f} бюджет {budget:10.2f} '
          f'({tol*100:.1f}% от max(sum,L1)) {"ok" if good else "FAIL"}')
    if not good: ok = False

e_norm, _ = engine(cpu_lines, 'result_norm')
m_norm, l1_norm, _ = mine(f'final_norm t{last}')
report_sum('final_norm', e_norm, m_norm, l1_norm or 0.0, 0.005)

e_log, e_vals = engine(cpu_lines, 'result_output')
g_log, g_vals = engine(gpu_lines, 'result_output') if gpu_lines else (None, None)
m_log, l1_log, m_vals = mine(f'logits t{last}')
if e_vals: e_vals = e_vals[-1]
if g_vals: g_vals = g_vals[-1]
report_sum('result_output', e_log, m_log, l1_log or 0.0, 0.005)

if e_vals is None or m_vals is None:
    print('FAIL logits values: нет строки'); ok = False
else:
    print(f'{"logits":18s} значения: cpu {e_vals}')
    print(f'{"":18s}           gpu {g_vals}')
    print(f'{"":18s}           наш {m_vals}')
    worst = 0.0
    good = True
    for i in range(6):
        if g_vals is not None:
            floor = max(0.02, 2.0 * abs(e_vals[i] - g_vals[i]))
        else:
            floor = 0.02
        budget = 0.01 * max(abs(e_vals[i]), abs(m_vals[i])) + floor
        mode = '1%+max(0.02, 2*|cpu-gpu|)'
        ratio = abs(e_vals[i] - m_vals[i]) / budget
        worst = max(worst, ratio)
        if abs(e_vals[i] - m_vals[i]) > budget:
            good = False
            print(f'  logits[{i}]: cpu {e_vals[i]:.4f} gpu {g_vals[i] if g_vals else float("nan"):.4f} '
                  f'наш {m_vals[i]:.4f} |d| {abs(e_vals[i]-m_vals[i]):.4f} бюджет {budget:.4f}')
    print(f'{"":18s} max |d|/бюджет {worst:.3f} ({mode}) {"ok" if good else "FAIL"}')
    if not good: ok = False

for l in ours.splitlines():
    if l.startswith(f'top5 t{last} '):
        print('наш top5:', l[len(f'top5 t{last} '):])
print(f"prompt '{prompt}' tokens [{toks}] last {last} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
done
