#!/usr/bin/env bash
# Сопоставимые замеры: Bonsai ± MTP, Inkling ± DSpark. Один GPU1, один промпт.
# Результат: /home/bezoom/storage/vela/bench/results.md, логи в logs/ там же.
set -uo pipefail

ROOT=/home/bezoom/storage/vela/bench
A="$ROOT/assets"
MODELS=/home/bezoom/storage/vela/models
LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR"
PROMPT='Explain KV cache growth in one paragraph.'

cli_in() { find "$1" -type f -name 'llama-cli' -perm -u+x 2>/dev/null | head -n 1; }
PRISM="$(cli_in "$ROOT/bin/prism")"
UPSTREAM="$(cli_in "$ROOT/bin/upstream12810")"

case_run() {  # имя, cli, модель, дополнительные аргументы
    local name="$1" cli="$2" model="$3"; shift 3
    if [ -z "$cli" ] || [ ! -x "$cli" ]; then echo "SKIP $name: нет llama-cli" | tee -a "$LOGDIR/skips.txt"; return; fi
    if [ ! -f "$model" ]; then echo "SKIP $name: нет модели $model" | tee -a "$LOGDIR/skips.txt"; return; fi
    for rep in 1 2; do
        local log="$LOGDIR/${name}-${rep}.log"
        echo "RUN $name rep=$rep"
        CUDA_VISIBLE_DEVICES=1 timeout 900 "$cli" -m "$model" -ngl 99 -fa on -c 8192 \
            -n 256 -p "$PROMPT" --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0 --ignore-eos --jinja "$@" >"$log" 2>&1
        local rc=$?
        echo "RC=$rc" >> "$log"
        grep -E 'tokens per second|eval time|prompt eval time|Total time|error' "$log" | tail -n 8 || true
    done
}

case_run b0 "$PRISM" "$MODELS/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
case_run b1 "$PRISM" "$A/Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf" \
    --spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0.1
case_run i0 "$UPSTREAM" "$A/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
case_run i1 "$UPSTREAM" "$A/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
    -md "$A/dspark-Inkling-2-Mini-Q8_0.gguf" --spec-type draft-dspark --spec-draft-n-max 3 -ngld 99

# Сводка из сырых логов: берём последнюю строку с tok/s за каждый прогон.
{
  echo '# Результаты замеров'
  echo
  echo 'Промпт: `Explain KV cache growth in one paragraph.`, `-n 256`, GPU1, 2 повтора.'
  echo
  echo '| Строка | Повтор | tok/s декодирования | Статус |'
  echo '| --- | --- | --- | --- |'
  for f in "$LOGDIR"/*.log; do
    [ -e "$f" ] || continue
    local_name="$(basename "$f" .log)"
    tps="$(grep -oE 'Generation: [0-9]+[,.][0-9]+ t/s' "$f" | tail -n 1 | sed -E 's/.*: ([0-9]+)[,.]([0-9]+).*/\1.\2/')"
    rc="$(grep -oE 'RC=[0-9]+' "$f" | tail -n 1 | cut -d= -f2)"
    echo "| ${local_name%%-*} | ${local_name##*-} | ${tps:-—} | ${rc:-—} |"
  done
} > "$ROOT/results.md"
echo "OK: results in $ROOT/results.md"
