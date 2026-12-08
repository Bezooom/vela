#!/usr/bin/env bash
# M4c: резидентная GPU-сессия. Top-1 prefill и каждого из >=8 decode-шагов совпадает
# с host `velart logits` на том же стеке; сводка содержит TTFT и tok/s;
# высокий vocab-индекс проходит границу embedding.
#
# Гейт держит 9 токенов (1 после prefill + 8 decode), потому что расхождение
# порядка истории свёртки проявляется не раньше 5-го токена.
set -euo pipefail

GPU=${1:?velart_gpu}
VELART=${2:?velart}
MODEL=${3:?model}

STEPS=9

ERR=$(mktemp)
trap 'rm -f "$ERR"' EXIT

OUT=$("$GPU" generate "$MODEL" --tokens 1,2,3,4 --last 15 --max-new "$STEPS" 2>"$ERR")
cat "$ERR"
printf '%s\n' "$OUT"

mapfile -t GPU_IDS < <(printf '%s\n' "$OUT" | awk '/^token /{print $2}')
if [ "${#GPU_IDS[@]}" -lt "$STEPS" ]; then
  echo "FAIL: expected $STEPS tokens, got ${#GPU_IDS[@]} (early EOS?)"
  exit 1
fi

# Один прогон host на всём принятом префиксе даёт top5 для позиций 3..(3+STEPS-1):
# позиция 3 предсказывает первый сгенерированный токен, позиция 3+i – токен i+1.
TOKENS="1,2,3,4"
TOKENS+=",$(IFS=,; echo "${GPU_IDS[*]}")"
HOST=$("$VELART" logits "$MODEL" --tokens "$TOKENS" --last 15 2>/dev/null || true)

for ((i = 0; i < STEPS; ++i)); do
  pos=$((3 + i))
  line=$(printf '%s\n' "$HOST" | grep "^top5 t${pos} " || true)
  if [ -z "$line" ]; then
    echo "FAIL: host top5 t${pos} not found"
    exit 1
  fi
  HOST_ID=$(printf '%s\n' "$line" | awk '{print $3}')
  if [ "$HOST_ID" != "${GPU_IDS[$i]}" ]; then
    echo "FAIL: step $((i + 1)) pos $pos: host top-1 $HOST_ID != gpu ${GPU_IDS[$i]}"
    exit 1
  fi
  echo "step $((i + 1)) pos $pos top-1 $HOST_ID ok"
done

# Граница embedding: id выше третьей четверти словаря не должен падать.
HIGH=$("$GPU" generate "$MODEL" --tokens 100000 --max-new 1 --last 15 2>/dev/null || true)
if ! printf '%s\n' "$HIGH" | grep -q '^token '; then
  echo "FAIL: high vocab id 100000 did not produce a token"
  exit 1
fi

if ! grep -q 'ttft_ms=' "$ERR"; then
  echo "FAIL: ttft_ms not reported"
  exit 1
fi
if ! grep -q 'decode_tok_s=' "$ERR"; then
  echo "FAIL: decode_tok_s not reported"
  exit 1
fi
TOK_S=$(sed -n 's/.*decode_tok_s=\([0-9.]*\).*/\1/p' "$ERR")
if ! awk -v v="$TOK_S" 'BEGIN { exit !(v > 0) }'; then
  echo "FAIL: decode_tok_s is not positive ($TOK_S)"
  exit 1
fi

# Срез 2b: чанк prefill (8 токенов) даёт те же top-1, что токен-за-токеном,
# на промпте из 33 токенов (5 чанков по 8 и хвост).
P33="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33"
C1=$("$GPU" generate "$MODEL" --tokens "$P33" --last 15 --max-new 4 --chunk 1 2>/dev/null | awk '/^token /{print $2}')
C8=$("$GPU" generate "$MODEL" --tokens "$P33" --last 15 --max-new 4 --chunk 8 2>/dev/null | awk '/^token /{print $2}')
if [ -z "$C1" ] || [ "$C1" != "$C8" ]; then
  echo "FAIL: chunk8 top-1 != chunk1 on 33 tokens"
  exit 1
fi
echo "OK: chunk8 prefill matches token path on 33 tokens"


# Срез 3: состояние SSM/KV в 4-МиБ арене даёт тот же top-1, что обычные cudaMalloc.
# Проверяем только на явно выбранной карте: пул = min(free - 1 ГиБ, demand + 1 ГиБ).
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  P4="1,2,3,4"
  A=$("$GPU" generate "$MODEL" --tokens "$P4" --last 15 --max-new 4 2>/dev/null | awk '/^token /{print $2}')
  AR=$("$GPU" generate "$MODEL" --tokens "$P4" --last 15 --max-new 4 --arena 2>/dev/null | awk '/^token /{print $2}')
  if [ -z "$A" ] || [ "$A" != "$AR" ]; then
    echo "FAIL: arena top-1 != plain on 4 tokens"
    exit 1
  fi
  echo "OK: arena matches plain path on 4 tokens"

  # Срез 3: вытеснение. Бюджет меньше demand поднимает run слоёв из pinned RAM;
  # top-1 должен совпасть с резидентной ареной, а счётчик промахов быть больше нуля.
  SMALL_ERR=$(mktemp)
  trap 'rm -f "$ERR" "$SMALL_ERR"' EXIT
  R15=$("$GPU" generate "$MODEL" --tokens "$P4" --last 15 --max-new 4 --arena 2>/dev/null |
       awk '/^token /{print $2}')
  S15=$("$GPU" generate "$MODEL" --tokens "$P4" --last 15 --max-new 4 --arena-mib 32 \
       2>"$SMALL_ERR" | awk '/^token /{print $2}')
  if ! grep -q 'arena mode=streaming' "$SMALL_ERR"; then
    echo "FAIL: --arena-mib did not enter streaming mode"
    cat "$SMALL_ERR"
    exit 1
  fi
  FAULTS=$(sed -n 's/.*arena_faults=\([0-9]*\).*/\1/p' "$SMALL_ERR")
  if [ -z "$FAULTS" ] || [ "$FAULTS" -eq 0 ]; then
    echo "FAIL: streaming arena reported no faults ($FAULTS)"
    cat "$SMALL_ERR"
    exit 1
  fi
  if [ -z "$R15" ] || [ "$R15" != "$S15" ]; then
    echo "FAIL: streaming arena top-1 != resident arena on 4 tokens"
    printf 'resident: %s\nstream:   %s\n' "$R15" "$S15"
    exit 1
  fi
  echo "OK: streaming arena matches resident path (faults=$FAULTS)"

  # Срез 4: K8/V4 не меняет top-1 на 128 токенах относительно f16 (гейт качества).
  K128=$(seq -s, 0 127)
  F16=$("$GPU" generate "$MODEL" --tokens "$K128" --max-new 8 2>/dev/null | awk '/^token /{print $2}')
  KQ=$("$GPU" generate "$MODEL" --tokens "$K128" --max-new 8 --kv k8v4 2>/dev/null | awk '/^token /{print $2}')
  if [ -z "$F16" ] || [ "$F16" != "$KQ" ]; then
    echo "FAIL: k8v4 top-1 != f16 on 128 tokens"
    exit 1
  fi
  echo "OK: k8v4 matches f16 on 128 tokens"

  # Срез 5: батч независимых последовательностей. Каждая сессия обязана совпасть
  # с одиночным прогоном; B=8 проверяется восемью копиями одного промпта.
  A_REF=$("$GPU" generate "$MODEL" --tokens 1,2,3,4 --last 15 --max-new 4 --ctx 16 \
          2>/dev/null | awk '/^token /{print $2}' | paste -sd,)
  B_REF=$("$GPU" generate "$MODEL" --tokens 5,6,7,8 --last 15 --max-new 4 --ctx 16 \
          2>/dev/null | awk '/^token /{print $2}' | paste -sd,)
  B2=$("$GPU" batch "$MODEL" --prompts "1,2,3,4|5,6,7,8" --last 15 --max-new 4 --ctx 16 \
       2>/dev/null)
  if [ -z "$A_REF" ] || [ -z "$B_REF" ]; then
    echo "FAIL: batch reference run returned no tokens"
    exit 1
  fi
  for pair in "b0:$A_REF" "b1:$B_REF"; do
    tag=${pair%%:*}
    want=${pair#*:}
    got=$(printf '%s\n' "$B2" | awk -v t="$tag" '$1==t && $2=="token"{print $3}' | paste -sd,)
    if [ "$got" != "$want" ]; then
      echo "FAIL: batch $tag tokens '$got' != single '$want'"
      exit 1
    fi
  done
  echo "OK: batch B=2 matches single runs"
  P8="1,2,3,4|1,2,3,4|1,2,3,4|1,2,3,4|1,2,3,4|1,2,3,4|1,2,3,4|1,2,3,4"
  B8=$("$GPU" batch "$MODEL" --prompts "$P8" --last 15 --max-new 4 --ctx 16 2>/dev/null)
  for b in 0 1 2 3 4 5 6 7; do
    got=$(printf '%s\n' "$B8" | awk -v t="b$b" '$1==t && $2=="token"{print $3}' | paste -sd,)
    if [ "$got" != "$A_REF" ]; then
      echo "FAIL: batch B=8 sequence b$b '$got' != single '$A_REF'"
      exit 1
    fi
  done
  echo "OK: batch B=8 matches single run on all sequences"
  ARENA=$("$GPU" batch "$MODEL" --prompts "1,2,3,4|5,6,7,8" --last 15 --max-new 4 --ctx 16 \
          --arena 2>/dev/null)
  if [ "$(printf '%s\n' "$ARENA" | awk '/token /{print $3}' | paste -sd,)" != \
       "$(printf '%s\n' "$B2" | awk '/token /{print $3}' | paste -sd,)" ]; then
    echo "FAIL: batch with arena differs from plain batch"
    exit 1
  fi
  echo "OK: batch with arena matches plain batch"
fi

echo "OK: rt session gpu"
