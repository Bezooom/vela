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
echo "OK: rt session gpu"
