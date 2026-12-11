#!/usr/bin/env bash
# Срез 7: спекулятивный prompt-lookup декод не меняет распределение:
# greedy-токены обязаны совпасть с прогоном без --spec.
set -u
BIN=${1:?usage: test_spec.sh velart_gpu model.gguf}
MODEL=${2:?usage: test_spec.sh velart_gpu model.gguf}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

check_prompt() {
    local tokens=$1
    local tag=$2
    local spec=${3:-7}
    local ctx=${4:-64}
    local maxnew=${5:-32}
    if ! "$BIN" generate "$MODEL" --tokens "$tokens" --max-new "$maxnew" --ctx "$ctx" \
            > "$TMP/$tag.base" 2> /dev/null; then
        echo "FAIL: baseline generate failed ($tag)"
        exit 1
    fi
    if ! "$BIN" generate "$MODEL" --tokens "$tokens" --max-new "$maxnew" --ctx "$ctx" \
            --spec "$spec" > "$TMP/$tag.spec" 2> "$TMP/$tag.err"; then
        echo "FAIL: speculative generate failed ($tag)"
        exit 1
    fi
    grep -Eq 'spec rounds=[1-9]' "$TMP/$tag.err" || { echo "FAIL: no spec rounds ($tag)"; exit 1; }
    grep -Eq 'accepted=[1-9]' "$TMP/$tag.err" || { echo "FAIL: nothing accepted ($tag)"; exit 1; }
    awk '{print $2}' "$TMP/$tag.base" > "$TMP/$tag.a"
    awk '{print $2}' "$TMP/$tag.spec" > "$TMP/$tag.b"
    if ! diff -q "$TMP/$tag.a" "$TMP/$tag.b" > /dev/null; then
        echo "FAIL: speculative tokens differ from greedy baseline ($tag)"
        diff "$TMP/$tag.a" "$TMP/$tag.b" | head
        exit 1
    fi
}

check_prompt "1,2,3,4" p1
check_prompt "5,6,7,8" p2
P4=""
for _ in $(seq 1 300); do P4+="1,2,3,4,"; done
P4=${P4%,}
check_prompt "$P4" p4 4 2048 24
echo "OK: speculative tokens match greedy on two prompts, drafts accepted"
