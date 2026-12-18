#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$DIR/models/Qwen4-35B-A3B-MaxIQ.gguf" ]]; then
    MODEL="$DIR/models/Qwen4-35B-A3B-MaxIQ.gguf"
elif [[ -f "$DIR/models/Qwen4-35B-A3B-TurboIQ.gguf" ]]; then
    MODEL="$DIR/models/Qwen4-35B-A3B-TurboIQ.gguf"
else
    MODEL="$DIR/models/Qwen4-35B-A3B-MaxPerf.gguf"
fi

PLE_SHARD="${PLE_SHARD:-/home/xmitsu/.ollama/models/blobs/.ollama-split-f3d91084bd1a-2968385440/model-00002-of-00002.gguf}"
MMU_SO="$DIR/libsmart_mmu.so"
RUNNER_BIN="$DIR/target/release/llmrunner"
MADV_PLAN="/tmp/qwen4_madv_plan.bin"
PORT="${PORT:-8099}"

if [[ ! -f "$MODEL" ]]; then
    echo "Model tidak ditemukan di $MODEL"
    exit 1
fi

if [[ ( ! -f "$MMU_SO" || "$DIR/smart_mmu.c" -nt "$MMU_SO" ) && -f "$DIR/smart_mmu.c" ]] && command -v clang >/dev/null 2>&1; then
    clang -fuse-ld=lld -O3 -shared -fPIC -Wall -Wextra -Werror "$DIR/smart_mmu.c" -o "$MMU_SO"
fi

if [[ ! -x "$RUNNER_BIN" ]]; then
    (cd "$DIR" && cargo build --release --quiet)
fi

PREWARM_ASYNC="${PREWARM_ASYNC:-0}"
if [[ -x "$RUNNER_BIN" ]]; then
    "$RUNNER_BIN" prewarm "$MODEL" "$MADV_PLAN"
    if [[ "$PREWARM_ASYNC" != "1" ]]; then
        "$RUNNER_BIN" prewarm-exps "$MODEL"
    fi
fi

PLE_ARGS=()
if [[ -f "$PLE_SHARD" ]]; then
    PLE_ARGS=(--ple "$PLE_SHARD" --lazy-mode on)
fi

REASONING_BUDGET="${REASONING_BUDGET:-640}"
CTX_SIZE="${CTX_SIZE:-4096}"
INNER_PORT="${INNER_PORT:-$((PORT + 100))}"

echo "Menjalankan $(basename "$MODEL") (4-Core Strict + Poll50 + SmartMMU + Q8_0 PLE + MinCore Prewarm + 3-Tier Router) di http://127.0.0.1:$PORT..."

LLAMA_PID=""
PROXY_PID=""
PREWARM_PID=""
cleanup() {
    kill ${PROXY_PID:-} ${PREWARM_PID:-} ${LLAMA_PID:-} 2>/dev/null || true
}
trap cleanup EXIT INT TERM

env \
    LD_LIBRARY_PATH=/usr/local/lib/ollama \
    ${MMU_SO:+LD_PRELOAD="$MMU_SO"} \
    LLM_MADV_PLAN="$MADV_PLAN" \
    LLM_EXPS_RANDOM=1 \
    /usr/local/lib/ollama/llama-server \
    -m "$MODEL" \
    "${PLE_ARGS[@]}" \
    --host 127.0.0.1 \
    --port "$INNER_PORT" \
    --path "$DIR/webui" \
    --threads 4 \
    --cpu-range 0-3 \
    --cpu-strict 1 \
    --threads-batch 4 \
    --cpu-range-batch 0-3 \
    --cpu-strict-batch 1 \
    --prio 1 \
    --prio-batch 1 \
    --poll 50 \
    --poll-batch 50 \
    --parallel 1 \
    --ctx-size "$CTX_SIZE" \
    --batch-size 1024 \
    --ubatch-size 512 \
    --ctx-checkpoints 2 \
    --cache-ram 256 \
    --fit off \
    --no-repack \
    --no-warmup \
    --no-reasoning-preserve \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --reasoning-budget "$REASONING_BUDGET" \
    --spec-type none \
    "$@" &
LLAMA_PID=$!

if [[ -x "$RUNNER_BIN" && "$PREWARM_ASYNC" == "1" ]]; then
    nice -n 10 "$RUNNER_BIN" prewarm-exps "$MODEL" >/dev/null 2>&1 &
    PREWARM_PID=$!
fi

"$RUNNER_BIN" serve "127.0.0.1:$PORT" "127.0.0.1:$INNER_PORT" &
PROXY_PID=$!

wait "$LLAMA_PID"
