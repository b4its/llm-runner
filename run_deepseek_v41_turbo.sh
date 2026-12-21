#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-$DIR/model/DeepSeek-V4.1-Flash-1017-abliterated-00001-of-00007.gguf}"
MMU_SO="$DIR/libsmart_mmu.so"
RUNNER_BIN="$DIR/target/release/llmrunner"
MADV_PLAN="/tmp/deepseek_v41_madv_plan.bin"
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

if [[ -x "$RUNNER_BIN" ]]; then
    "$RUNNER_BIN" prewarm "$MODEL" "$MADV_PLAN"
fi

# Auto-detect rotational storage (HDD ROTA=1 vs SSD/NVMe ROTA=0) so we don't force 4KB random seeks on HDD
if [[ -z "${LLM_EXPS_RANDOM:-}" ]]; then
    REAL_MODEL="$(readlink -f "$MODEL")"
    BLK_DEV="$(df -P "$REAL_MODEL" | awk 'NR==2{print $1}' | sed 's/[0-9]*$//; s|^/dev/||')"
    ROTA="$(cat "/sys/block/$BLK_DEV/queue/rotational" 2>/dev/null || echo 0)"
    if [[ "$ROTA" == "1" ]]; then
        LLM_EXPS_RANDOM=0
    else
        LLM_EXPS_RANDOM=1
    fi
fi

GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
if [[ "$GOV" == "powersave" ]]; then
    echo "[Tip] CPU governor saat ini '$GOV'. Untuk kecepatan maksimum jalankan: sudo cpupower frequency-set -g performance"
fi

REASONING_BUDGET="${REASONING_BUDGET:-256}"
CTX_SIZE="${CTX_SIZE:-8192}"
INNER_PORT="${INNER_PORT:-$((PORT + 100))}"

# Distribusi CPU optimal i7-12700F tanpa menyentuh GPU/RTX (--n-gpu-layers 0):
# - Decode (--threads 8, mask 0x5555): 8 P-core fisik 4.8-4.9 GHz (tanpa stall barrier dari E-core 3.6 GHz)
# - Prefill (--threads-batch 16, mask 0xFFFF): seluruh 16 thread P-core untuk matmul batch maksimum
# - E-core 16-19 dibiarkan bebas untuk thread I/O kernel & page-fault HDD + proxy llmrunner serve
echo "Menjalankan DeepSeek-V4.1-Flash-1017-abliterated (8 P-Core Decode / 16T Prefill · ROTA_RANDOM=$LLM_EXPS_RANDOM · Poll25 · SmartMMU · Q8_0 KV · WebUI) di http://127.0.0.1:$PORT..."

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
    LLM_EXPS_RANDOM="$LLM_EXPS_RANDOM" \
    /usr/local/lib/ollama/llama-server \
    -m "$MODEL" \
    --host 127.0.0.1 \
    --port "$INNER_PORT" \
    --path "$DIR/webui" \
    --n-gpu-layers 0 \
    --threads 8 \
    --cpu-mask 0x5555 \
    --cpu-strict 1 \
    --threads-batch 16 \
    --cpu-mask-batch 0xFFFF \
    --cpu-strict-batch 1 \
    --prio 1 \
    --prio-batch 1 \
    --poll 25 \
    --poll-batch 25 \
    --parallel 1 \
    --ctx-size "$CTX_SIZE" \
    --batch-size 2048 \
    --ubatch-size 512 \
    --ctx-checkpoints 4 \
    --cache-ram 2048 \
    --fit off \
    --no-repack \
    --no-warmup \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --reasoning-budget "$REASONING_BUDGET" \
    --spec-type none \
    "$@" &
LLAMA_PID=$!

"$RUNNER_BIN" serve "127.0.0.1:$PORT" "127.0.0.1:$INNER_PORT" &
PROXY_PID=$!

if [[ -x "$RUNNER_BIN" ]]; then
    (
        while kill -0 "$LLAMA_PID" 2>/dev/null; do
            if curl -sf "http://127.0.0.1:$INNER_PORT/health" >/dev/null 2>&1; then
                if command -v ionice >/dev/null 2>&1; then
                    exec ionice -c 3 nice -n 15 "$RUNNER_BIN" prewarm-exps "$MODEL" >/dev/null 2>&1
                else
                    exec nice -n 15 "$RUNNER_BIN" prewarm-exps "$MODEL" >/dev/null 2>&1
                fi
            fi
            sleep 2
        done
    ) &
    PREWARM_PID=$!
fi

wait "$LLAMA_PID"
