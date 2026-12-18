#!/usr/bin/env bash
set -euo pipefail

MODEL="/home/xmitsu/.ollama/models/blobs/.ollama-split-f3d91084bd1a-2968385440/model-00001-of-00002.gguf"
PORT="${PORT:-8099}"

if [[ ! -f "$MODEL" ]]; then
    echo "Model Q8_K_XL tidak ditemukan di $MODEL"
    exit 1
fi

echo "Menjalankan Qwen4-35B-A3B UD-Q8_K_XL (62.3 GB streamed via SSD mmap, IceLake AVX-512) di port $PORT..."
exec env LD_LIBRARY_PATH=/usr/local/lib/ollama /usr/local/lib/ollama/llama-server \
    -m "$MODEL" \
    --port "$PORT" \
    --path /home/xmitsu/programming/rust/llmrunner/webui \
    --threads 4 \
    --threads-batch 8 \
    --poll 100 \
    --ctx-size 2048 \
    --batch-size 128 \
    --fit off \
    --no-warmup \
    --flash-attn on \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --reasoning-budget 0 \
    "$@"
