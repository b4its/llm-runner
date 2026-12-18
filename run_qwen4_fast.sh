#!/usr/bin/env bash
set -euo pipefail

export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1

if ! pgrep -x ollama >/dev/null 2>&1; then
    echo "Memulai ollama serve dengan Flash Attention + KV Cache Q8_0..."
    nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
    sleep 2
fi

if ! ollama list | grep -q "^qwen4-fast"; then
    echo "Membuat profil qwen4-fast (tanpa duplikasi blob 62 GB)..."
    ollama create qwen4-fast -f "$(dirname "$0")/Modelfile.qwen4-fast"
fi

exec ollama run qwen4-fast "$@"
