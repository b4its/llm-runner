#!/usr/bin/env bash
set -euo pipefail

export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1

if ! pgrep -x ollama >/dev/null 2>&1; then
    echo "Memulai ollama serve (CPU-only / Flash Attention + KV Cache Q8_0)..."
    nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
    sleep 2
fi

if ! ollama list | grep -q "^deepseek-v41-fast"; then
    echo "Membuat profil deepseek-v41-fast (tanpa duplikasi blob 347 GB)..."
    ollama create deepseek-v41-fast -f "$(dirname "$0")/Modelfile.deepseek-v41-fast"
fi

exec ollama run deepseek-v41-fast "$@"
