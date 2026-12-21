#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

PGO_DIR="$DIR/target/pgo-data"
MODEL="$DIR/model/DeepSeek-V4.1-Flash-1017-abliterated-00001-of-00007.gguf"
MADV_PLAN="/tmp/deepseek_v41_madv_plan.bin"

if [[ -f "$DIR/smart_mmu.c" ]] && command -v clang >/dev/null 2>&1; then
    echo "[1/5] Membangun libsmart_mmu.so (clang + lld)..."
    clang -fuse-ld=lld -O3 -shared -fPIC -Wall -Wextra -Werror "$DIR/smart_mmu.c" -o "$DIR/libsmart_mmu.so"
fi

SYSROOT="$(rustc --print sysroot)"
PROFDATA="$(find "$SYSROOT" -name 'llvm-profdata*' 2>/dev/null | head -n 1 || true)"

if [[ -z "$PROFDATA" ]]; then
    echo "llvm-tools tidak ditemukan di sysroot ($SYSROOT); menjalankan build release standar..."
    exec cargo build --release
fi

rm -rf "$PGO_DIR" && mkdir -p "$PGO_DIR"

echo "[2/5] Kompilasi instrumentasi PGO (target-cpu=native + fat LTO)..."
RUSTFLAGS="-C target-cpu=native -C profile-generate=$PGO_DIR" cargo build --release --quiet

echo "[3/5] Mengumpulkan profil eksekusi (llmrunner + DeepSeek-V4.1 prewarm)..."
"$DIR/target/release/llmrunner" >/dev/null
if [[ -f "$MODEL" ]]; then
    "$DIR/target/release/llmrunner" prewarm "$MODEL" "$MADV_PLAN" >/dev/null
fi

echo "[4/5] Menggabungkan profil LLVM..."
"$PROFDATA" merge -o "$PGO_DIR/merged.profdata" "$PGO_DIR"/*.profraw

echo "[5/5] Kompilasi final PGO release..."
RUSTFLAGS="-C target-cpu=native -C profile-use=$PGO_DIR/merged.profdata -C llvm-args=-pgo-warn-missing-function" \
    cargo build --release --quiet
echo "Build PGO selesai: $DIR/target/release/llmrunner"
