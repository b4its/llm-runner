# LLMRunner

Mesin inferensi ekstrem untuk **1-core / 512 MB RAM** (serta *runtime* akselerasi `mmap`/SSD *streaming* untuk model MoE besar seperti Qwen4-35B-A3B) dengan FWHT, kompresi terner ZVC, 2MB HugePages, *Raw LBA streaming* (`O_DIRECT` / `io_uring`), Pinned FP16 LoRA, DoLa, *SmartMMU* (`LD_PRELOAD`), dan *Adaptive Chain-of-Draft Proxy* (`serve`).

---

## Panduan Setup di Perangkat Baru (Fresh Clone)

Karena file biner (`.so`), hasil build (`target/`), dan bobot model (`models/`, `*.gguf`) diabaikan oleh `.gitignore`, serta beberapa skrip memiliki *path* bawaan mesin asal, ikuti langkah berikut saat meng-*clone* repositori ini di perangkat lain.

### 1. Persyaratan Sistem & Perangkat Keras
- **OS:** Linux (wajib untuk *syscall* `O_DIRECT`, `io_uring`, `madvise`, `mlock`, HugePages/THP, dan `LD_PRELOAD`).
- **Arsitektur CPU:** x86_64 (disarankan mendukung AVX2 / AVX-512 / FMA / F16C / BMI2).
  > **Catatan:** File `.cargo/config.toml` menggunakan `-C target-cpu=native`. Jangan menyalin biner hasil kompilasi dari perangkat lain yang berbeda generasi CPU—selalu kompilasi ulang di perangkat target.
- **Penyimpanan:** SSD/NVMe dengan ruang kosong cukup untuk model GGUF (13–65+ GB tergantung varian model).
- **CPU Core:** Skrip `run_qwen4_35b_turbo.sh` mem-pin thread ke core `0-3` (`--threads 4 --cpu-range 0-3`). Sesuaikan argumen tersebut jika perangkat memiliki jumlah core berbeda.

---

### 2. Dependensi Build & Toolchain

1. **Rust Toolchain (Edition 2024)**
   Pastikan `rustc` dan `cargo` versi terbaru sudah terpasang (mendukung `edition = "2024"`, minimal Rust 1.85+):
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   rustup update stable
   ```

2. **Komponen `llvm-tools` (Opsional, untuk Build PGO)**
   Dibutuhkan oleh `build_pgo.sh` untuk menjalankan `llvm-profdata`:
   ```bash
   rustup component add llvm-tools
   ```
   *(Jika tidak terpasang, `build_pgo.sh` akan otomatis fallback ke `cargo build --release` biasa.)*

3. **Clang & LLD (Untuk `libsmart_mmu.so` dan `libvk_preload.so`)**
   Dibutuhkan untuk mengompilasi pustaka `LD_PRELOAD` C:
   ```bash
   # Debian/Ubuntu
   sudo apt update && sudo apt install -y clang lld build-essential

   # Arch Linux
   sudo pacman -S clang lld base-devel
   ```

---

### 3. Dependensi Runtime (Jika Menjalankan Model GGUF / Skrip `run_*.sh`)

Jika Anda hanya ingin menjalankan *benchmark* sintetis internal (`cargo run --release`) atau *unit/integration test* (`cargo test`), dependensi di bawah ini **tidak wajib**. Namun, untuk menjalankan model GGUF dengan skrip yang tersedia:

- **Ollama & `llama-server` + `libggml-base.so.1`**
  - Skrip `run_qwen4_35b_turbo.sh` dan `run_qwen4_35b_q8_ssd.sh` memanggil `/usr/local/lib/ollama/llama-server` dengan `LD_LIBRARY_PATH=/usr/local/lib/ollama`.
  - Subperintah `llmrunner optimize-gguf` memuat `/usr/local/lib/ollama/libggml-base.so.1` secara dinamis.
  - Skrip `run_qwen4_fast.sh` menggunakan CLI `ollama` (`ollama serve`, `ollama create`, `ollama run`) bersama `Modelfile.qwen4-fast`.

  Pastikan Ollama terpasang (dan library `llama-server` / `libggml-base.so.1` tersedia di `/usr/local/lib/ollama`, atau sesuaikan path pada skrip jika lokasi instalasinya berbeda):
  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  ```

---

### 4. Langkah Build Setelah Clone

```bash
git clone <url-repositori> llmrunner
cd llmrunner
```

#### A. Build Standar (Release)
```bash
cargo build --release
```

#### B. Build `libsmart_mmu.so` (SmartMMU `LD_PRELOAD`)
```bash
clang -fuse-ld=lld -O3 -shared -fPIC -Wall -Wextra -Werror smart_mmu.c -o libsmart_mmu.so
```

#### C. (Opsional) Build `libvk_preload.so` (Vulkan Backend Preload)
```bash
clang -O3 -shared -fPIC vk_preload.c -o libvk_preload.so -ldl
```

#### D. (Opsional) Build dengan PGO (Profile-Guided Optimization)
Skrip `build_pgo.sh` akan otomatis membangun `libsmart_mmu.so`, melakukan instrumentasi PGO, menjalankan profil, dan menghasilkan biner final di `target/release/llmrunner`:
```bash
./build_pgo.sh
```

---

### 5. Menyiapkan File Model (`.gguf`)

Folder `models/` tidak ikut terunggah ke Git. Buat direktori `models/` dan letakkan file GGUF yang diinginkan di dalamnya:

```bash
mkdir -p models
```

Skrip `run_qwen4_35b_turbo.sh` mencari salah satu file berikut secara berurutan:
1. `models/Qwen4-35B-A3B-MaxIQ.gguf`
2. `models/Qwen4-35B-A3B-TurboIQ.gguf`
3. `models/Qwen4-35B-A3B-MaxPerf.gguf`

#### Catatan Path Hardcoded dari Perangkat Asal
Beberapa skrip dan nilai default di `src/main.rs` masih mengarah ke path `/home/xmitsu/...`. Di perangkat baru, **gunakan argumen CLI atau environment variable** agar tidak gagal mencari file:

- **`run_qwen4_35b_turbo.sh`**:
  Set `PLE_SHARD` jika Anda memiliki file shard PLE terpisah (jika tidak ada atau path tidak valid, argumen `--ple` otomatis dilewati):
  ```bash
  PORT=8099 CTX_SIZE=4096 REASONING_BUDGET=640 ./run_qwen4_35b_turbo.sh
  # Atau dengan PLE shard kustom:
  PLE_SHARD=/path/ke/model-00002-of-00002.gguf ./run_qwen4_35b_turbo.sh
  ```
- **`run_qwen4_35b_q8_ssd.sh`**:
  Edit variabel `MODEL` dan `--path .../webui` di dalam skrip agar sesuai dengan lokasi model Ollama dan direktori repo di perangkat baru.
- **Subperintah `llmrunner`**:
  Selalu berikan path file secara eksplisit sebagai argumen:
  ```bash
  # Benchmark sintetis (tanpa file model eksternal)
  ./target/release/llmrunner

  # Prewarm & cache plan madvise
  ./target/release/llmrunner prewarm /path/ke/model.gguf /tmp/qwen4_madv_plan.bin
  ./target/release/llmrunner prewarm-exps /path/ke/model.gguf

  # Benchmark tensor GGUF nyata
  ./target/release/llmrunner qwen4-bench /path/ke/model.gguf

  # Adaptive proxy server
  ./target/release/llmrunner serve 127.0.0.1:8099 127.0.0.1:8199

  # Surgical GGUF Optimizer
  ./target/release/llmrunner optimize-gguf <base.gguf> <shard0.gguf> <shard1.gguf> <output.gguf>
  ```

---

### 6. Verifikasi Instalasi

Jalankan test dan benchmark sintetis untuk memastikan seluruh komponen Rust dan SIMD di perangkat baru berjalan normal:

```bash
cargo test
cargo run --release
```

*(Opsional)* Jika ingin memanfaatkan 2MB HugePages secara penuh pada engine LBA, pastikan kernel memiliki alokasi HugePages atau Transparent Huge Pages (`THP`) aktif.
