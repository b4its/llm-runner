#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MAX_MADV_RANGES 16384
#define MAX_MODEL_SHARDS 16
#define MIN_MODEL_MAP_BYTES (256ULL << 20)

struct madv_range {
    uint64_t ino;
    uint64_t file_offset;
    uint64_t len;
    uint64_t hot;
};

struct model_shard {
    uintptr_t base;
    uint64_t len;
    uint64_t file_off;
    uint64_t ino;
    int fd;
};

static struct madv_range g_ranges[MAX_MADV_RANGES];
static uint64_t g_range_count = 0;
static int g_plan_loaded = 0;
static int g_plan_lock = 0;

static struct model_shard g_shards[MAX_MODEL_SHARDS];
static uint32_t g_shard_count = 0;
static int g_shard_lock = 0;

static uintptr_t g_ple_base = 0;
static uint64_t g_ple_len = 0;
static int g_ple_fd = -1;

static int g_exps_random = -1;
static int g_guard_started = 0;

static int is_exps_random_enabled(void) {
    int v = __atomic_load_n(&g_exps_random, __ATOMIC_RELAXED);
    if (v < 0) {
        const char *env = getenv("LLM_EXPS_RANDOM");
        // Default ON (1) to stop 256KB kernel readahead from polluting page cache across sparse MoE experts.
        v = (env && env[0] == '0') ? 0 : 1;
        __atomic_store_n(&g_exps_random, v, __ATOMIC_RELAXED);
    }
    return v;
}

static int is_ple_fd(int fd) {
    char proc_path[64];
    char link_buf[512];
    snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(proc_path, link_buf, sizeof(link_buf) - 1);
    if (n <= 0) {
        return 0;
    }
    link_buf[n] = '\0';
    return strstr(link_buf, "model-00002") != NULL
        || strstr(link_buf, "-00002-of-") != NULL
        || strstr(link_buf, "sha256-342b6ee30a33f02fcef1d261ec7e700907f8b114370ebe90c228339f686a8c1b") != NULL
        || strstr(link_buf, "ple") != NULL
        || strstr(link_buf, "PLE") != NULL
        || strstr(link_buf, "per_layer") != NULL;
}

static uint64_t read_meminfo_field_kb(const char *field) {
    int fd = (int)syscall(SYS_openat, AT_FDCWD, "/proc/meminfo", O_RDONLY, 0);
    if (fd < 0) {
        return 0;
    }
    char buf[1536];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) {
        return 0;
    }
    buf[n] = '\0';
    const char *p = strstr(buf, field);
    if (!p) {
        return 0;
    }
    p += strlen(field);
    while (*p == ' ' || *p == '\t') {
        p++;
    }
    return (uint64_t)strtoull(p, NULL, 10);
}

static void load_madv_plan_once(void) {
    if (__atomic_load_n(&g_plan_loaded, __ATOMIC_ACQUIRE) != 0) {
        return;
    }
    while (__atomic_exchange_n(&g_plan_lock, 1, __ATOMIC_ACQUIRE) != 0) {
    }
    if (__atomic_load_n(&g_plan_loaded, __ATOMIC_RELAXED) == 0) {
        const char *path = getenv("LLM_MADV_PLAN");
        if (!path || !path[0]) {
            path = "/tmp/deepseek_v41_madv_plan.bin";
        }
        int fd = (int)syscall(SYS_openat, AT_FDCWD, path, O_RDONLY, 0);
        if (fd >= 0) {
            char hdr[24];
            ssize_t n = read(fd, hdr, sizeof(hdr));
            if (n == 24 && hdr[0] == 'M' && hdr[1] == 'A' && hdr[2] == 'D' && hdr[3] == 'V') {
                uint32_t ver = 0;
                uint64_t cnt = 0;
                __builtin_memcpy(&ver, hdr + 4, 4);
                __builtin_memcpy(&cnt, hdr + 16, 8);
                if (cnt > MAX_MADV_RANGES) {
                    cnt = MAX_MADV_RANGES;
                }
                if (ver == 2) {
                    ssize_t need = (ssize_t)(cnt * sizeof(struct madv_range));
                    char *dst = (char *)g_ranges;
                    ssize_t got = 0;
                    while (got < need) {
                        ssize_t r = read(fd, dst + got, (size_t)(need - got));
                        if (r <= 0) {
                            break;
                        }
                        got += r;
                    }
                    g_range_count = (uint64_t)(got / (ssize_t)sizeof(struct madv_range));
                } else if (ver == 1) {
                    struct v1_range {
                        uint64_t file_offset;
                        uint64_t len;
                        uint64_t hot;
                    } tmp[256];
                    uint64_t loaded = 0;
                    while (loaded < cnt) {
                        uint64_t batch = cnt - loaded;
                        if (batch > 256) {
                            batch = 256;
                        }
                        ssize_t need = (ssize_t)(batch * sizeof(struct v1_range));
                        ssize_t r = read(fd, tmp, (size_t)need);
                        if (r <= 0) {
                            break;
                        }
                        uint64_t got_cnt = (uint64_t)(r / (ssize_t)sizeof(struct v1_range));
                        for (uint64_t i = 0; i < got_cnt; i++) {
                            g_ranges[loaded + i].ino = 0;
                            g_ranges[loaded + i].file_offset = tmp[i].file_offset;
                            g_ranges[loaded + i].len = tmp[i].len;
                            g_ranges[loaded + i].hot = tmp[i].hot;
                        }
                        loaded += got_cnt;
                        if (got_cnt < batch) {
                            break;
                        }
                    }
                    g_range_count = loaded;
                }
            }
            close(fd);
        }
        __atomic_store_n(&g_plan_loaded, 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_plan_lock, 0, __ATOMIC_RELEASE);
}

static void reclaim_cold_sparse_ranges(int aggressive) {
    int pfd = __atomic_load_n(&g_ple_fd, __ATOMIC_ACQUIRE);
    if (pfd >= 0) {
        // Evict clean 103 GiB PLE shard pages from OS page cache so it never starves MoE weights.
        syscall(SYS_fadvise64, pfd, (long long)0, (long long)0, POSIX_FADV_DONTNEED);
    }

    uint32_t sc = __atomic_load_n(&g_shard_count, __ATOMIC_ACQUIRE);
    for (uint32_t s = 0; s < sc; s++) {
        uintptr_t base_ptr = g_shards[s].base;
        uint64_t len = g_shards[s].len;
        uint64_t map_start = g_shards[s].file_off;
        uint64_t ino = g_shards[s].ino;
        if (base_ptr == 0 || len == 0) {
            continue;
        }
        uint64_t map_end = map_start + len;

        for (uint64_t i = 0; i < g_range_count; i++) {
            if (g_ranges[i].hot) {
                continue;
            }
            if (g_ranges[i].ino != 0 && g_ranges[i].ino != ino) {
                continue;
            }
            uint64_t r_start = g_ranges[i].file_offset;
            uint64_t r_end = r_start + g_ranges[i].len;
            uint64_t lo = r_start > map_start ? r_start : map_start;
            uint64_t hi = r_end < map_end ? r_end : map_end;
            if (hi <= lo) {
                continue;
            }
            uint64_t page_lo = (lo + 4095ULL) & ~4095ULL;
            uint64_t page_hi = hi & ~4095ULL;
            if (page_hi > page_lo) {
                void *addr = (void *)(base_ptr + (size_t)(page_lo - map_start));
                size_t sz = (size_t)(page_hi - page_lo);
                syscall(SYS_madvise, addr, sz, aggressive ? MADV_DONTNEED : MADV_COLD);
            }
        }
    }
}

static void *memory_guard_thread(void *arg) {
    (void)arg;
    for (;;) {
        usleep(1000000);
        // Check MemAvailable (not MemFree, which Linux keeps low via useful page cache).
        // Only reclaim cold/PLE pages when actual available RAM drops below 1.5 GiB.
        uint64_t avail_kb = read_meminfo_field_kb("MemAvailable:");
        if (avail_kb == 0) {
            avail_kb = read_meminfo_field_kb("MemFree:");
        }
        if (avail_kb > 0 && avail_kb < (1536ULL << 10)) {
            reclaim_cold_sparse_ranges(avail_kb < (768ULL << 10));
            sleep(2);
        }
    }
    return NULL;
}

static void start_memory_guard_once(void) {
    if (__atomic_exchange_n(&g_guard_started, 1, __ATOMIC_ACQ_REL) == 0) {
        pthread_t th;
        pthread_attr_t attr;
        if (pthread_attr_init(&attr) == 0) {
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            (void)pthread_create(&th, &attr, memory_guard_thread, NULL);
            pthread_attr_destroy(&attr);
        }
    }
}

static void enforce_plan_on_model_mapping(uintptr_t base_ptr, size_t len, uint64_t map_start, uint64_t ino) {
    load_madv_plan_once();
    if (is_exps_random_enabled()) {
        syscall(SYS_madvise, (void *)base_ptr, len, MADV_RANDOM);
    } else {
        syscall(SYS_madvise, (void *)base_ptr, len, MADV_NORMAL);
    }
    if (g_range_count == 0) {
        return;
    }
    uint64_t map_end = map_start + (uint64_t)len;
    for (uint64_t i = 0; i < g_range_count; i++) {
        if (g_ranges[i].ino != 0 && g_ranges[i].ino != ino) {
            continue;
        }
        uint64_t r_start = g_ranges[i].file_offset;
        uint64_t r_end = r_start + g_ranges[i].len;
        uint64_t lo = r_start > map_start ? r_start : map_start;
        uint64_t hi = r_end < map_end ? r_end : map_end;
        if (hi <= lo) {
            continue;
        }
        uint64_t page_lo = (lo + 4095ULL) & ~4095ULL;
        uint64_t page_hi = hi & ~4095ULL;
        if (page_hi > page_lo) {
            void *addr = (void *)(base_ptr + (size_t)(page_lo - map_start));
            size_t sz = (size_t)(page_hi - page_lo);
            int adv = g_ranges[i].hot ? MADV_WILLNEED : MADV_RANDOM;
            syscall(SYS_madvise, addr, sz, adv);
        }
    }
    start_memory_guard_once();
}

static void register_model_shard(uintptr_t base, size_t len, uint64_t offset, uint64_t ino, int fd) {
    while (__atomic_exchange_n(&g_shard_lock, 1, __ATOMIC_ACQUIRE) != 0) {
    }
    uint32_t sc = __atomic_load_n(&g_shard_count, __ATOMIC_RELAXED);
    int updated = 0;
    for (uint32_t i = 0; i < sc; i++) {
        if (g_shards[i].ino == ino && g_shards[i].file_off == offset) {
            g_shards[i].base = base;
            g_shards[i].len = (uint64_t)len;
            g_shards[i].fd = fd;
            updated = 1;
            break;
        }
    }
    if (!updated && sc < MAX_MODEL_SHARDS) {
        g_shards[sc].base = base;
        g_shards[sc].len = (uint64_t)len;
        g_shards[sc].file_off = offset;
        g_shards[sc].ino = ino;
        g_shards[sc].fd = fd;
        __atomic_store_n(&g_shard_count, sc + 1, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_shard_lock, 0, __ATOMIC_RELEASE);
}

static void apply_smart_madvise(void *ret, size_t len, int prot, int flags, int fd, uint64_t offset) {
    if (ret == MAP_FAILED) {
        return;
    }
    if ((flags & MAP_ANONYMOUS) != 0) {
        if ((prot & PROT_WRITE) != 0 && len >= (2ULL << 20)) {
            syscall(SYS_madvise, ret, len, MADV_HUGEPAGE);
        }
        return;
    }
    if (fd >= 0 && len >= MIN_MODEL_MAP_BYTES) {
        struct stat st;
        uint64_t ino = (fstat(fd, &st) == 0) ? (uint64_t)st.st_ino : 0;
        if (is_ple_fd(fd)) {
            __atomic_store_n(&g_ple_fd, fd, __ATOMIC_RELEASE);
            __atomic_store_n(&g_ple_len, (uint64_t)len, __ATOMIC_RELEASE);
            __atomic_store_n(&g_ple_base, (uintptr_t)ret, __ATOMIC_RELEASE);
            syscall(SYS_madvise, ret, len, MADV_RANDOM);
            syscall(SYS_fadvise64, fd, (long long)0, (long long)0, POSIX_FADV_RANDOM);
            start_memory_guard_once();
        } else {
            register_model_shard((uintptr_t)ret, len, offset, ino, fd);
            enforce_plan_on_model_mapping((uintptr_t)ret, len, offset, ino);
        }
    }
}

static int is_in_range(const void *addr, uintptr_t base, uint64_t mlen) {
    if (base == 0 || mlen == 0) {
        return 0;
    }
    uintptr_t a = (uintptr_t)addr;
    return a >= base && a < (base + mlen);
}

static int is_ple_mapping_advise(const void *addr) {
    return is_in_range(
        addr,
        __atomic_load_n(&g_ple_base, __ATOMIC_ACQUIRE),
        __atomic_load_n(&g_ple_len, __ATOMIC_ACQUIRE)
    );
}

static int find_shard_for_advise(const void *addr, size_t len, struct model_shard *out) {
    if (len < (64ULL << 20)) {
        return 0;
    }
    uint32_t sc = __atomic_load_n(&g_shard_count, __ATOMIC_ACQUIRE);
    for (uint32_t i = 0; i < sc; i++) {
        if (is_in_range(addr, g_shards[i].base, g_shards[i].len)) {
            *out = g_shards[i];
            return 1;
        }
    }
    return 0;
}

static int is_registered_model_fd(int fd) {
    if (fd < 0) {
        return 0;
    }
    uint32_t sc = __atomic_load_n(&g_shard_count, __ATOMIC_ACQUIRE);
    for (uint32_t i = 0; i < sc; i++) {
        if (g_shards[i].fd == fd) {
            return 1;
        }
    }
    return 0;
}

void *mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
    int effective_flags = flags;
    if (fd >= 0 && length >= MIN_MODEL_MAP_BYTES) {
        // Strip MAP_POPULATE so the kernel does not synchronously fault 40-103 GB shards into RAM
        // before enforce_plan_on_model_mapping() isolates hot backbone vs sparse experts.
        effective_flags &= ~MAP_POPULATE;
    }
    void *ret = (void *)syscall(SYS_mmap, addr, length, prot, effective_flags, fd, (long long)offset);
    apply_smart_madvise(ret, length, prot, effective_flags, fd, (uint64_t)offset);
    return ret;
}

void *mmap64(void *addr, size_t length, int prot, int flags, int fd, off64_t offset) {
    int effective_flags = flags;
    if (fd >= 0 && length >= MIN_MODEL_MAP_BYTES) {
        effective_flags &= ~MAP_POPULATE;
    }
    void *ret = (void *)syscall(SYS_mmap, addr, length, prot, effective_flags, fd, (long long)offset);
    apply_smart_madvise(ret, length, prot, effective_flags, fd, (uint64_t)offset);
    return ret;
}

int madvise(void *addr, size_t length, int advice) {
    if ((advice == MADV_WILLNEED || advice == MADV_SEQUENTIAL) && is_ple_mapping_advise(addr)) {
        syscall(SYS_madvise, addr, length, MADV_RANDOM);
        return 0;
    }
    struct model_shard shard;
    if ((advice == MADV_WILLNEED || advice == MADV_SEQUENTIAL) && find_shard_for_advise(addr, length, &shard)) {
        enforce_plan_on_model_mapping(shard.base, (size_t)shard.len, shard.file_off, shard.ino);
        return 0;
    }
    long r = syscall(SYS_madvise, addr, length, advice);
    if (r < 0) {
        errno = (int)(-r);
        return -1;
    }
    return 0;
}

int posix_madvise(void *addr, size_t length, int advice) {
    if ((advice == POSIX_MADV_WILLNEED || advice == POSIX_MADV_SEQUENTIAL) && is_ple_mapping_advise(addr)) {
        syscall(SYS_madvise, addr, length, MADV_RANDOM);
        return 0;
    }
    struct model_shard shard;
    if ((advice == POSIX_MADV_WILLNEED || advice == POSIX_MADV_SEQUENTIAL) && find_shard_for_advise(addr, length, &shard)) {
        enforce_plan_on_model_mapping(shard.base, (size_t)shard.len, shard.file_off, shard.ino);
        return 0;
    }
    long r = syscall(SYS_madvise, addr, length, advice);
    return r < 0 ? (int)(-r) : 0;
}

int posix_fadvise(int fd, off_t offset, off_t len, int advice) {
    int pfd = __atomic_load_n(&g_ple_fd, __ATOMIC_ACQUIRE);
    if (fd >= 0 && fd == pfd && (advice == POSIX_FADV_SEQUENTIAL || advice == POSIX_FADV_WILLNEED)) {
        return 0;
    }
    if (is_registered_model_fd(fd) && (advice == POSIX_FADV_SEQUENTIAL || advice == POSIX_FADV_WILLNEED)) {
        if (len == 0 || (uint64_t)len >= (64ULL << 20)) {
            return 0;
        }
    }
    long r = syscall(SYS_fadvise64, fd, (long long)offset, (long long)len, advice);
    return r < 0 ? (int)(-r) : 0;
}

int posix_fadvise64(int fd, off64_t offset, off64_t len, int advice) {
    int pfd = __atomic_load_n(&g_ple_fd, __ATOMIC_ACQUIRE);
    if (fd >= 0 && fd == pfd && (advice == POSIX_FADV_SEQUENTIAL || advice == POSIX_FADV_WILLNEED)) {
        return 0;
    }
    if (is_registered_model_fd(fd) && (advice == POSIX_FADV_SEQUENTIAL || advice == POSIX_FADV_WILLNEED)) {
        if (len == 0 || (uint64_t)len >= (64ULL << 20)) {
            return 0;
        }
    }
    long r = syscall(SYS_fadvise64, fd, (long long)offset, (long long)len, advice);
    return r < 0 ? (int)(-r) : 0;
}
