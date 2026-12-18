#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>

void ggml_backend_load_all(void) {
    static void (*real_load_all)(void) = NULL;
    static void *(*real_load)(const char *) = NULL;
    if (!real_load_all) {
        real_load_all = dlsym(RTLD_NEXT, "ggml_backend_load_all");
    }
    if (!real_load) {
        real_load = dlsym(RTLD_NEXT, "ggml_backend_load");
    }
    if (real_load_all) {
        real_load_all();
    }
    if (real_load) {
        real_load("/usr/local/lib/ollama/vulkan/libggml-vulkan.so");
    }
}
