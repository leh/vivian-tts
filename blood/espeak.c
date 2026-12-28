// eSpeak NG returns a borrowed string and advances a pointer into its input.
// Keep both pointers in this synchronous, single-threaded adapter.
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int32_t vivian_ipa(const uint8_t *text, size_t len, uint8_t *out, size_t cap) {
    static const char *(*phones)(const void **, int, int);
    if (!phones) {
        const char *lib = getenv("VIVIAN_ESPEAK");
#ifdef __APPLE__
        if (!lib) lib = "libespeak-ng.dylib";
#else
        if (!lib) lib = "libespeak-ng.so.1";
#endif
        void *handle = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
        if (!handle) return -1;
        int (*init)(int, int, const char *, int) = dlsym(handle, "espeak_Initialize");
        int (*voice)(const char *) = dlsym(handle, "espeak_SetVoiceByName");
        if (!init || !voice || init(2, 0, getenv("VIVIAN_DATA"), 0x8000) <= 0 ||
            voice("de") != 0) return -1;
        phones = dlsym(handle, "espeak_TextToPhonemes");
        if (!phones) return -1;
    }
    char buf[8192];
    if (!len || len >= sizeof buf || memchr(text, 0, len)) return -2;
    memcpy(buf, text, len);
    buf[len] = 0;
    const void *p = buf;
    size_t written = 0;
    while (p && *(const char *)p) {
        const void *before = p;
        const char *ipa = phones(&p, 1, 2 | (95 << 8));
        if (!ipa || (p && p <= before)) return -2;
        size_t n = strlen(ipa);
        if (n >= cap - written) return -2;
        memcpy(out + written, ipa, n);
        written += n;
        out[written++] = ' ';
    }
    return (int32_t)written;
}
