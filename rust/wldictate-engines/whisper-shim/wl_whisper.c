#define _GNU_SOURCE
/* Thin C ABI over whisper.cpp for wl-dictate's Whisper add-on
 * (libwhisper.so). whisper_full_params is a large struct passed by
 * value, so the shim owns it and exposes only plain scalars; Rust loads
 * the library with dlopen (wldictate-engines/src/whisper_cpp.rs).
 *
 * ABI version 2. Output of wlw_transcribe: one line per segment
 *   S\t<no_speech_prob>\t<t0 centiseconds>\t<t1>
 * followed by one line per text token
 *   T\t<t0 centiseconds>\t<t1>\t<t_dtw>\t<prob>\t<hex of the token's bytes>
 * (BPE tokens may split a UTF-8 character, hence hex.) t0/t1 are
 * whisper.cpp's heuristic token times and can be off by a second; t_dtw
 * (the token's start, aligned on the cross-attention heads like
 * faster-whisper's word timestamps) is -1 when the model has no known
 * alignment heads (see dtw_preset) or WLW_DTW=0. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "whisper.h"

#define WLW_ABI 2
#define WLW_THREADS 4
#define WLW_LANG_MAX 16

static __thread char g_error[256];

int wlw_abi(void) { return WLW_ABI; }

const char *wlw_error(void) { return g_error; }

/* Alignment heads published for the official ggml model files, picked by
 * file name (most specific first). Distilled and unknown models: none. */
static const struct { const char *name; enum whisper_alignment_heads_preset preset; } PRESETS[] = {
    {"large-v3-turbo", WHISPER_AHEADS_LARGE_V3_TURBO},
    {"large-v3", WHISPER_AHEADS_LARGE_V3},
    {"large-v2", WHISPER_AHEADS_LARGE_V2},
    {"large-v1", WHISPER_AHEADS_LARGE_V1},
    {"medium.en", WHISPER_AHEADS_MEDIUM_EN},
    {"medium", WHISPER_AHEADS_MEDIUM},
    {"small.en", WHISPER_AHEADS_SMALL_EN},
    {"small", WHISPER_AHEADS_SMALL},
    {"base.en", WHISPER_AHEADS_BASE_EN},
    {"base", WHISPER_AHEADS_BASE},
    {"tiny.en", WHISPER_AHEADS_TINY_EN},
    {"tiny", WHISPER_AHEADS_TINY},
};

static enum whisper_alignment_heads_preset dtw_preset(const char *model) {
    const char *off = getenv("WLW_DTW");
    if (off && *off == '0') return WHISPER_AHEADS_NONE;
    const char *base = strrchr(model, '/');
    base = base ? base + 1 : model;
    if (strcasestr(base, "distil")) return WHISPER_AHEADS_NONE;
    for (size_t i = 0; i < sizeof PRESETS / sizeof *PRESETS; i++)
        if (strcasestr(base, PRESETS[i].name)) return PRESETS[i].preset;
    return WHISPER_AHEADS_NONE;
}

void *wlw_load(const char *model, int use_gpu, int gpu_device) {
    struct whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = use_gpu != 0;
    cp.gpu_device = gpu_device;
    cp.dtw_aheads_preset = dtw_preset(model);
    cp.dtw_token_timestamps = cp.dtw_aheads_preset != WHISPER_AHEADS_NONE;
    cp.flash_attn = !cp.dtw_token_timestamps; /* DTW needs the plain attention */
    struct whisper_context *ctx = whisper_init_from_file_with_params(model, cp);
    if (!ctx) snprintf(g_error, sizeof g_error, "cannot load %s", model);
    return ctx;
}

void wlw_free(void *ctx) { whisper_free((struct whisper_context *)ctx); }

void wlw_free_string(char *s) { free(s); }

static int append(char **buf, size_t *len, size_t *cap, const char *s, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t c = (*cap ? *cap : 4096);
        while (*len + n + 1 > c) c *= 2;
        char *b = realloc(*buf, c);
        if (!b) return 0;
        *buf = b;
        *cap = c;
    }
    memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = 0;
    return 1;
}

static int append_hex(char **buf, size_t *len, size_t *cap, const char *s) {
    static const char H[] = "0123456789abcdef";
    for (; *s; s++) {
        char two[2] = {H[(unsigned char)*s >> 4], H[(unsigned char)*s & 15]};
        if (!append(buf, len, cap, two, 2)) return 0;
    }
    return 1;
}

/* beam <= 1: greedy. Returns a malloc'd string (wlw_free_string) or NULL. */
char *wlw_transcribe(void *vctx, const float *pcm, int n, int beam,
                     const char *prompt, const char *lang) {
    struct whisper_context *ctx = vctx;
    struct whisper_full_params p = whisper_full_default_params(
        beam > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    p.beam_search.beam_size = beam > 1 ? beam : 1;
    p.greedy.best_of = 1;
    p.n_threads = WLW_THREADS;
    p.print_progress = p.print_special = p.print_realtime = p.print_timestamps = false;
    p.translate = false;
    p.no_context = true; /* condition_on_previous_text=False */
    p.token_timestamps = true;
    p.language = lang && *lang ? lang : "en";
    p.initial_prompt = prompt && *prompt ? prompt : NULL;
    if (whisper_full(ctx, p, pcm, n) != 0) {
        snprintf(g_error, sizeof g_error, "whisper_full failed");
        return NULL;
    }
    char *buf = NULL, line[128];
    size_t len = 0, cap = 0;
    int eot = whisper_token_eot(ctx);
    for (int i = 0; i < whisper_full_n_segments(ctx); i++) {
        int k = snprintf(line, sizeof line, "S\t%.6f\t%lld\t%lld\n",
                        whisper_full_get_segment_no_speech_prob(ctx, i),
                        (long long)whisper_full_get_segment_t0(ctx, i),
                        (long long)whisper_full_get_segment_t1(ctx, i));
        if (!append(&buf, &len, &cap, line, k)) goto oom;
        for (int j = 0; j < whisper_full_n_tokens(ctx, i); j++) {
            whisper_token_data d = whisper_full_get_token_data(ctx, i, j);
            if (d.id >= eot) continue; /* special tokens */
            k = snprintf(line, sizeof line, "T\t%lld\t%lld\t%lld\t%.6f\t", (long long)d.t0, (long long)d.t1,
                         (long long)d.t_dtw, d.p);
            if (!append(&buf, &len, &cap, line, k)) goto oom;
            if (!append_hex(&buf, &len, &cap, whisper_full_get_token_text(ctx, i, j))) goto oom;
            if (!append(&buf, &len, &cap, "\n", 1)) goto oom;
        }
    }
    if (!buf) buf = calloc(1, 1);
    return buf;
oom:
    free(buf);
    snprintf(g_error, sizeof g_error, "out of memory");
    return NULL;
}
