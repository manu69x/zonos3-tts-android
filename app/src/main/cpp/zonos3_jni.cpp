// zonos3_jni.cpp — JNI bridge between the Android TTS service and the ZONOS3-Mini ggml core.
//
// Synthesis design ("prefix cache"): every sentence is synthesized with exact single-prompt
// semantics — the layout the backbone was trained on (speaker/reference prefix, conditioning
// rows, BOS + text + EOS, silence lead, fresh EOS) — but the constant prefix is prefilled ONCE
// per voice and snapshotted (K/V rows + GDN recurrent state). Each sentence then `extend`s its
// own text chunk right after the prefix and decodes until its own EOS. No state flows between
// sentences, so cancellations, tiny fragments and resets are all harmless. The vocoder decodes
// each sentence standalone (silence lead + codes) through ONNX Runtime; the upstream ggml
// vocoder is the fallback.
//
// Environment switches (debug): ZONOS3_MMAP=0 buffered load, ZONOS3_TEXTNORM=0 raw text,
// ZONOS3_THREADS=n thread cap, ZAC_BACKEND=ggml forces the ggml vocoder.

#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sched.h>
#include <string>
#include <vector>

#include <android/log.h>

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "model-paths.h"
#include "onnxruntime_c_api.h"
#include "qnn_rt.h"
#include "zac.h"
#include "zonos3-generation.h"
#include "zonos3-languages.h"
#include "zonos3-sampler.h"
#include "zonos3.h"
#include "zyphra_textnorm.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "zonos3", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "zonos3", __VA_ARGS__)

// ---------------------------------------------------------------- state

static zonos3_model g_model;
static zac_model g_zac;
static zonos3_prompt_options g_reference_opt;     // the voice loaded in the engine
static std::string g_backbone_path;
static std::vector<int32_t> g_codes_holder;
static std::mutex g_synth_mutex;                  // serializes every engine call
static std::mutex g_init_mutex;                   // service and UI may init in parallel

// prefix-cache state
static zonos3_batch_ctx g_bc;
static zonos3_slot g_slot;
static bool g_bc_open = false;
static int g_prefix_rows = 0;                     // constant prefix (speaker+reference+cond rows)
static std::vector<std::vector<uint8_t>> g_gdn_state_snap, g_gdn_hist_snap;

static bool g_loaded = false;
static int g_zac_rate = 44100;
static int g_kv_cap = 2048;
static std::vector<float> g_logits;

// NPU (Hexagon DSP) vocoder state: requested by the UI, active only after a successful
// qnnrt::init(); any execute failure falls back to the CPU vocoder for the rest of the call.
static std::atomic<bool> g_npu_mode{false};
static bool g_npu_ready = false;
static std::string g_npu_err = "not loaded";

// ---------------------------------------------------------------- diagnostics log

static FILE * g_tlog = nullptr;                   // timing.log in the app's files dir
static FILE * g_tlog_ext = nullptr;               // mirror on app-specific external storage (adb readable)

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Open for append, rotating a log that grew past 4 MB to <path>.1.
static FILE * open_log(const std::string & path) {
    if (path.empty()) return nullptr;
    FILE * f = fopen(path.c_str(), "a");
    if (!f) return nullptr;
    if (ftell(f) > 4 * 1024 * 1024) {
        fclose(f);
        const std::string old = path + ".1";
        remove(old.c_str());
        rename(path.c_str(), old.c_str());
        f = fopen(path.c_str(), "a");
    }
    return f;
}

static void tlog(const char * fmt, ...) {
    va_list ap;
    if (g_tlog) { va_start(ap, fmt); vfprintf(g_tlog, fmt, ap); va_end(ap); fflush(g_tlog); }
    if (g_tlog_ext) { va_start(ap, fmt); vfprintf(g_tlog_ext, fmt, ap); va_end(ap); fflush(g_tlog_ext); }
}

// ---------------------------------------------------------------- text normalization

// Written form -> spoken form in the request language, exactly as the upstream server does
// (servers/ggml/src/server/textnorm.cpp): the language registry maps a TTS language code to
// its text-normalization grammar; an unknown language keeps the text as typed.
static zyphra_textnorm * g_tn = nullptr;

// A start / pause marker (U+E002..U+E00A = EE 80 82..8A) at byte i.
static bool text_marker_at(const std::string & s, size_t i) {
    return i + 2 < s.size() && (unsigned char) s[i] == 0xEE && (unsigned char) s[i + 1] == 0x80 &&
           (unsigned char) s[i + 2] >= 0x82 && (unsigned char) s[i + 2] <= 0x8A;
}

// The markers go through the grammar wrapped as one-character pronunciation groups
// (U+E000 marker U+E001), which the normalizer keeps verbatim.
static std::string wrap_text_markers(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (text_marker_at(s, i)) {
            out += "\xEE\x80\x80";
            out.append(s, i, 3);
            out += "\xEE\x80\x81";
            i += 2;
        } else out += s[i];
    }
    return out;
}

// Undo wrap_text_markers: EE 80 80, a marker, EE 80 81 -> the marker.
static std::string unwrap_text_markers(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s.compare(i, 3, "\xEE\x80\x80") == 0 && text_marker_at(s, i + 3) && s.compare(i + 6, 3, "\xEE\x80\x81") == 0) {
            out.append(s, i + 3, 3);
            i += 8;
        } else out += s[i];
    }
    return out;
}

static bool g_textnorm = true;

static std::string normalize_text(const std::string & text, const std::string & language) {
    if (!g_tn || !g_textnorm || language.empty()) return text;
    std::string nemo;
    for (const auto & l : zonos3_server_languages())
        if (l.code == language) { nemo = l.nemo; break; }
    if (nemo.empty()) return text;
    const std::string in = wrap_text_markers(text);
    std::unique_ptr<char, decltype(&zyphra_textnorm_free)> out(
        zyphra_textnorm_normalize(g_tn, in.data(), in.size(), nemo.data(), nemo.size()), &zyphra_textnorm_free);
    return out ? unwrap_text_markers(std::string(out.get())) : text;
}

// ---------------------------------------------------------------- ONNX Runtime vocoder

static const OrtApi * g_ort = nullptr;
static OrtEnv * g_ort_env = nullptr;
static OrtSession * g_ort_sess = nullptr;
static OrtMemoryInfo * g_ort_mem = nullptr;
static bool g_ort_zac = false;                    // true -> ONNX path; ggml vocoder = fallback
static bool g_zac_loaded = false;                 // ggml vocoder resident (released while ONNX is active)
static int g_spf = 2940;                          // samples per audio frame
static float g_gain = 1.0f;                       // output headroom gain
static const char * ORT_IN_NAME = "codes";
static const char * ORT_OUT_NAME = "audio";
static const int ORT_T = 112;                     // static chunk frames of the export
static const int ORT_OV = 8;                      // overlap frames each side (covers the iSTFT tail)
static const int ORT_KEEP = ORT_T - 2 * ORT_OV;   // 96 real frames kept per chunk

// The exported decoder's constants (mossdual_istft metadata of zac-keep2.gguf): sample rate,
// samples per frame (44100 / 15 fps) and the output gain for its 3.0 dB headroom.
static const int  ZAC_RATE = 44100;
static const int  ZAC_SPF  = 2940;
static const float ZAC_GAIN = 0.70795f;

// The ONNX vocoder, by preference: the published name, then the legacy one of earlier builds.
static const char * ORT_MODEL_NAMES[] = {"zonos3-vocoder.onnx", "zac_t112_fp16.onnx"};

static int engine_threads();

static bool ort_init(const char * model_path) {
    g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!g_ort) return false;
    if (g_ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "zonos3-vocoder", &g_ort_env) != nullptr) return false;
    OrtSessionOptions * opts = nullptr;
    if (g_ort->CreateSessionOptions(&opts) != nullptr) return false;
    g_ort->SetIntraOpNumThreads(opts, engine_threads());
    // smallest peak memory: optimizations off + no memory pattern (the low-memory killer is
    // the main hazard while the backbone is resident)
    g_ort->SetSessionGraphOptimizationLevel(opts, ORT_DISABLE_ALL);
    g_ort->DisableMemPattern(opts);
    OrtStatus * st = g_ort->CreateSession(g_ort_env, model_path, opts, &g_ort_sess);
    g_ort->ReleaseSessionOptions(opts);
    if (st) { LOGE("ort session: %s", g_ort->GetErrorMessage(st)); g_ort->ReleaseStatus(st); return false; }
    if (g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_ort_mem) != nullptr) return false;
    return true;
}

static void ort_free() {
    if (g_ort_sess) { g_ort->ReleaseSession(g_ort_sess); g_ort_sess = nullptr; }
    if (g_ort_mem) { g_ort->ReleaseMemoryInfo(g_ort_mem); g_ort_mem = nullptr; }
    if (g_ort_env) { g_ort->ReleaseEnv(g_ort_env); g_ort_env = nullptr; }
    g_ort_zac = false;
}

// Decode the sheared stream [total, ncb] for frames [0, eos_frames) with the static ONNX model:
// chunks of ORT_T frames with ORT_OV overlap each side (the overlap hides the iSTFT chunk-tail),
// pad beyond the stream by clamping to the last valid row. Output = eos_frames * spf samples,
// exactly like zac_decode().
static bool ort_zac_decode(const int32_t * stream, int total, int ncb, int eos_frames,
                           int spf, std::vector<float> & audio) {
    if (!g_ort_zac || !stream || total <= 0 || eos_frames <= 0) return false;
    audio.clear();
    audio.reserve((size_t) eos_frames * spf);
    std::vector<int64_t> codes((size_t) 10 * ORT_T);
    for (int c0 = 0; c0 < eos_frames; c0 += ORT_KEEP) {
        const int w0 = std::max(0, c0 - ORT_OV);
        for (int t = 0; t < ORT_T; ++t) {
            const int gf = w0 + t;                       // global stream frame
            for (int c = 0; c < 10; ++c) {
                const long row = (long) gf + c;          // sheared row (codebook c at row t+c)
                // the ggml vocoder clamps the sentinels (4096 empty slot, 4097 row past H) to
                // the last codebook: do the same, the ONNX graph would reject them
                const long raw = (row < total)
                    ? (long) stream[(size_t) row * ncb + c]
                    : (long) stream[(size_t)(total - 1) * ncb + c];  // clamp pad
                codes[(size_t) c * ORT_T + t] = std::clamp<long>(raw, 0, 4095);
            }
        }
        int64_t dims[3] = {1, 10, ORT_T};
        OrtValue * in = nullptr;
        OrtStatus * st = g_ort->CreateTensorWithDataAsOrtValue(
            g_ort_mem, codes.data(), codes.size() * sizeof(int64_t), dims, 3,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in);
        if (st) { tlog("ort FAIL tensor: %s\n", g_ort->GetErrorMessage(st));
                  LOGE("ort tensor: %s", g_ort->GetErrorMessage(st)); g_ort->ReleaseStatus(st); return false; }
        const char * ins[1] = {ORT_IN_NAME};
        const char * outs[1] = {ORT_OUT_NAME};
        const OrtValue * insv[1] = {in};
        OrtValue * out = nullptr;
        st = g_ort->Run(g_ort_sess, nullptr, ins, insv, 1, outs, 1, &out);
        g_ort->ReleaseValue(in);
        if (st) { tlog("ort FAIL run: %s\n", g_ort->GetErrorMessage(st));
                  LOGE("ort run: %s", g_ort->GetErrorMessage(st)); g_ort->ReleaseStatus(st); return false; }
        float * od = nullptr;
        st = g_ort->GetTensorMutableData(out, (void **) &od);
        if (st) { tlog("ort FAIL data: %s\n", g_ort->GetErrorMessage(st));
                  LOGE("ort data: %s", g_ort->GetErrorMessage(st)); g_ort->ReleaseStatus(st);
                  g_ort->ReleaseValue(out); return false; }
        const int keep0 = c0 - w0;                       // frames of context before c0
        const int keep_n = std::min(ORT_KEEP, eos_frames - c0);
        audio.insert(audio.end(), od + (size_t) keep0 * spf, od + (size_t)(keep0 + keep_n) * spf);
        g_ort->ReleaseValue(out);
    }
    const bool ok = audio.size() == (size_t) eos_frames * spf;
    if (!ok) tlog("ort FAIL size: audio=%zu attesi=%zu\n", audio.size(), (size_t) eos_frames * spf);
    return ok;
}

// The same chunking on the Hexagon DSP (QNN): identical geometry (ORT_T/ORT_OV/ORT_KEEP),
// input layout transposed to [1,112,10] int32 and one extra fp16 transpose between the two
// graphs (backbone out [1,768,1792] -> head in [1,1792,768], both QNN layouts).
static bool npu_zac_decode(const int32_t * stream, int total, int ncb, int eos_frames,
                           int spf, std::vector<float> & audio) {
    if (!qnnrt::ready() || !stream || total <= 0 || eos_frames <= 0) return false;
    if (ncb != 10) return false;
    audio.clear();
    audio.reserve((size_t) eos_frames * spf);
    std::vector<int32_t> codesT((size_t) ORT_T * 10);      // [t][c] = transposed window
    std::vector<float> chunk;
    // debug only (ZONOS3_NPU_DUMP=1): dump chunk 0 buffers + every chunk + assembled audio
    // into files/npu_dbg for the offline SNR comparison against ORT
    const bool dbg = getenv("ZONOS3_NPU_DUMP") != nullptr;
    static bool dbg_done = false;
    for (int c0 = 0; c0 < eos_frames; c0 += ORT_KEEP) {
        const int w0 = std::max(0, c0 - ORT_OV);
        for (int t = 0; t < ORT_T; ++t) {
            const int gf = w0 + t;
            for (int c = 0; c < 10; ++c) {
                const long row = (long) gf + c;
                // same sentinel clamping as the ORT path (4096/4097 -> last codebook)
                const long raw = (row < total)
                    ? (long) stream[(size_t) row * ncb + c]
                    : (long) stream[(size_t)(total - 1) * ncb + c];
                codesT[(size_t) t * 10 + c] = (int32_t) std::clamp<long>(raw, 0, 4095);
            }
        }
        if (dbg && !dbg_done) qnnrt::dumpLastChunk("/sdcard/Android/data/it.zonos3tts/files/npu_dbg");
        const double t_qnn = now_ms();
        if (!qnnrt::runChunk(codesT.data(), chunk)) {
            g_npu_err = qnnrt::state();
            tlog("npu FAIL: %s\n", g_npu_err.c_str());
            LOGE("npu chunk failed: %s", g_npu_err.c_str());
            return false;
        }
        if (dbg && !dbg_done) { qnnrt::dumpLastChunk(""); dbg_done = true; }
        if (dbg) {   // debug: every chunk, full fp32
            char p[96];
            snprintf(p, sizeof p, "/sdcard/Android/data/it.zonos3tts/files/npu_dbg/chunk%d_f32.raw",
                     (int) audio.size() / (ORT_KEEP * spf));
            FILE * f = fopen(p, "wb");
            if (f) { fwrite(chunk.data(), 4, chunk.size(), f); fclose(f); }
        }
        const int keep0 = c0 - w0;
        const int keep_n = std::min(ORT_KEEP, eos_frames - c0);
        audio.insert(audio.end(), chunk.begin() + (size_t) keep0 * spf,
                     chunk.begin() + (size_t)(keep0 + keep_n) * spf);
        tlog("  npu chunk %.0f ms\n", now_ms() - t_qnn);
    }
    const bool ok = audio.size() == (size_t) eos_frames * spf;
    if (!ok) tlog("npu FAIL size: audio=%zu attesi=%zu\n", audio.size(), (size_t) eos_frames * spf);
    return ok;
}

// ---------------------------------------------------------------- helpers

static std::string to_str(JNIEnv * env, jstring js) {
    if (!js) return {};
    const char * s = env->GetStringUTFChars(js, nullptr);
    std::string out = s ? s : "";
    if (s) env->ReleaseStringUTFChars(js, s);
    return out;
}

// Worker threads: capped by the affinity mask and by ZONOS3_THREADS (default 4 — on the
// test device, a big.LITTLE-style 2+6 layout, more threads regress on the spin barriers).
static int engine_threads() {
    cpu_set_t set;
    CPU_ZERO(&set);
    int n = sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : 4;
    if (n < 1) n = 1;
    int cap = 4;
    if (const char * e = getenv("ZONOS3_THREADS")) {
        const int v = atoi(e);
        if (v > 0) cap = v;
    }
    return std::min(n, cap);
}

static void kv_close() {
    if (g_bc_open) { zonos3_batch_free(g_bc); g_bc_open = false; }
    g_prefix_rows = 0;
    g_gdn_state_snap.clear();
    g_gdn_hist_snap.clear();
}

// ---- GDN recurrent-state snapshot/restore (prefix rows only) ----
static void gdn_snapshot() {
    const size_t nl = g_bc.gdn_state.size();
    g_gdn_state_snap.assign(nl, {});
    g_gdn_hist_snap.assign(nl, {});
    for (size_t L = 0; L < nl; ++L) {
        if (g_bc.gdn_state[L]) {
            const size_t n = ggml_nbytes(g_bc.gdn_state[L]);
            g_gdn_state_snap[L].resize(n);
            ggml_backend_tensor_get(g_bc.gdn_state[L], g_gdn_state_snap[L].data(), 0, n);
        }
        if (g_bc.gdn_history[L]) {
            const size_t n = ggml_nbytes(g_bc.gdn_history[L]);
            g_gdn_hist_snap[L].resize(n);
            ggml_backend_tensor_get(g_bc.gdn_history[L], g_gdn_hist_snap[L].data(), 0, n);
        }
    }
}
static void gdn_restore() {
    for (size_t L = 0; L < g_bc.gdn_state.size(); ++L) {
        if (g_bc.gdn_state[L] && !g_gdn_state_snap[L].empty())
            ggml_backend_tensor_set(g_bc.gdn_state[L], g_gdn_state_snap[L].data(), 0, g_gdn_state_snap[L].size());
        if (g_bc.gdn_history[L] && !g_gdn_hist_snap[L].empty())
            ggml_backend_tensor_set(g_bc.gdn_history[L], g_gdn_hist_snap[L].data(), 0, g_gdn_hist_snap[L].size());
    }
}

static bool decode_until_eos(int max_frames, std::vector<int32_t> & codes, int & eos) {
    const zonos3_sampling sp;
    zonos3_sampler sampler(sp, g_model.hp);
    // min_frames masks the stop id until an ABSOLUTE number of generated frames — not a
    // fraction of the budget: with the 900-frame budget even a 0.6 floor forces every
    // sentence to decode ≥540 frames (36 s of audio for a 3 s phrase). The upstream server
    // runs TTS with min_frames = 0 and trusts the EOA. The long-sentence truncation that
    // motivated this floor was in fact the decode budget (frames=450 eos=-1) — keep 0.
    std::vector<zonos3_slot *> active{&g_slot};
    while (!g_slot.done) {
        zonos3_slot_sample(g_model, g_slot, sampler, g_logits.data(), codes, max_frames, {});
        if (g_slot.done) break;
        if (!zonos3_batch_step(g_bc, active)) { LOGE("batch_step failed"); return false; }
        memcpy(g_logits.data(), zonos3_batch_slot_logits(g_bc, 0), g_logits.size() * sizeof(float));
    }
    eos = g_slot.eos_frame;
    return true;
}

static void release_all() {
    kv_close();
    ort_free();
    qnnrt::free();
    g_npu_ready = false;
    g_npu_err = "not loaded";
    if (g_zac_loaded) { zac_free(g_zac); g_zac_loaded = false; }
    if (g_loaded) zonos3_model_free(g_model);
    g_loaded = false;
    if (g_tn) { zyphra_textnorm_delete(g_tn); g_tn = nullptr; }
}

// ---------------------------------------------------------------- JNI

extern "C" JNIEXPORT jint JNICALL
Java_it_zonos3tts_ZonosEngine_nativeInit(JNIEnv * env, jobject, jstring backbonePath, jstring codesPath,
                                         jstring logPath, jstring externalLogPath) {
    std::lock_guard<std::mutex> init_lock(g_init_mutex);
    if (g_loaded) return 0;
    const std::string bb = to_str(env, backbonePath);
    const std::string codes_path = to_str(env, codesPath);
    g_backbone_path = bb;
    const int nth = engine_threads();
    LOGI("nativeInit: %s codes=%s threads=%d", bb.c_str(), codes_path.c_str(), nth);
    g_tlog = open_log(to_str(env, logPath));
    g_tlog_ext = open_log(to_str(env, externalLogPath));

    // Weights file-backed through mmap: an evicted page is re-read from flash instead of
    // coming back through zRam (the swap storm that froze the device on the first request
    // after idle). Trade-off: generic quantized kernels (no CPU repack) and an F16 logits head.
    if (!getenv("ZONOS3_MMAP")) setenv("ZONOS3_MMAP", "1", 1);
    if (!zonos3_model_load(g_model, bb.c_str(), false)) { LOGE("model load failed"); return -1; }
    tlog("mmap backbone: %s (%s)\n", g_model.mm_addr ? "ON" : "OFF buffered",
         g_model.mm_addr ? "file-backed" : "anon copy");
    ggml_backend_cpu_set_n_threads(g_model.backend, nth);

    std::vector<int32_t> reference_codes;
    std::string err;
    if (!mp_load_reference_codes(codes_path, reference_codes, err, zonos3_generation().reference_max_frames)) {
        LOGE("reference codes: %s", err.c_str());
        zonos3_model_free(g_model);
        return -2;
    }
    g_codes_holder = std::move(reference_codes);
    g_reference_opt.reference_codes = g_codes_holder.data();
    g_reference_opt.reference_frames = (int) (g_codes_holder.size() / 10);

    // Vocoder: the ONNX export when a model sits next to the backbone, else the ggml decoder.
    bool want_ort = true;
    if (const char * b = getenv("ZAC_BACKEND")) want_ort = strcmp(b, "ggml") != 0;
    if (want_ort) {
        for (const char * name : ORT_MODEL_NAMES) {
            const std::string onx = mp_find_companion(bb, name);
            if (onx.empty()) continue;
            tlog("ORT model: %s\n", onx.c_str());
            const double t_ort = now_ms();
            g_ort_zac = ort_init(onx.c_str());
            tlog("ORT init: %s (%.0f ms)\n", g_ort_zac ? "OK" : "FAILED -> ggml fallback", now_ms() - t_ort);
            if (!g_ort_zac) ort_free();
            break;
        }
    }
    if (g_ort_zac) {
        g_zac_rate = ZAC_RATE;
        g_spf = ZAC_SPF;
        g_gain = ZAC_GAIN;
    } else {
        const std::string zp = mp_find_companion(bb, MP_DEFAULT_ZAC);
        if (zp.empty()) {
            LOGE("no vocoder: zonos3-vocoder.onnx or zac-keep2.gguf not found next to the backbone");
            tlog("vocoder missing (zonos3-vocoder.onnx / zac-keep2.gguf)\n");
            zonos3_model_free(g_model);
            return -3;
        }
        char buf[16]; snprintf(buf, sizeof buf, "%d", nth);
        setenv("ZAC_THREADS", buf, 1);
        if (!zac_load(g_zac, zp.c_str(), false)) {
            LOGE("vocoder load failed: %s", zp.c_str());
            zonos3_model_free(g_model);
            return -3;
        }
        g_zac_loaded = true;
        g_zac_rate = g_zac.sample_rate > 0 ? g_zac.sample_rate : ZAC_RATE;
        g_spf = zac_samples_per_frame(g_zac);
        g_gain = zac_output_gain(g_zac, -1.0);
    }

    if (const char * e = getenv("ZONOS3_TEXTNORM")) g_textnorm = strcmp(e, "0") != 0;
    g_tn = g_textnorm ? zyphra_textnorm_new(nullptr, 0) : nullptr;

    g_logits.resize((size_t) g_model.hp.audio_vocab * g_model.hp.n_codebooks);
    g_kv_cap = (int) std::min<long>((long) g_model.hp.n_ctx_train, 4096);
    tlog("INIT threads=%d kv_cap=%d vocoder=%s textnorm=%s\n", nth, g_kv_cap,
         g_ort_zac ? "onnx" : "ggml", g_tn ? "on" : "off");
    g_loaded = true;
    return 0;
}

// Switch the reference voice. The prefilled prefix belongs to the previous voice: it is
// dropped and rebuilt on the next synthesis (~2-4 s of prefill).
extern "C" JNIEXPORT jint JNICALL
Java_it_zonos3tts_ZonosEngine_nativeSetVoice(JNIEnv * env, jobject, jstring codesPath) {
    if (!g_loaded) return -1;
    const std::string path = to_str(env, codesPath);
    std::vector<int32_t> codes;
    std::string err;
    if (!mp_load_reference_codes(path, codes, err, zonos3_generation().reference_max_frames)) {
        LOGE("reference codes: %s", err.c_str());
        return -2;
    }
    std::lock_guard<std::mutex> synth_lock(g_synth_mutex);
    g_codes_holder = std::move(codes);
    g_reference_opt.reference_codes = g_codes_holder.data();
    g_reference_opt.reference_frames = (int) (g_codes_holder.size() / 10);
    kv_close();
    tlog("voice: %s frames=%d\n", path.c_str(), g_reference_opt.reference_frames);
    return 0;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_it_zonos3tts_ZonosEngine_nativeSynthesize(JNIEnv * env, jobject, jstring text, jint maxFrames, jstring language) {
    if (!g_loaded) return nullptr;
    std::lock_guard<std::mutex> synth_lock(g_synth_mutex);
    const std::string lang = to_str(env, language);
    const std::string txt = normalize_text(to_str(env, text), lang);
    if (txt.empty()) return nullptr;
    ggml_backend_cpu_set_n_threads(g_model.backend, engine_threads());

    const double t_all = now_ms();
    double t0 = now_ms();
    zonos3_prompt p;
    if (!zonos3_build_prompt(g_model, txt, g_reference_opt, p)) { LOGE("build_prompt failed"); return nullptr; }
    const double ms_build = now_ms() - t0;

    const int W = (int) g_model.hp.n_codebooks + 1;
    const int ncb = (int) g_model.hp.n_codebooks;
    // constant prefix: speaker/reference rows + n_cond condition rows
    const int prefix = (int) p.speaker_rows + (int) g_model.hp.n_cond;
    const int chunk_rows = p.n_rows - prefix;
    const long need = (long) prefix + chunk_rows + maxFrames + 64;
    tlog("CALL rows=%d prefix=%d chunk=%d need=%ld lang=%s build=%.0f\n",
         p.n_rows, prefix, chunk_rows, need, lang.c_str(), ms_build);

    // (re)open the batch with enough capacity; prefill ONLY the prefix once
    if (!g_bc_open || need > (long) g_kv_cap) {
        kv_close();
        g_kv_cap = (int) std::min<long>((long) g_model.hp.n_ctx_train, std::max<long>(4096, need));
        if (!zonos3_batch_init(g_bc, g_model, 1, g_kv_cap)) { LOGE("batch_init failed"); return nullptr; }
        g_bc_open = true;
        g_slot = zonos3_slot();
        g_slot.index = 0; g_slot.active = true;
        g_slot.n_past = prefix;
        g_slot.prefill = 0;
        g_slot.accent = p.cond.accent; g_slot.accent_strength = p.cond.accent_strength;
        std::vector<float> ids(p.ids.begin(), p.ids.begin() + (size_t) prefix * W);
        t0 = now_ms();
        if (!zonos3_batch_slot_prefill(g_bc, 0, ids.data(), prefix, p.cond, g_logits.data())) {
            LOGE("prefix prefill failed"); kv_close(); return nullptr;
        }
        gdn_snapshot();
        g_prefix_rows = prefix;
        tlog("  prefix-prefill=%.0f rows=%d kv_cap=%d\n", now_ms() - t0, prefix, g_kv_cap);
    }

    // attach this sentence's chunk at the prefix boundary (fresh EOS semantics)
    {
        gdn_restore();
        std::vector<float> ids2(p.ids.begin() + (size_t) prefix * W, p.ids.end());
        zonos3_conditioning c2;  // no cond rows inside the chunk
        c2.accent = p.cond.accent; c2.accent_strength = p.cond.accent_strength;
        g_slot.step = 0; g_slot.eos_frame = -1; g_slot.done = false;
        g_slot.next_ids.clear(); g_slot.probe = zonos3_align_probe();
        g_slot.prefill = p.prefill_frames;
        g_slot.n_past = prefix + chunk_rows;
        g_slot.accent = c2.accent; g_slot.accent_strength = c2.accent_strength;
        t0 = now_ms();
        if (!zonos3_batch_slot_extend(g_bc, 0, ids2.data(), chunk_rows, prefix, c2, g_logits.data())) {
            LOGE("chunk extend failed"); kv_close(); return nullptr;
        }
        tlog("  extend=%.0f rows=%d pos=%d\n", now_ms() - t0, chunk_rows, prefix);
    }

    t0 = now_ms();
    int decode_budget = (int) std::min<long>(maxFrames, (long) g_kv_cap - (prefix + chunk_rows) - 8);
    if (decode_budget < 16) { LOGE("decode budget exhausted"); kv_close(); return nullptr; }
    std::vector<int32_t> codes;
    int eos = -1;
    if (!decode_until_eos(decode_budget, codes, eos)) { kv_close(); return nullptr; }
    const double ms_decode = now_ms() - t0;
    const long frames = (long) g_slot.step;
    if (frames <= 0) { LOGE("no frames generated"); return nullptr; }
    tlog("  decode=%.0f frames=%ld eos=%d\n", ms_decode, frames, eos);

    // vocoder: standalone sentence stream (silence lead + codes)
    t0 = now_ms();
    std::vector<int32_t> stream = zonos3_prefill_codes(g_model, p);   // [gap,10]
    const long gap_rows = (long) stream.size() / ncb;
    stream.insert(stream.end(), codes.begin(), codes.end());
    const int total = (int) stream.size() / ncb;
    // slot eos_frame ALREADY includes the silence-prefill rows (r = prefill + step): pass it
    // directly like the CLI does — adding gap_rows double-counts and renders 2-3 pad frames
    // past the voice end (a codec-noise glitch at every phrase end).
    const int eos_stream = eos >= 0 ? eos : total;
    const int spf = g_spf;
    std::vector<float> audio;
    bool decoded = false;
    if (g_npu_mode && qnnrt::ready()) {
        const double t_np = now_ms();
        decoded = npu_zac_decode(stream.data(), total, ncb, eos_stream, spf, audio);
        if (decoded) tlog("  vocoder=npu %.0f ms\n", now_ms() - t_np);
        else LOGE("npu vocoder failed -> CPU fallback");
    }
    if (!decoded && g_ort_zac) {
        decoded = ort_zac_decode(stream.data(), total, ncb, eos_stream, spf, audio);
        if (!decoded) LOGE("onnx vocoder failed -> ggml fallback");
    }
    if (g_npu_mode && decoded && getenv("ZONOS3_NPU_DUMP") != nullptr) {   // debug: assembled audio
        FILE * f = fopen("/sdcard/Android/data/it.zonos3tts/files/npu_dbg/final_f32.raw", "wb");
        if (f) { fwrite(audio.data(), 4, audio.size(), f); fclose(f); }
    }
    if (!decoded) {
        if (!g_zac_loaded) {
            // fallback after the release: load the ggml decoder on demand
            const std::string zp = mp_find_companion(g_backbone_path, MP_DEFAULT_ZAC);
            tlog("vocoder ggml reload (fallback)=%s\n", zp.c_str());
            if (zp.empty() || !zac_load(g_zac, zp.c_str(), false)) { LOGE("vocoder reload failed"); return nullptr; }
            g_zac_loaded = true;
        }
        if (!zac_decode(g_zac, stream.data(), total, ncb, eos_stream, audio)) { LOGE("vocoder decode failed"); return nullptr; }
    }
    const size_t drop = std::min(audio.size(), (size_t) gap_rows * (size_t) spf);
    audio.erase(audio.begin(), audio.begin() + drop);
    for (float & v : audio) v *= g_gain;
    zonos3_soft_limit(audio.data(), audio.size());
    // 12 ms fade-out: the eos cut lands right where the model ends the voice; the fade
    // guarantees a zero-amplitude boundary (no click at the phrase junction)
    {
        const size_t fade = std::min<size_t>(audio.size(), (size_t)(g_zac_rate * 0.012));
        for (size_t i = 0; i < fade; ++i)
            audio[audio.size() - fade + i] *= (float) i / (float) fade;
    }
    tlog("  vocoder=%.0f rows=%d total_ms=%.0f\n", now_ms() - t0, total, now_ms() - t_all);

    jfloatArray out = env->NewFloatArray((jsize) audio.size());
    if (out) env->SetFloatArrayRegion(out, 0, (jsize) audio.size(), audio.data());
    return out;
}

// Engine state for the UI: "mmap=on|off;vocoder=npu|onnx|ggml|off;npu=ready|err;threads=N;rate=Hz".
extern "C" JNIEXPORT jstring JNICALL
Java_it_zonos3tts_ZonosEngine_nativeInfo(JNIEnv * env, jobject) {
    char buf[224];
    snprintf(buf, sizeof buf, "mmap=%s;vocoder=%s;npu=%s;threads=%d;rate=%d",
             g_loaded ? (g_model.mm_addr ? "on" : "off") : "-",
             (g_npu_mode && qnnrt::ready()) ? "npu" : (g_ort_zac ? "onnx" : (g_zac_loaded ? "ggml" : "off")),
             g_npu_ready ? "ready" : g_npu_err.c_str(), engine_threads(), g_zac_rate);
    return env->NewStringUTF(buf);
}

// Load the QNN runtime libraries and restore the two DSP context binaries.
// _libDir_ is the app's nativeLibraryDir (holds the bundled libQnn*.so), _adspPath_ is the
// ADSP_LIBRARY_PATH value (DSP skeleton dir(s), ';'-separated), _npuDir_ holds
// zac_sub9_rope.bin + zac_head_v2.bin. Returns "" on success, an error description otherwise.
extern "C" JNIEXPORT jstring JNICALL
Java_it_zonos3tts_ZonosEngine_nativePrepareNpu(JNIEnv * env, jobject,
                                               jstring libDir, jstring adspPath, jstring npuDir) {
    const std::string libs = to_str(env, libDir);
    const std::string adsp = to_str(env, adspPath);
    const std::string dir = to_str(env, npuDir);
    const double t0 = now_ms();
    const std::string e = qnnrt::init(libs, adsp, dir + "/zac_sub9_rope.bin", dir + "/zac_head_v2.bin");
    g_npu_ready = e.empty();
    g_npu_err = e.empty() ? "ready" : e;
    tlog("npu init: %s (%.0f ms)\n", g_npu_ready ? "OK" : e.c_str(), now_ms() - t0);
    LOGI("npu init: %s", g_npu_err.c_str());
    return env->NewStringUTF(e.c_str());
}

// UI switch: use the DSP vocoder on the next syntheses (when it initialized).
extern "C" JNIEXPORT void JNICALL
Java_it_zonos3tts_ZonosEngine_nativeSetNpuMode(JNIEnv *, jobject, jboolean on) {
    g_npu_mode = on != JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_it_zonos3tts_ZonosEngine_nativeNpuState(JNIEnv * env, jobject) {
    return env->NewStringUTF(qnnrt::state().c_str());
}

extern "C" JNIEXPORT jint JNICALL
Java_it_zonos3tts_ZonosEngine_nativeSampleRate(JNIEnv *, jobject) {
    return g_zac_rate;
}

extern "C" JNIEXPORT void JNICALL
Java_it_zonos3tts_ZonosEngine_nativeReset(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> synth_lock(g_synth_mutex);
    kv_close();  // with the prefix cache there is no pollution; this just frees memory
}

extern "C" JNIEXPORT void JNICALL
Java_it_zonos3tts_ZonosEngine_nativeFree(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> init_lock(g_init_mutex);
    if (!g_loaded) return;
    std::lock_guard<std::mutex> synth_lock(g_synth_mutex);
    release_all();
}
