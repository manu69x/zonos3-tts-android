// qnn_rt.cpp — see qnn_rt.h. Uses the QNN C API through the versioned interface struct;
// the SystemContext helpers (context-binary metadata) are dlsym'ed from libQnnSystem.so,
// so this translation unit has no link-time dependency on the QAIRT libraries.
//
// When the QAIRT headers are not vendored (qnn-include/, see qnn-runtime/README.md) the
// whole module compiles to stubs and the engine keeps the CPU vocoder.
//
// Threading: no internal locking — every call happens on the app's single synthesis thread.
// Memory: context binaries are mmap'ed (no 300 MB anonymous peak) and unmapped right after
// QnnContext_createFromBinary; the weights live on the DSP side from then on.
#include "qnn_rt.h"

#include <android/log.h>

#if !__has_include("QnnContext.h")
namespace qnnrt {  // QAIRT headers not vendored: NPU acceleration unavailable in this build
std::string init(const std::string &, const std::string &, const std::string &, const std::string &) {
    return "QAIRT headers not vendored (see qnn-runtime/README.md)";
}
bool ready() { return false; }
void free() {}
bool runChunk(const int32_t *, std::vector<float> &) { return false; }
std::string state() { return "QAIRT not vendored"; }
}  // namespace qnnrt
#else

#include <dlfcn.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnInterface.h"
#include "QnnLog.h"
#include "QnnTensor.h"
#include "QnnTypes.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"

#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "zonos3-qnn", __VA_ARGS__)

namespace qnnrt {
namespace {

// The chunk geometry of the vocoder export (see zonos3_jni.cpp: ORT_T = 112 frames).
constexpr uint32_t CODES_T = 112;
constexpr uint32_t CODES_C = 10;
constexpr uint32_t HIDDEN_T = 1792;                    // iSTFT frames per chunk (240 Hz)
constexpr uint32_t HIDDEN_C = 768;
constexpr uint32_t AUDIO_SAMPLES = 329280;             // 112 frames * 2940 samples/frame

// Interface fields are looked up through the QNN_INTERFACE_VER_NAME union member, which the
// headers expand to the version struct these bundled libraries provide.
#define IFACE (g_iface.QNN_INTERFACE_VER_NAME)

QnnInterface_t g_iface{};
bool g_iface_ok = false;
void * g_htp_lib = nullptr;
void * g_sys_lib = nullptr;
Qnn_LogHandle_t g_log = nullptr;
Qnn_DeviceHandle_t g_device = nullptr;
Qnn_BackendHandle_t g_backend = nullptr;

// libQnnSystem.so does not export the QnnSystemContext_* symbols on Android: they are
// reached through the versioned system interface (QnnSystemInterface_getProviders).
QnnSystemInterface_t g_sys_iface{};
bool g_sys_iface_ok = false;
#define SYSIFACE (g_sys_iface.QNN_SYSTEM_INTERFACE_VER_NAME)

struct GraphRt {
    Qnn_ContextHandle_t ctx = nullptr;
    Qnn_GraphHandle_t graph = nullptr;
    std::string inName, outName;
    uint32_t inId = 0, outId = 0;
    std::vector<uint32_t> inDims, outDims;
    Qnn_DataType_t inType = QNN_DATATYPE_INT_32, outType = QNN_DATATYPE_FLOAT_16;
    size_t inBytes = 0, outBytes = 0;
};

GraphRt g_bb;    // backbone: codes [1,112,10] int32 -> hidden [1,768,1792] fp16
GraphRt g_head;  // head:     hidden [1,1792,768] fp16 -> audio [1,1,329280] fp16

bool g_ready = false;
std::string g_state = "not initialized";

std::vector<uint16_t> g_bb_out;      // [768*1792]
std::vector<uint16_t> g_head_in;     // [1792*768]
std::vector<uint16_t> g_audio_f16;   // reused fp16 chunk output [329280]
std::vector<uint16_t> g_head_out;    // [329280] fp16 chunk output (debug dump)
std::vector<int32_t> g_last_codes;   // [112*10] of the last chunk
bool g_dump_on = false;
std::string g_dump_dir;

std::string err(const std::string & what, Qnn_ErrorHandle_t e) {
    std::string out = what;
    if (e != QNN_SUCCESS && IFACE.errorGetMessage) {
        const char * msg = nullptr;
        if (IFACE.errorGetMessage(e, &msg) == QNN_SUCCESS && msg) out += std::string(": ") + msg;
    }
    return out;
}

// Tensor metadata copy from the SystemContext info (handles V1 and V2 layouts).
struct TensorMeta {
    uint32_t id = 0;
    std::string name;
    std::vector<uint32_t> dims;
    Qnn_DataType_t type = QNN_DATATYPE_FLOAT_32;
};

TensorMeta metaOf(const Qnn_Tensor_t & t) {
    TensorMeta m;
    if (t.version == QNN_TENSOR_VERSION_1) {
        m.id = t.v1.id;
        if (t.v1.name) m.name = t.v1.name;
        m.type = t.v1.dataType;
        m.dims.assign(t.v1.dimensions, t.v1.dimensions + t.v1.rank);
    } else {
        m.id = t.v2.id;
        if (t.v2.name) m.name = t.v2.name;
        m.type = t.v2.dataType;
        m.dims.assign(t.v2.dimensions, t.v2.dimensions + t.v2.rank);
    }
    return m;
}

size_t bytesOfType(Qnn_DataType_t t, size_t elems) {
    // QNN encodes the bit width in BCD in the low byte (0x0232 -> "3","2" -> 32 bits)
    const int b = (int) t & 0xFF;
    const int width = (b >> 4) * 10 + (b & 0xF);
    return (size_t) ((width + 7) / 8) * elems;
}

Qnn_Tensor_t makeTensor(const GraphRt & g, bool input, void * data) {
    Qnn_Tensor_t t = QNN_TENSOR_INIT;                   // V1
    if (input) {
        t.v1.id = g.inId;
        t.v1.name = g.inName.c_str();
        t.v1.dataType = g.inType;
        t.v1.rank = (uint32_t) g.inDims.size();
        t.v1.dimensions = const_cast<uint32_t *>(g.inDims.data());
        t.v1.clientBuf.dataSize = (uint32_t) g.inBytes;
    } else {
        t.v1.id = g.outId;
        t.v1.name = g.outName.c_str();
        t.v1.dataType = g.outType;
        t.v1.rank = (uint32_t) g.outDims.size();
        t.v1.dimensions = const_cast<uint32_t *>(g.outDims.data());
        t.v1.clientBuf.dataSize = (uint32_t) g.outBytes;
    }
    t.v1.type = input ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ;
    t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    t.v1.clientBuf.data = data;
    return t;
}

// Parse one context binary: mmap, read the graph metadata, create the context, retrieve the graph.
std::string loadContext(const char * what, const std::string & path, GraphRt & out) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return what + std::string(": cannot open ") + path + ": " + strerror(errno);
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return what + std::string(": cannot stat ") + path;
    }
    const size_t size = (size_t) st.st_size;
    void * buf = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (buf == MAP_FAILED) return what + std::string(": mmap failed: ") + strerror(errno);

    std::string status;
    QnnSystemContext_Handle_t sys = nullptr;
    const QnnSystemContext_BinaryInfo_t * info = nullptr;
    Qnn_ContextBinarySize_t infoNum = 0;
    if (!g_sys_iface_ok || !SYSIFACE.systemContextCreate || !SYSIFACE.systemContextGetBinaryInfo) {
        status = what + std::string(": QnnSystemContext entry points missing");
    } else if (SYSIFACE.systemContextCreate(&sys) != QNN_SUCCESS || !sys) {
        status = what + std::string(": QnnSystemContext_create failed");
    } else if (SYSIFACE.systemContextGetBinaryInfo(sys, buf, (Qnn_ContextBinarySize_t) size,
                                                  &info, &infoNum) != QNN_SUCCESS || !info) {
        status = what + std::string(": getBinaryInfo failed");
    } else {
        // the outer BinaryInfo exists in three layouts: pick the graphs list by version
        const QnnSystemContext_GraphInfo_t * gi = nullptr;
        uint32_t nGraphs = 0;
        switch (info->version) {
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1:
                gi = info->contextBinaryInfoV1.graphs;
                nGraphs = info->contextBinaryInfoV1.numGraphs;
                break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2:
                gi = info->contextBinaryInfoV2.graphs;
                nGraphs = info->contextBinaryInfoV2.numGraphs;
                break;
            case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3:
                gi = info->contextBinaryInfoV3.graphs;
                nGraphs = info->contextBinaryInfoV3.numGraphs;
                break;
            default:
                break;
        }
        const uint32_t gv = nGraphs >= 1 ? (uint32_t) gi[0].version : 0;
        if (nGraphs < 1 || gi == nullptr || gv < 1 || gv > 3) {
            status = what + std::string(": unsupported binary/graph info version ")
                     + std::to_string((int) info->version) + "/" + std::to_string((int) gv);
        } else {
            // GraphInfo V1..V3 share the leading fields (name, inputs, outputs)
            const QnnSystemContext_GraphInfoV1_t & g = gi[0].graphInfoV1;
            if (g.numGraphInputs != 1 || g.numGraphOutputs != 1) {
                status = what + std::string(": expected 1 input / 1 output, got ")
                         + std::to_string(g.numGraphInputs) + "/" + std::to_string(g.numGraphOutputs);
            } else {
                const TensorMeta in = metaOf(g.graphInputs[0]);
                const TensorMeta ot = metaOf(g.graphOutputs[0]);
                out.inName = in.name;
                out.outName = ot.name;
                out.inId = in.id;
                out.outId = ot.id;
                out.inDims = in.dims;
                out.outDims = ot.dims;
                out.inType = in.type;
                out.outType = ot.type;
                size_t elems = 1;
                for (uint32_t d : in.dims) elems *= d;
                out.inBytes = bytesOfType(in.type, elems);
                elems = 1;
                for (uint32_t d : ot.dims) elems *= d;
                out.outBytes = bytesOfType(ot.type, elems);

                Qnn_ErrorHandle_t e = IFACE.contextCreateFromBinary(
                    g_backend, g_device, nullptr, buf, (Qnn_ContextBinarySize_t) size,
                    &out.ctx, nullptr);
                if (e != QNN_SUCCESS) {
                    status = err(what + std::string(": contextCreateFromBinary"), e);
                } else {
                    e = IFACE.graphRetrieve(out.ctx, g.graphName, &out.graph);
                    if (e != QNN_SUCCESS) {
                        status = err(what + std::string(": graphRetrieve"), e);
                    } else {
                        __android_log_print(ANDROID_LOG_INFO, "zonos3-qnn",
                                            "%s: graph %s in %s [%u,%u,%u] out %s [%u,%u,%u]",
                                            what, g.graphName, in.name.c_str(),
                                            in.dims.size() > 1 ? in.dims[1] : 0,
                                            in.dims.size() > 2 ? in.dims[2] : 0,
                                            in.dims.size() > 3 ? in.dims[3] : 0,
                                            ot.name.c_str(),
                                            ot.dims.size() > 1 ? ot.dims[1] : 0,
                                            ot.dims.size() > 2 ? ot.dims[2] : 0,
                                            ot.dims.size() > 3 ? ot.dims[3] : 0);
                    }
                }
            }
        }
    }
    if (sys) SYSIFACE.systemContextFree(sys);
    munmap(buf, size);
    return status;
}

// Cache-blocked fp16 transpose [C,T] -> [T,C] (backbone output -> head input layout).
void transpose_f16(const uint16_t * src, uint16_t * dst, int C, int T) {
    constexpr int TILE = 32;
    for (int c0 = 0; c0 < C; c0 += TILE)
        for (int t0 = 0; t0 < T; t0 += TILE) {
            const int cm = std::min(c0 + TILE, C), tm = std::min(t0 + TILE, T);
            for (int c = c0; c < cm; ++c)
                for (int t = t0; t < tm; ++t)
                    dst[(size_t) t * C + c] = src[(size_t) c * T + t];
        }
}

// IEEE 754 half -> single (bit-level; (float) uint16 would convert the integer pattern!)
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;                                   // +-0
        } else {                                           // subnormal -> normalized single
            int e = -1;
            while (!(man & 0x400)) { man <<= 1; --e; }
            man &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 + e) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);           // inf / nan
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

}  // namespace

std::string init(const std::string & libDir,
                 const std::string & adspPath,
                 const std::string & ctxBackbone,
                 const std::string & ctxHead) {
    free();
    g_state = "loading libraries";

    // The DSP loads its skeleton library from ADSP_LIBRARY_PATH; the trailing ';' keeps
    // the default firmware paths.
    setenv("ADSP_LIBRARY_PATH", (adspPath + ";").c_str(), 1);

    // libQnnHtp dlopens its V79 stub by bare soname; the Android linker resolves bare names
    // from the paths captured at process start (which exclude the app's lib dir), so preload
    // the stub by absolute path — the later bare dlopen then finds it already resident.
    void * stub = dlopen((libDir + "/libQnnHtpV79Stub.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!stub) {
        g_state = std::string("dlopen libQnnHtpV79Stub.so: ") + dlerror();
        return g_state;
    }

    g_htp_lib = dlopen((libDir + "/libQnnHtp.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_htp_lib) {
        g_state = std::string("dlopen libQnnHtp.so: ") + dlerror();
        return g_state;
    }
    g_sys_lib = dlopen((libDir + "/libQnnSystem.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_sys_lib) {
        g_state = std::string("dlopen libQnnSystem.so: ") + dlerror();
        return g_state;
    }
    auto sysGetProviders = (Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t ***, uint32_t *))
        dlsym(g_sys_lib, "QnnSystemInterface_getProviders");
    if (!sysGetProviders) {
        g_state = "QnnSystemInterface_getProviders missing";
        return g_state;
    }
    const QnnSystemInterface_t ** sysProviders = nullptr;
    uint32_t nSysProviders = 0;
    if (sysGetProviders(&sysProviders, &nSysProviders) != QNN_SUCCESS || !sysProviders || nSysProviders < 1) {
        g_state = "no QNN system interface providers";
        return g_state;
    }
    memcpy(&g_sys_iface, sysProviders[0], sizeof(QnnSystemInterface_t));
    g_sys_iface_ok = true;

    auto getProviders = (Qnn_ErrorHandle_t (*)(const QnnInterface_t ***, uint32_t *))
        dlsym(g_htp_lib, "QnnInterface_getProviders");
    if (!getProviders) {
        g_state = "QnnInterface_getProviders missing";
        return g_state;
    }
    const QnnInterface_t ** providers = nullptr;
    uint32_t nProviders = 0;
    if (getProviders(&providers, &nProviders) != QNN_SUCCESS || !providers || nProviders < 1) {
        g_state = "no QNN interface providers";
        return g_state;
    }
    g_iface = *providers[0];
    g_iface_ok = true;

    if (IFACE.logCreate(nullptr, QNN_LOG_LEVEL_ERROR, &g_log) != QNN_SUCCESS) g_log = nullptr;
    if (IFACE.deviceCreate(g_log, nullptr, &g_device) != QNN_SUCCESS) {
        g_state = "QnnDevice_create failed (DSP busy or firmware missing)";
        return g_state;
    }
    if (IFACE.backendCreate(g_log, nullptr, &g_backend) != QNN_SUCCESS) {
        g_state = "QnnBackend_create failed";
        return g_state;
    }

    g_state = "restoring contexts";
    std::string status = loadContext("backbone", ctxBackbone, g_bb);
    if (status.empty()) status = loadContext("head", ctxHead, g_head);
    if (!status.empty()) {
        free();
        g_state = status;
        return g_state;
    }

    g_bb_out.assign((size_t) HIDDEN_C * HIDDEN_T, 0);
    g_head_in.assign((size_t) HIDDEN_C * HIDDEN_T, 0);
    g_ready = true;
    g_state = "ready";
    return "";
}

bool ready() { return g_ready; }

void free() {
    g_ready = false;
    for (GraphRt * g : {&g_bb, &g_head}) {
        if (g->ctx && g_iface_ok) IFACE.contextFree(g->ctx, nullptr);
        g->ctx = nullptr;
        g->graph = nullptr;
    }
    if (g_backend && g_iface_ok) { IFACE.backendFree(g_backend); g_backend = nullptr; }
    if (g_device && g_iface_ok) { IFACE.deviceFree(g_device); g_device = nullptr; }
    if (g_log && g_iface_ok) { IFACE.logFree(g_log); g_log = nullptr; }
    g_iface_ok = false;
    g_sys_iface_ok = false;
    if (g_sys_lib) { dlclose(g_sys_lib); g_sys_lib = nullptr; }
    if (g_htp_lib) { dlclose(g_htp_lib); g_htp_lib = nullptr; }
    g_bb_out.clear();
    g_head_in.clear();
    g_state = "not initialized";
}

bool runChunk(const int32_t * codesT, std::vector<float> & audio) {
    if (!g_ready) return false;
    audio.resize(AUDIO_SAMPLES);

    if (g_dump_on) {
        g_last_codes.assign(codesT, codesT + (size_t) CODES_T * CODES_C);
        g_dump_on = false;                            // only the next chunk gets dumped
    }

    Qnn_Tensor_t inB = makeTensor(g_bb, true, const_cast<int32_t *>(codesT));
    Qnn_Tensor_t outB = makeTensor(g_bb, false, g_bb_out.data());
    Qnn_ErrorHandle_t e = IFACE.graphExecute(g_bb.graph, &inB, 1, &outB, 1, nullptr, nullptr);
    if (e != QNN_SUCCESS) {
        g_state = err("backbone execute", e);
        LOGE("%s", g_state.c_str());
        return false;
    }

    transpose_f16(g_bb_out.data(), g_head_in.data(), (int) HIDDEN_C, (int) HIDDEN_T);

    Qnn_Tensor_t inH = makeTensor(g_head, true, g_head_in.data());
    g_audio_f16.resize(AUDIO_SAMPLES);
    Qnn_Tensor_t outH = makeTensor(g_head, false, g_audio_f16.data());
    e = IFACE.graphExecute(g_head.graph, &inH, 1, &outH, 1, nullptr, nullptr);
    if (e != QNN_SUCCESS) {
        g_state = err("head execute", e);
        LOGE("%s", g_state.c_str());
        return false;
    }
    if (!g_dump_dir.empty()) g_head_out = g_audio_f16;  // keep for dumpLastChunk

    for (uint32_t i = 0; i < AUDIO_SAMPLES; ++i)
        audio[i] = f16_to_f32(g_audio_f16[i]);          // proper half->single conversion
    return true;
}

void dumpLastChunk(const std::string & dir) {
    if (g_last_codes.empty()) {                         // arm: capture the next chunk
        g_dump_on = true;
        g_dump_dir = dir;
        if (!dir.empty()) mkdir(dir.c_str(), 0775);
        return;
    }
    if (g_head_out.empty()) return;
    const auto write = [](const std::string & path, const void * data, size_t bytes) {
        FILE * f = fopen(path.c_str(), "wb");
        if (f) { fwrite(data, 1, bytes, f); fclose(f); }
    };
    write(g_dump_dir + "/codesT.raw", g_last_codes.data(), g_last_codes.size() * 4);
    write(g_dump_dir + "/bb_out_f16.raw", g_bb_out.data(), g_bb_out.size() * 2);
    write(g_dump_dir + "/head_in_f16.raw", g_head_in.data(), g_head_in.size() * 2);
    write(g_dump_dir + "/head_out_f16.raw", g_head_out.data(), g_head_out.size() * 2);
    LOGE("dumpLastChunk: written to %s", g_dump_dir.c_str());
    g_dump_dir.clear();
    g_head_out.clear();
    g_last_codes.clear();
}

std::string state() { return g_state; }

}  // namespace qnnrt

#endif  // __has_include("QnnContext.h")
