// qnn_rt.h — minimal QNN runtime client for the vocoder graphs on the Hexagon DSP (HTP).
//
// Loads the bundled QAIRT libraries at runtime (dlopen from the app's nativeLibraryDir),
// restores the two prepared context binaries (backbone + iSTFT head) and executes one
// 112-frame vocoder chunk per call. No model libraries are needed at runtime: the tensor
// metadata is read from the context binaries themselves (QnnSystemContext).
//
// The graphs were generated on-device with qnn-context-binary-generator from the ONNX
// rewrites (see tools/npu/README.md): context binary = weights compiled for this SoC.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qnnrt {

/// dlopen the QNN libraries from _libDir_, point ADSP_LIBRARY_PATH at _adspPath_ (the DSP
/// skeleton), restore _ctxBackbone_/_ctxHead_ and retrieve the graphs.
/// Returns "" on success, an error description otherwise.
std::string init(const std::string & libDir,
                 const std::string & adspPath,
                 const std::string & ctxBackbone,
                 const std::string & ctxHead);

/// Release contexts, graphs, device, backend and unload the libraries.
void free();

/// init() succeeded and free() has not been called.
bool ready();

/// One vocoder chunk, exactly like the ORT chunking in zonos3_jni.cpp:
///   codesT  [112][10] int32 — the transposed codes of the padded window (QNN layout)
///   audio   receives 329280 float samples (the full chunk; the caller keeps its slice)
/// Returns false (and logs) on failure; the caller should fall back to the CPU path.
bool runChunk(const int32_t * codesT, std::vector<float> & audio);

/// One-line state for the UI ("HTP v79 ok" / error description).
std::string state();

/// Debug: writes the buffers of the last executed chunk (codesT, backbone out, head in/out)
/// as raw files into _dir_ (created if needed). For offline comparison against ORT.
void dumpLastChunk(const std::string & dir);

}  // namespace qnnrt
