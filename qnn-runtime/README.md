# qnn-runtime/ — Qualcomm QAIRT runtime (staged at build time, not committed)

This folder holds the Qualcomm **QAIRT/QNN** runtime libraries that enable the optional NPU
(Hexagon DSP) vocoder. The libraries are proprietary Qualcomm materials under the QAIRT SDK
license, so git tracks only this README; `scripts/build.sh` stages them into the app.

Layout expected by `scripts/build.sh`:

```
qnn-runtime/
  arm64-v8a/libQnnHtp.so          # HTP backend (about 4.9 MB)
  arm64-v8a/libQnnHtpV79Stub.so   # V79 DSP stub  (about 0.8 MB)
  arm64-v8a/libQnnSystem.so       # context-binary metadata reader (4.2 MB)
  dsp/libQnnHtpV79Skel.so         # Hexagon skeleton ELF, shipped as an asset (13.6 MB)
```

The runtime also needs the QAIRT C headers for `qnn_rt.cpp`, in
`app/src/main/cpp/qnn-include/QNN/` (all `*.h` plus `System/*.h`); that directory is not
committed either. Without the headers, `qnn_rt.cpp` builds against a CPU-only stub (the NPU
path compiles to "QAIRT headers not vendored").

Where to get the files (QAIRT 2.52.0.261104, Qualcomm AI Runtime Community — free download
from Qualcomm after registration):

- `include/QNN/` → `app/src/main/cpp/qnn-include/QNN/`
- `lib/aarch64-android/libQnnHtp.so`, `libQnnHtpV79Stub.so`, `libQnnSystem.so` → `arm64-v8a/`
- `lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so` → `dsp/`

At build time `scripts/build.sh` copies `arm64-v8a/*.so` into `jniLibs` and `dsp/*.so` into
`app/src/main/assets/qnn/` (the app extracts the skeleton into its private dir on first use).
Without this folder the app still builds and runs — the NPU switch stays inert and the
vocoder runs on the CPU. The prebuilt APK in `apk/` and the GitHub release already include
these libraries.

The DSP **context binaries** (`zac_sub9_rope.bin`, `zac_head_v2.bin`, ~400 MB, SoC-specific)
are *not* part of the APK either: they are generated **on-device** with
`qnn-context-binary-generator` from the rewritten vocoder ONNX and copied to `models/npu/`
(see the main README, "NPU acceleration", and `tools/npu/README.md` for the exact commands).
