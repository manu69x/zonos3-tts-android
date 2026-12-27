# Third-party notices

This project embeds and builds on several upstream projects. This file is an
informative summary, not legal advice; the authoritative license texts are in
`licenses/upstream/`.

## ZONOS3-Mini (Zyphra)

- Source code (the ggml inference core in `servers/ggml`, the `zyphra-textnorm`
  text normalizer, and the bundled default voices in `app/src/main/assets/voices/`):
  https://github.com/Zyphra/ZONOS3-Mini — MIT license
  (`licenses/upstream/LICENSE`, `licenses/upstream/NOTICE`).
- Model weights (the backbone GGUF, the codec/vocoder GGUF and the ONNX vocoder
  export built from them, downloadable from Hugging Face or from this project's
  releases): **Apache-2.0** per the model card at
  https://huggingface.co/Zyphra/ZONOS3-Mini.
- The core sources are patched by `patches/` (file-backed model loading, the
  Android textnorm library path); the patches are MIT-licensed like the rest of
  this repository and are applied on top of the pinned upstream commit.

## ggml (llama.cpp lineage)

Built from the `servers/ggml/ggml` submodule of ZONOS3-Mini (pinned commit, plus
the patches the upstream repository itself applies at configure time). MIT
license, Copyright (c) 2013-2026 The ggml authors. Only the CPU backend ships in
the APK.

## zyphra-textnorm

Rust static library (C ABI) from https://github.com/Zyphra/zyphra-textnorm,
linked into the native library. License: `MIT AND Apache-2.0 AND Unicode-3.0`;
it derives from NVIDIA NeMo text processing (Apache-2.0), sacremoses (MIT) and
CLDR r49 (Unicode-3.0). Full texts:
`licenses/upstream/third-party/nemo-Apache-2.0.txt`,
`licenses/upstream/third-party/sacremoses-MIT.txt`,
`licenses/upstream/third-party/unicode-3.0.txt`.

## ONNX Runtime

`libonnxruntime.so` and its C API header come from the official
`onnxruntime-android` AAR (version 1.23.0, Maven Central). MIT license,
Copyright (c) Microsoft Corporation.

## Qualcomm QAIRT/QNN runtime (optional NPU path)

The optional Hexagon DSP vocoder uses the Qualcomm **QAIRT/QNN** runtime (Qualcomm AI
Runtime Community, version 2.52.0.261104):

- `libQnnHtp.so`, `libQnnHtpV79Stub.so`, `libQnnSystem.so` (Android ARM64 libraries) and
  `libQnnHtpV79Skel.so` (the Hexagon V79 DSP skeleton, shipped as an app asset).
- The QAIRT C headers (`qnn-include/QNN/`) are compiled into `libzonos3tts.so` when present.

These are **proprietary Qualcomm materials under the Qualcomm QAIRT SDK license** (not MIT
and not Apache-2.0; the license text is not in this repository). They are **not committed**
in the source tree (`qnn-runtime/` is ignored); the prebuilt APK in `apk/` and the release
assets embed them. Without them the app builds and runs with the CPU vocoder only.
`libcdsprpc.so` (the Qualcomm FastRPC client) is a device vendor library loaded at runtime
from the system, not redistributed here. The DSP context binaries are compiled from this
project's own ONNX rewrites with the QAIRT converter and generated on-device; they are not
distributed either.

## Vendored headers compiled into the core

Part of the upstream `servers/ggml` build (and therefore of the shipped native
library):

- cpp-httplib 0.18.3 — MIT
- nlohmann/json 3.11.3 — MIT
- json-schema-validator 2.3.0 — MIT
- pocketfft (header-only) — BSD-3-Clause
- LMDB 0.9.36 — OpenLDAP Public License 2.8
  (`licenses/upstream/third-party/` does not include its text; see
  https://www.openldap.org/software/release/license.html)

## Bundled voices

The 30 reference-voice files under `app/src/main/assets/voices/` are the
`.codes.npy` files shipped with the upstream ZONOS3-Mini repository
(`assets/default_voices`), reorganized by language folder. They are distributed
under the upstream repository's license; the clips they were derived from are
Zyphra's default voice set, not recordings of any private individual.

## This project's own code

Everything else (Android app, JNI bridge, patches, build scripts) is MIT — see
`LICENSE`.
