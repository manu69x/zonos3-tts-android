# Zonos3 TTS for Android

<p align="center">
  <img src="docs/og-banner.png" alt="Zonos3 TTS for Android — free offline on-device neural text-to-speech engine app" width="720">
</p>

**Zonos3 TTS for Android is a free, offline, on-device neural text-to-speech (TTS) engine app**
(Android 9+, tested on Android 16), built on
[Zyphra's open-source ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (800M-parameter
MoE, ~100M active per token). It installs as the Android *system TTS engine*: any app that can
speak — screen readers, e-book readers, launchers, accessibility tools — can use its voices,
with no network access at all.

**Download:** [APK v0.2.0-alpha](https://github.com/manu69x/zonos3-tts-android/releases/download/v0.2.0-alpha/zonos3-tts-v0.2.0-alpha.apk)
· [Releases](https://github.com/manu69x/zonos3-tts-android/releases) ·
[Source code](https://github.com/manu69x/zonos3-tts-android)

- **30 bundled voices in 10 languages** (the official Zonos3 default voice set), and
  **text normalization in 43 languages** (numbers, dates, units → spoken form)
- **Voice cloning**: create a reference from ~10–60 s of any audio, then import it from the
  app's Voices card — no adb needed (see [Cloning a voice](#cloning-a-voice))
- **CPU by default; optional Hexagon NPU (DSP)** for the vocoder: a switch in the app moves
  the vocoder to the Qualcomm Hexagon DSP via QAIRT/QNN — measured ~7× faster per chunk on
  the tested device (see [NPU acceleration](#npu-acceleration-hexagon-dsp-optional))
- **Everything on the phone**: no cloud, no telemetry, no INTERNET permission

> **Status: alpha (v0.2.0-alpha).** It works well for its author on one high-end device (specs
> and measured numbers below), but only that one device has been tested. Expect rough edges,
> and please report anything you find.

---

## Table of contents

1. [How it works](#how-it-works)
2. [What works / what is still missing](#what-works--what-is-still-missing)
3. [Tested hardware and measured performance](#tested-hardware-and-measured-performance)
4. [Installation](#installation)
5. [Languages and voices](#languages-and-voices)
6. [Cloning a voice](#cloning-a-voice)
7. [NPU acceleration (Hexagon DSP, optional)](#npu-acceleration-hexagon-dsp-optional)
8. [Building from source](#building-from-source)
9. [Model files](#model-files)
10. [Troubleshooting](#troubleshooting)
11. [FAQ](#frequently-asked-questions-faq)
12. [Roadmap](#roadmap)
13. [License and credits](#license-and-credits)

---

## How it works

The app registers an Android `TextToSpeechService`. One synthesis request is handled like
this:

```
text ──► text normalization (Rust, in-process, per-language grammar)
     ──► backbone (800M MoE LM, ggml, CPU) ──► codec codes [frames × 10] ──► vocoder ──► 44.1 kHz PCM
```

- **Backbone** — the ZONOS3-Mini language model runs through the
  [ggml](https://github.com/ggml-org/ggml) inference core from the upstream repository, on
  the CPU only. Weights are **memory-mapped** (`PROT_READ`): model pages are clean,
  file-backed pages, so when the OS reclaims them under memory pressure it just drops them
  and re-reads from flash later, instead of compressing gigabytes of anonymous memory into
  zRAM. This is the difference between "the phone freezes for a minute on the first request
  after idle" and "it just works"; it cost ~5% decode speed and is worth every millisecond.
- **Prefix cache** — every sentence is conditioned on a constant speaker/reference prefix.
  The engine prefills that prefix **once** per voice, snapshots the resulting K/V rows and
  the recurrent (GDN) state, and replays the snapshot for every following sentence. Each
  sentence is still synthesized with exactly the training-format prompt (fresh EOS, silence
  lead-in), so nothing leaks between sentences — cancellations and app restarts are
  harmless, and they cost nothing.
- **Vocoder** — the neural codec decoder. The default path is the ONNX export, quantized to
  8-bit block weights and served by [ONNX Runtime](https://onnxruntime.ai) (long chunks are
  decoded in overlapping windows to hide the iSTFT tail); the upstream ggml decoder is kept as
  an automatic fallback. The ONNX path is ~4× faster than the ggml decoder on the same CPU.
  The optional **NPU path** runs the same decoder as two fp16 QNN context graphs (the conv
  stages and the iSTFT head) on the Hexagon DSP through the QAIRT/QNN C API, with the same
  chunking and the same overlapping windows; the host converts the fp16 tensors and transposes
  between the graphs. Every failure falls back to ONNX Runtime, then ggml.
- **Multilingual** — the request's locale selects one of the 43 text-normalization
  grammars from the upstream language registry (`it`, `en_us`, `de`, `ja`, `cmn`, …); any
  voice can speak any language.
- **Settings screen** — Material3 cards built in code: an **Engine** card (vocoder CPU/NPU
  switch, state, self-test), a **Voices** card (default voice picker grouped by language,
  import of a cloned `.codes.npy`), a **Models** card (downloaded files, NPU contexts, download
  buttons) and a **Diagnostics** card (logs, battery exemption). Settings persist in
  `SharedPreferences`; switching the vocoder sends a reload command to the already-running
  service (no TTS rebind, no audio lost).

The service keeps a **persistent low-priority notification**: vendor ROMs on Android 16
kill or freeze cached TTS services between requests, and a foreground service is the only
reliable way we found to survive idle. A `BootReceiver` restarts it after reboot/app
update, and the app asks for a battery-optimization exemption.

## What works / what is still missing

**Works (in daily use by the author since November 2026):**

- System TTS engine: negotiation, voices, per-request language, cancellation, streaming
  audio to the framework
- 30 bundled voices, 10 languages; per-request locale selects text normalization
- Long-text reading (sentence grouping, overlapping vocoder chunks, natural pauses,
  fade-outs at phrase ends, 60 s decode budget per sentence group)
- Memory-mapped backbone: no zRAM swap storms, survives hours of idle
- Number/date/unit normalization per language (e.g. "42" → "forty-two"/"quarantadue")
- Silent process-death recovery: re-init on demand, logs written for `adb` post-mortems
- Material3 settings screen: CPU/NPU vocoder switch with hot reload, default voice picker,
  in-app import of cloned voices (system file picker, no adb), model downloads, diagnostics
- NPU vocoder: switchable, automatic fallback, validated on the tested SM8750 device

**Still missing / known limitations:**

- **Tested on exactly one device.** ARM64 (arm64-v8a) only; x86_64 emulators will not work
  (the native libraries are arm64-only in the release).
- **The NPU is experimental and SoC-specific.** The DSP context binaries are compiled for a
  SoC (Hexagon V79, tested on SM8750) and generated on-device; other Snapdragon V79 chips are
  untested. The Qualcomm QAIRT runtime libraries are in the prebuilt APK/release but not in
  the source tree (see [NPU acceleration](#npu-acceleration-hexagon-dsp-optional)).
- **The Adreno 830 Vulkan path** produces wrong results with quantized weights upstream and is
  unused; the CPU backbone is fast enough for reading (CPU-only RTF ≈ 0.46).
- **Voice cloning is still two steps**: reference codes are created on a computer with the
  upstream tools, then imported in-app. There is no recording UI inside the app yet.
- **First-request latency**: ~3.5 s cold prefill of the voice prefix + model load
  (~1.5–4 s); a long reading session then sustains ~0.46 RTF on the CPU vocoder, ~0.3 RTF
  with the NPU vocoder.
- The vocoder ONNX export is quantized (8-bit block weights): technically ~27 dB SNR vs the
  fp32 export — inaudible in practice, but it is a lossy step. The NPU path is fp16 and
  measures ~40.5 dB SNR end-to-end against the fp32 export (deterministic, inaudible).
- English sentence splitting relies on `.!?;` and CJK equivalents; exotic punctuation may
  produce longer groups (higher first-audio latency, not incorrect audio).
- Model files total ~1 GB (CPU vocoder), plus ~400 MB of optional DSP contexts in
  `models/npu/`. They live in app-private storage (or app-external storage, which survives
  reinstall only if you keep the folder).
- While the NPU is enabled its contexts stay resident on the DSP (~0.7 GB of system RAM,
  outside the process); they are not released when the engine goes idle yet.
- Downloads rely on the system DownloadManager (no resumable progress bar inside the app).

## Tested hardware and measured performance

All numbers in this document come from this exact device and build:

| | |
|---|---|
| **Device** | nubia Z70 Ultra (model NX733J), MyOS 16.0.6MR (ZTE/nubia ROM) |
| **OS** | Android 16, API level 36, security patch 2026-06-01 |
| **SoC** | Qualcomm SM8750 **Snapdragon 8 Elite** (`ro.soc.model=SM8750`) |
| **CPU** | 8× Oryon (Qualcomm implementer 0x51, part 0x001): 6 prime/mid cores @ 3.532 GHz + 2 @ 4.322 GHz; ARMv9 with dotprod/i8mm/bf16 |
| **RAM** | 11.4 GB usable by Android (`MemTotal`), zRAM swap enabled |
| **Engine** | arm64-v8a, backbone = ggml CPU (4 threads, memory-mapped), vocoder = ONNX Runtime 1.23.0 on the CPU by default; optional QAIRT/QNN 2.52 HTP V79 on the Hexagon DSP |

Measured on that device (release build, battery-powered, screen on):

| Metric | Value |
|---|---|
| Cold start (model load + prefix prefill, model freshly evicted from RAM) | ~3.5 s prefill + 1.5–4 s load |
| Backbone decode, steady state | **7.4 ms / audio frame** (15 fps ⇒ ~111 fps equivalent) |
| Full sentence, warm (CPU vocoder) | 5.9 s of audio in 2.7 s (RTF ≈ **0.46**), 23.2 s of audio in 10.9 s |
| Vocoder (ONNX, 8-bit), per 112-frame chunk | ~2.5 s (≈ 0.20 RTF on its own) |
| Vocoder on the NPU, per 112-frame chunk | **~0.4 s** (stages graph ~199 ms average, head ~194 ms) |
| Same sentence (9.0 s audio, 2 chunks) in-app: NPU vs CPU vocoder | **0.81–0.87 s vs 5.89 s** — about 7× |
| Long sentence (39.1 s audio, 597 codec frames), NPU end-to-end | RTF ≈ **0.31** (decode + vocoder) |
| Resident memory after a synthesis (CPU path) | ~2.7 GB PSS total — **1.9 GB of it file-backed** (backbone), ~0.7 GB anonymous (KV cache + vocoder); NPU contexts add ~0.7 GB outside the process |
| After 26 h idle, first request | 4.4 s of audio in 6.7 s (includes re-reading the model from flash) — no freeze |

NPU quality and stability (measured with the on-device tools and the app's own path):

| Check | Result |
|---|---|
| DSP stages graph vs fp32 ONNX Runtime (same codes) | SNR 46.0 dB (deterministic, bit-identical across runs) |
| DSP head graph vs fp32 reference | SNR 42.0 dB |
| End-to-end DSP chain (stages → transpose → head) | SNR **40.5 dB** |
| Consecutive inferences per graph | 100 without a hang or a failed inference |
| Context restore | ~0.3 s for the head graph; 0.34–1.1 s in-app for both graphs (median ~0.6 s) |
| DSP memory while enabled (`MemAvailable` delta) | ~0.41–0.45 GB (stages) + ~0.27–0.30 GB (head) ≈ 0.7 GB, freed when the process exits |

**Minimum sensible hardware:** anything with ≥6 GB free RAM and a recent 8-core ARM CPU
should work; on slower chips expect proportionally higher RTF (the engine is real-time when
RTF < 1). The backbone GGUF is the official `Q4_0-expert/Q8_0-mixer` PTQ file — no exotic
quantization. For the NPU you additionally need a Qualcomm Hexagon V79 SoC and the SoC's
context binaries.

## Installation

1. Install the APK: `zonos3-tts-v0.2.0-alpha.apk` from the [releases page](../../releases)
   (pre-release), or from the `apk/` folder in this repository (signed with a self-signed key
   for now — it is an alpha). The prebuilt APK includes the Qualcomm QNN runtime for the NPU.
2. Open **Zonos3 TTS**. On the *Models* card, tap **Download backbone** (663 MB from
   Hugging Face) and **Download vocoder** (383 MB from GitHub releases). The system
   download manager fetches both into the app's own storage; no storage permission needed.
   Prefer `adb`? Push the files instead:
   ```
   adb push backbone-ptq.gguf       /sdcard/Android/data/it.zonos3tts/files/models/
   adb push zonos3-vocoder.onnx      /sdcard/Android/data/it.zonos3tts/files/models/
   adb push zonos3-vocoder.onnx.data /sdcard/Android/data/it.zonos3tts/files/models/
   ```
3. Open **Settings → Accessibility (or System) → Text-to-speech output** and select
   **Zonos3 TTS** as the engine.
4. Accept the battery-optimization exemption when prompted (the setup screen can re-open
   that dialog at any time).
5. Pick your voice on the *Voices* card: the bundled voices are listed by language, your
   imported cloned voices come first; tap one radio button to make it the engine's default.
6. Try the built-in **engine self-test** (button on the *Engine* card) — it synthesizes a
   sentence with the voice and language you pick and plays it on the speaker.
7. Optional NPU: put the two DSP context binaries in `models/npu/` (see the next section),
   then flip the **NPU (DSP) acceleration** switch on the *Engine* card. The card shows
   whether the contexts are present; if the NPU fails for any reason, the engine keeps
   synthesizing on the CPU vocoder.

The engine needs no network at runtime. The app does not even hold the INTERNET permission
(downloads go through the system download manager).

### Voices at runtime

Any client that speaks TTS can request a specific voice by name (`onGetVoices` exposes all of
them) or just a locale — the engine uses the voice the user picked on the *Voices* card (or
the catalog default for the language) and uses the locale for text normalization. To change
the voice system-wide: Settings → Text-to-speech → your engine → voice/language, or pick it
in the app's *Voices* card.

## Languages and voices

The language list comes from the upstream Zonos3 language registry and drives **text
normalization** only — every voice can read any of these languages:

`en_us, en_gb, fr_fr, de, es, it, pt_br, ja, cmn (Mandarin), ko, ar, bn, bg, cs, da, nl,
fi, ka, el, gu, he, hi, hu, id, kn, ms, ml, mr, no, or, pl, pa, ro, ru, sk, sv, tl, ta,
te, th, tr, uk, ur, vi`

Bundled voices (from the official Zonos3 default set; each folder is the voice's native
language):

| Language | Voices |
|---|---|
| English (US / UK) | Savannah, Willow, Sakura, Imogen, Jett, Wyatt, Rupert, Cillian, Thaddeus, Morgana, AmericanFemale, AmericanMale, BritishFemale |
| Italian | Ginevra, Lorenzo |
| Spanish | Ximena, Rodrigo |
| Portuguese (BR) | Leonor, Thiago |
| French | Gaspard |
| German | Liesel, Wolfgang |
| Hindi | Ananya, Arjun |
| Telugu | Sravya, Chaitanya |
| Korean | Seoyeon, Minjun |
| Mandarin | Meilin, Haoran |

To add your own voices, see the next section — they are plain files in a folder, and the app
picks them up on restart (voices live under `models/voices/<language>/<Name>.codes.npy`,
where `<language>` is one of the registry codes above).

## Cloning a voice

The repository and the APK ship only Zyphra's default voices — **the author's own cloned
voice is not published here**. Cloning a voice means creating a small *reference codes* file
(`.codes.npy`, ~250 KB) from a recording, on a computer, with the upstream tools:

### 1. Get the tools

On a Linux/NVIDIA machine (the encoders need CUDA; ~6 GB disk for the optional encoder
models):

```bash
git clone --recursive https://github.com/Zyphra/ZONOS3-Mini.git
cd ZONOS3-Mini/servers/ggml
cmake -B build -DCMAKE_BUILD_TYPE=Release        # add -DGGML_CUDA=ON to run the encoders on GPU
cmake --build build -j$(nproc) --target zac-encoder-cli
```

Download the two encoder models from Hugging Face (`Zyphra/ZONOS3-Mini`, folder `gguf/`):

```bash
huggingface-cli download Zyphra/ZONOS3-Mini gguf/zac-encoder.gguf gguf/ssl-teacher.gguf --local-dir .
```

### 2. Prepare the recording

- **Mono, 44.1 kHz** WAV (anything ffmpeg reads works; it is resampled for you)
- **10–30 seconds** is plenty (the official voices are 10–25 s; up to 60 s is used)
- One speaker, no background music, natural reading pace

### 3. Encode

```bash
./build/zac-encoder-cli gguf/zac-encoder.gguf gguf/ssl-teacher.gguf \
    --audio my-voice.wav my-voice.codes.npy --cpu     # drop --cpu on a CUDA machine
```

The output is an int32 NumPy array `[frames, 10]` — the same format as the bundled voices.

### 4. Install it on the phone

Copy the file to the phone (e.g. `adb push my-voice.codes.npy /sdcard/Download/`), then open
**Zonos3 TTS → Voices → Import a cloned voice (.codes.npy)**
and pick it in the system file picker. The app copies it into `voices/<device language>/`
inside the models folder, makes it the default voice and lists it first. No adb needed for
the install itself. Alternatively, push it directly:

```bash
adb push my-voice.codes.npy /sdcard/Android/data/it.zonos3tts/files/models/voices/en_us/MyVoice.codes.npy
```

Restart the engine (open the app once, or toggle the system TTS engine) if you copied it by
hand — the new voice appears in the list and is selectable by any app. Use the folder
matching the language you will mostly speak (`it`, `en_us`, `de`, …); it only affects which
language is assumed when an app does not send one.

> **Ethics / consent.** Clone only voices you have the right to use — your own, or with the
> speaker's explicit permission. A voice clone of a real person without consent is illegal
> in many jurisdictions and is not a use this project supports.

## NPU acceleration (Hexagon DSP, optional)

The CPU path is the default and needs nothing extra. The optional NPU path moves only the
**vocoder** to the Qualcomm Hexagon DSP (HTP V79): the ZONOS3-Mini language model backbone
and the text normalizer stay on the CPU (the backbone is a 100M-active MoE, memory-bound, and
its memory-mapped weights must stay file-backed).

What runs on the DSP, per 112-frame chunk (~7.47 s of audio):

1. **vocoder stages** — the 9 conv/resampling stages of the decoder (`zac_sub9_rope.bin`);
2. the host transposes its fp16 output `[1,768,1792]` to `[1,1792,768]` (about 2–3 ms);
3. **iSTFT head** — semantic head, conv blocks, overlap-add, mixer and 44.1 kHz resample
   (`zac_head_v2.bin`), fp16 in / fp32 out (`audio`, 329280 samples);
4. the host converts fp16 → float and feeds the same chunking as the CPU path (T = 112,
   overlap 8, keep 96; sentinel codes 4096/4097 clamped to 4095).

The two context graphs are pre-compiled for the SoC and executed with the QAIRT/QNN C API
(`libQnnHtp.so` + the V79 stub and the Hexagon skeleton extracted from the app's assets). Any
runtime failure (missing libraries, missing contexts, execute error) is logged and the engine
silently falls back to ONNX Runtime, then ggml.

### Requirements

- A Snapdragon SoC with a Hexagon V79 DSP (the tested one is SM8750). Other V79 chips are
  untested and need their own contexts.
- The **QAIRT runtime libraries** — in the prebuilt APK and release; in a source build they
  are supplied locally (see [Building from source](#building-from-source), `qnn-runtime/`).
- The two **context binaries** in `models/npu/`:
  `zac_sub9_rope.bin` (~331 MB) and `zac_head_v2.bin` (~74 MB). They are fp16, SoC-specific,
  ~400 MB total, not in the APK.

### Install the context binaries

```bash
adb push sub9_rope.bin /sdcard/Android/data/it.zonos3tts/files/models/npu/zac_sub9_rope.bin
adb push head_v2.bin  /sdcard/Android/data/it.zonos3tts/files/models/npu/zac_head_v2.bin
adb shell chmod 666 /sdcard/Android/data/it.zonos3tts/files/models/npu/zac_sub9_rope.bin \
                                /sdcard/Android/data/it.zonos3tts/files/models/npu/zac_head_v2.bin
adb shell chmod 775 /sdcard/Android/data/it.zonos3tts/files/models /sdcard/Android/data/it.zonos3tts/files/models/npu
```

(The `chmod` is needed when the folders were created by the adb shell: on some ROMs the app
cannot even list a shell-created folder. The app's Models card should then read *NPU context
binaries present in models/npu*; the private models folder `files/models/npu/` works too.)

### Generate the context binaries

The contexts are compiled **on the phone** with `qnn-context-binary-generator` from the
rewritten vocoder ONNX (contexts compiled on a PC do not restore on the device). The complete
procedure, with the graph rewrites, the QAIRT converter and the model-library build, is in
[`tools/npu/README.md`](tools/npu/README.md). In short: cut the vocoder stages and iSTFT head
subgraphs from the fp32 ONNX export, rewrite the RoPE and the iSTFT tail for the HTP, convert
the two graphs to fp16 QNN model libraries, then on the phone:

```sh
./qnn-context-binary-generator --backend qnn/libQnnHtp.so --model libzac_sub9_rope.so \
    --binary_file sub9_rope --output_dir ctx-cache
./qnn-context-binary-generator --backend qnn/libQnnHtp.so --model libzac_head_v2.so \
    --binary_file head_v2 --output_dir ctx-cache
```

The results are `ctx-cache/sub9_rope.bin` and `ctx-cache/head_v2.bin`; copy them to
`models/npu/` under the two names above.

### Switching and diagnostics

The *Engine* card's **NPU (DSP) acceleration** switch stores the choice and sends a reload
command to the running service; the next synthesis uses it. Switching back to CPU releases the
DSP contexts (the service reloads the vocoder path). Diagnostics (`timing.log`) report
`npu init: ...` and `npu FAIL: ...`; the *Engine* card also shows whether the contexts are
present. Setting the environment variable `ZONOS3_NPU_DUMP` when starting the service dumps
per-chunk tensors to the app's `files/npu_dbg/` (for development; off by default).

## Building from source

Prerequisites (Linux; macOS untested):

- JDK 17, Android SDK with **platform 36**, **build-tools 34+**, **NDK 27.2.12479018**,
  **CMake 3.31.x** (`sdkmanager "platforms;android-36" "build-tools;34.0.0" "ndk;27.2.12479018" "cmake;3.31.1"`)
- Gradle 8.10+ (or use your own wrapper), CMake ≥ 3.22 + Ninja + a C/C++ toolchain
- Rust (rustup) with the `aarch64-linux-android` target:
  ```bash
  rustup target add aarch64-linux-android
  ```

Optional — **NPU (QNN) runtime** for the vocoder. Not committed to the repository
(`qnn-runtime/` and `app/src/main/cpp/qnn-include/` are git-ignored); put the files from the
QAIRT 2.52.0.261104 Community SDK where `qnn-runtime/README.md` describes:

```
qnn-runtime/arm64-v8a/{libQnnHtp.so, libQnnHtpV79Stub.so, libQnnSystem.so}
qnn-runtime/dsp/libQnnHtpV79Skel.so
app/src/main/cpp/qnn-include/QNN/*.h (+ System/)
```

Then:

```bash
./scripts/build.sh
```

The script clones ZONOS3-Mini at the pinned commit this app was developed against,
applies `patches/`, fetches the ONNX Runtime AAR, cross-compiles the core and the text
normalizer (the Rust crate uses fat LTO — expect **~30 min** there), builds the JNI library,
stages everything under `app/src/main/jniLibs/` and runs Gradle to produce
`app/build/outputs/apk/release/app-release.apk`. If `qnn-runtime/` is present it also stages
the Qualcomm libraries into `jniLibs` and the Hexagon skeleton into `assets/qnn/`; without
it, the app builds CPU-only (the NPU code compiles against a stub, and the switch stays
inert).

Notes:

- The release APK is signed with your debug keystore for now; set up a real release
  signature before distributing beyond testing.
- The build is CPU-only for the language model (`GGML_VULKAN=OFF`): no Vulkan SDK or shader
  compiler needed.
- The upstream CMake applies its own `patches/*.patch` set to the pinned ggml submodule at
  configure time; our two patches on top are applied by `scripts/build.sh` before that.
- Gradle fetches the AndroidX/Material dependencies from Maven Central (network needed only
  at build time); after replacing native libraries `app/build` is wiped (the script does it)
  — otherwise stale `.so` files can survive packaging.
- The prebuilt APK embeds the Qualcomm runtime libraries under Qualcomm's QAIRT SDK license;
  the repository source tree does not (see `licenses/THIRD-PARTY-NOTICES.md`).

## Model files

| File | Size | Source | Role |
|---|---|---|---|
| `backbone-ptq.gguf` | 663 MB | [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) `gguf/backbone-ptq.gguf` (Apache-2.0) | the language model (Q4_0 experts / Q8_0 mixers) |
| `zonos3-vocoder.onnx` + `.onnx.data` | 0.4 + 382 MB | this project's releases (built from the upstream decoder, Apache-2.0) | neural vocoder for ONNX Runtime, 8-bit block-quantized |
| `zac-keep2.gguf` *(optional)* | 452 MB | upstream `gguf/zac-keep2.gguf` | ggml vocoder fallback (slower; only needed if you delete the ONNX files) |
| `models/npu/zac_sub9_rope.bin` *(optional)* | 331 MB | generated on-device from the rewritten vocoder (see `tools/npu/`) | DSP vocoder stages, fp16 QNN context (SoC-specific) |
| `models/npu/zac_head_v2.bin` *(optional)* | 74 MB | generated on-device from the rewritten vocoder (see `tools/npu/`) | DSP iSTFT head, fp16 QNN context (SoC-specific) |
| `voices/<lang>/*.codes.npy` | ~250 KB each | 30 bundled in the APK; imported voices are added in-app | speaker references |

The vocoder ONNX export was produced from the upstream `keep2_plain` decoder weights
(static shape [1,10,112] codes → audio, iSTFT head materialized as real ONNX ops,
irfft as two matmuls, overlap-add as a strided transposed convolution) and quantized with
`tools/quantize_vocoder.py`. Fidelity check: identical to the fp32 export within 27.4 dB
SNR on reference codes; the app fades phrase tails, which masks the residual difference.

## Troubleshooting

- **"No speech" / engine missing from the picker** — vendor ROMs sometimes kill the service
  between binds: open the Zonos3 TTS app once (it restarts the foreground service), then
  re-select the engine.
- **Slow first phrase after hours of idle** — the model is re-read from flash (~3–4 s).
  If it is *minutes*, check that the app is exempt from battery optimization and that the
  permanent notification is present.
- **Wrong language pronunciation** — the requesting app did not send a locale; pick the
  voice whose folder matches the language, or set the language in the reader app.
- **"Models missing"** — the files must sit *together* in one models folder (private or
  app-external). The setup screen shows the exact paths.
- **NPU switch on but audio still uses the CPU vocoder** — open the *Engine* card: it says
  whether the contexts are missing, and the diagnostics show `npu init:` / `npu FAIL:`.
  Check that `models/npu/` holds both files (see the `chmod` lines above) and that the device
  has a V79 Hexagon DSP; any failure falls back automatically, never blocks speech.
- **NPU switch on, custom build** — `libQnnHtp.so` not found or `QnnDevice_create failed`
  usually means the QAIRT libraries were not staged: put them in `qnn-runtime/` and rebuild.
- **Diagnostics** — the setup screen shows the tail of `debug.log` and `timing.log`
  (also at `/sdcard/Android/data/it.zonos3tts/files/`); both rotate at 4 MB.

## Frequently asked questions (FAQ)

### What is Zonos3 TTS for Android?
Zonos3 TTS for Android is a free, open-source, offline text-to-speech (TTS) app and Android
system TTS engine built on Zyphra's ZONOS3-Mini neural model. It speaks 30 bundled voices in
10 languages, normalizes text in 43 languages and supports voice cloning. Because it
registers as an Android `TextToSpeechService`, any app that can speak can use it — screen
readers, e-book readers, accessibility tools, navigation, and so on.

### How do I install Zonos3 TTS on my Android phone?
Download `zonos3-tts-v0.2.0-alpha.apk` from the [releases page](https://github.com/manu69x/zonos3-tts-android/releases/tag/v0.2.0-alpha),
open it on the phone and allow installs from the file manager or browser if asked. Open the
app, download the two model files from the **Models** card (or push them over adb), then
select **Zonos3 TTS** in Settings → Accessibility → Text-to-speech output. Full steps are in
the [Installation](#installation) section.

### Is Zonos3 TTS free? Is there a Google Play version?
Yes, it is free and open source (MIT for the app code; Apache-2.0 for the ZONOS3-Mini model
weights). There is no Google Play listing at the moment: the APK is distributed directly
from this repository's releases page, signed with a self-signed key (alpha).

### Does Zonos3 TTS work offline? Does it need an account?
Yes, it works entirely offline. The app does not even hold the `INTERNET` permission: no
cloud, no account, no telemetry. Only the initial model download (handled by Android's
download manager) or the optional NPU context files need a way to get files onto the phone.

### Which Android versions and devices are supported?
The APK requires Android 9 (API 28) or newer, arm64-v8a. It was developed and measured on
Android 16 (API 36) on a Snapdragon 8 Elite (SM8750) phone; other recent 8-core ARM64 phones
with at least 6 GB of free RAM should work, but are untested. The optional Hexagon NPU
vocoder requires a Qualcomm Hexagon V79 SoC and SoC-specific DSP context binaries.

### Which languages and voices are included?
30 bundled voices in 10 languages (English US/GB, Italian, French, German, Spanish,
Portuguese, Hindi, Korean, Chinese, Telugu) plus text normalization for 43 languages. You
can also import your own cloned voice. See [Languages and voices](#languages-and-voices).

### Can I clone my own voice?
Yes. Prepare 10–60 seconds of clean speech, encode it into a `.codes.npy` reference file with
the upstream tools, and import it from the app's **Voices** card (no adb needed). See
[Cloning a voice](#cloning-a-voice). Only clone your own voice or voices you have permission
to use.

### Does Zonos3 TTS need root? Does it use the NPU?
No root and no custom kernel are needed. By default the neural vocoder runs on the CPU
through ONNX Runtime; on supported Qualcomm Snapdragon devices you can flip the **NPU (DSP)
acceleration** switch to run the vocoder on the Hexagon DSP (QAIRT/QNN), about 6× faster per
chunk. If the NPU is unavailable the app falls back to the CPU automatically.

### Why is the first sentence slower, and why does the engine keep a notification?
The first synthesis loads the model and builds a voice prefix cache (a few seconds);
following sentences are much faster. A permanent notification keeps the Android foreground
service alive so vendor ROMs do not kill the TTS engine between requests.

### Where can I report bugs or request features?
Open an issue on the [GitHub issue tracker](https://github.com/manu69x/zonos3-tts-android/issues).
Please include the phone model, Android version and the sentence that triggered the problem
if it is synthesis-related.

## Roadmap

- In-app voice recording & cloning (no PC needed)
- Streaming synthesis (sentence-level pipelining is internal already; expose partial audio
  to the framework)
- NPU: release the DSP contexts on memory pressure / idle, test other Snapdragon V79 SoCs,
  optional in-app download of the contexts for the detected SoC
- Investigate Adreno Vulkan again on a fixed driver, or int4 backbone variants
- x86_64 build for emulators
- Larger context/reading modes (each sentence group is capped at 60 s of audio)

## License and credits

- This project's code: **MIT** — see [LICENSE](LICENSE).
- ZONOS3-Mini source: MIT by Zyphra; **model weights (including every voice and the
  vocoder): Apache-2.0** — see [licenses/THIRD-PARTY-NOTICES.md](licenses/THIRD-PARTY-NOTICES.md)
  for the full list (ggml, zyphra-textnorm/NeMo/CLDR, ONNX Runtime, …).
- **Qualcomm QAIRT/QNN runtime libraries** (optional NPU path): proprietary Qualcomm
  software under the Qualcomm QAIRT SDK license (QAIRT 2.52.0.261104 Community). They are
  embedded in the prebuilt APK and release assets, not committed in the source tree.
- Built on [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini),
  [ggml](https://github.com/ggml-org/ggml),
  [ONNX Runtime](https://github.com/microsoft/onnxruntime),
  [zyphra-textnorm](https://github.com/Zyphra/zyphra-textnorm) and (optional)
  [Qualcomm QAIRT/QNN](https://www.qualcomm.com/products/ai-runtime). Thank you.
