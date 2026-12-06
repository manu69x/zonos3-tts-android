# Zonos3 TTS for Android

**An offline, on-device neural text-to-speech engine for Android 16**, built on
[Zyphra's open-source ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (800M-parameter
MoE, ~100M active per token). It installs as a *system TTS engine*: any app that can speak —
screen readers, e-book readers, launchers, accessibility tools — can use its voices, with no
network access at all.

- **30 bundled voices in 10 languages** (the official Zonos3 default voice set), and
  **text normalization in 43 languages** (numbers, dates, units → spoken form)
- **Voice cloning**: create a reference from ~10–60 s of any audio and push it to the device
  (see [Cloning a voice](#cloning-a-voice))
- **Everything runs on the CPU** of the phone: no GPU/NPU required, no cloud, no telemetry

> **Status: alpha.** It works well for its author on one high-end device (specs and measured
> numbers below), but only that one device has been tested. Expect rough edges, and please
> report anything you find.

---

## Table of contents

1. [How it works](#how-it-works)
2. [What works / what is still missing](#what-works--what-is-still-missing)
3. [Tested hardware and measured performance](#tested-hardware-and-measured-performance)
4. [Installation](#installation)
5. [Languages and voices](#languages-and-voices)
6. [Cloning a voice](#cloning-a-voice)
7. [Building from source](#building-from-source)
8. [Model files](#model-files)
9. [Troubleshooting](#troubleshooting)
10. [Roadmap](#roadmap)
11. [License and credits](#license-and-credits)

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
- **Vocoder** — the neural codec decoder, exported to ONNX and quantized to 8-bit block
  weights, served by [ONNX Runtime](https://onnxruntime.ai) (long chunks are decoded in
  overlapping windows to hide the iSTFT tail). The upstream ggml decoder is kept as an
  automatic fallback. The ONNX path is ~4× faster than the ggml decoder on the same CPU.
- **Multilingual** — the request's locale selects one of the 43 text-normalization
  grammars from the upstream language registry (`it`, `en_us`, `de`, `ja`, `cmn`, …); any
  voice can speak any language.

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
  fade-outs at phrase ends)
- Memory-mapped backbone: no zRAM swap storms, survives hours of idle
- Number/date/unit normalization per language (e.g. "42" → "forty-two"/"quarantadue")
- Silent process-death recovery: re-init on demand, logs written for `adb` post-mortems

**Still missing / known limitations:**

- **Tested on exactly one device.** CPU-only ARM64 (arm64-v8a); x86_64 emulators will not
  work (the native libraries are arm64-only in the release).
- **No GPU/NPU acceleration.** The Adreno 830 Vulkan path produces wrong results with
  quantized weights upstream, and the Hexagon NPU (QNN/HTP) hangs on the vocoder head —
  both were investigated and abandoned; CPU is fast enough for reading anyway (RTF ≈ 0.46).
- **Voice cloning is push-based, not in-app**: you create the reference codes on a computer
  with the upstream tools and `adb push` them (guide below). No recording/import UI yet.
- **First-request latency**: ~3.5 s cold prefill of the voice prefix + model load
  (~1.5–4 s); a long reading session then sustains ~0.46 RTF.
- The vocoder ONNX export is quantized (8-bit block weights): technically ~27 dB SNR vs
  the fp32 export — inaudible in practice, but it is a lossy step.
- English sentence splitting relies on `.!?;` and CJK equivalents; exotic punctuation may
  produce longer groups (higher first-audio latency, not incorrect audio).
- The setup screen is functional but plain; downloads rely on the system DownloadManager
  (no resumable progress bar inside the app).
- Model files total ~1 GB and live in app-private storage (or app-external storage, which
  survives reinstall only if you keep the folder).

## Tested hardware and measured performance

All numbers in this document come from this exact device and build:

| | |
|---|---|
| **Device** | nubia Z70 Ultra (model NX733J), MyOS 16.0.6MR (ZTE/nubia ROM) |
| **OS** | Android 16, API level 36, security patch 2026-06-01 |
| **SoC** | Qualcomm SM8750 **Snapdragon 8 Elite** (`ro.soc.model=SM8750`) |
| **CPU** | 8× Oryon (Qualcomm implementer 0x51, part 0x001): 6 prime/mid cores @ 3.532 GHz + 2 @ 4.322 GHz; ARMv9 with dotprod/i8mm/bf16 |
| **RAM** | 11.4 GB usable by Android (`MemTotal`), zRAM swap enabled |
| **Engine** | CPU only, 4 threads, arm64-v8a, backbone memory-mapped, vocoder = ONNX Runtime 1.23.0 |

Measured on that device (release build, battery-powered, screen on):

| Metric | Value |
|---|---|
| Cold start (model load + prefix prefill, model freshly evicted from RAM) | ~3.5 s prefill + 1.5–4 s load |
| Backbone decode, steady state | **7.4 ms / audio frame** (15 fps ⇒ ~111 fps equivalent) |
| Full sentence, warm | 5.9 s of audio in 2.7 s (RTF ≈ **0.46**), 23.2 s of audio in 10.9 s |
| Vocoder (ONNX, 8-bit), per 112-frame chunk | ~2.5 s (≈ 0.20 RTF on its own) |
| Resident memory after a synthesis | ~2.7 GB PSS total — **1.9 GB of it file-backed** (backbone), ~0.7 GB anonymous (KV cache + vocoder) |
| After 26 h idle, first request | 4.4 s of audio in 6.7 s (includes re-reading the model from flash) — no freeze |

**Minimum sensible hardware:** anything with ≥6 GB free RAM and a recent 8-core ARM CPU
should work; on slower chips expect proportionally higher RTF (the engine is real-time when
RTF < 1). The backbone GGUF is the official `Q4_0-expert/Q8_0-mixer` PTQ file — no exotic
quantization.

## Installation

1. Install the APK from the [releases page](../../releases) (signed with a self-signed key
   for now — it is an alpha).
2. Open **Zonos3 TTS**. On the *Models* card, tap **Download backbone** (663 MB from
   Hugging Face) and **Download vocoder** (383 MB from GitHub releases). The system
   download manager fetches both into the app's own storage; no storage permission needed.
   Prefer `adb`? Push the files instead:
   ```
   adb push backbone-ptq.gguf       /sdcard/Android/data/it.zonos3tts/files/models/
   adb push zonos3-vocoder.onnx     /sdcard/Android/data/it.zonos3tts/files/models/
   adb push zonos3-vocoder.onnx.data /sdcard/Android/data/it.zonos3tts/files/models/
   ```
3. Open **Settings → Accessibility (or System) → Text-to-speech output** and select
   **Zonos3 TTS** as the engine.
4. Accept the battery-optimization exemption when prompted (the setup screen can re-open
   that dialog at any time).
5. Try the built-in **engine self-test** (button on the Voices card) — it synthesizes a
   sentence with the voice and language you pick and plays it on the speaker.

The engine needs no network at runtime. The app does not even hold the INTERNET permission
(downloads go through the system download manager).

### Voices at runtime

Any client that speaks TTS can request a specific voice by name (`onGetVoices` exposes all
of them) or just a locale — the engine picks a bundled voice for that language and uses the
locale for text normalization. To change the voice system-wide: Settings → Text-to-speech
→ your engine → voice/language.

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

To add your own voices, see the next section — they are plain files in a folder, and the
app picks them up on restart (voices live under `models/voices/<language>/<Name>.codes.npy`,
where `<language>` is one of the registry codes above).

## Cloning a voice

The app ships only Zyphra's default voices — **do not ask us to publish voice references of
private individuals**. Cloning a voice means creating a small *reference codes* file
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

```bash
adb push my-voice.codes.npy /sdcard/Android/data/it.zonos3tts/files/models/voices/en_us/MyVoice.codes.npy
```

Restart the engine (open the app once, or toggle the system TTS engine) — the new voice
appears in the list and is selectable by any app. Use the folder matching the language you
will mostly speak (`it`, `en_us`, `de`, …); it only affects which language is assumed when
an app does not send one.

> **Ethics / consent.** Clone only voices you have the right to use — your own, or with the
> speaker's explicit permission. A voice clone of a real person without consent is illegal
> in many jurisdictions and is not a use this project supports.

## Building from source

Prerequisites (Linux; macOS untested):

- JDK 17, Android SDK with **platform 36**, **build-tools 34+**, **NDK 27.2.12479018**,
  **CMake 3.31.x** (`sdkmanager "platforms;android-36" "build-tools;34.0.0" "ndk;27.2.12479018" "cmake;3.31.1"`)
- Gradle 8.10+ (or use your own wrapper), CMake ≥ 3.22 + Ninja + a C/C++ toolchain
- Rust (rustup) with the `aarch64-linux-android` target:
  ```bash
  rustup target add aarch64-linux-android
  ```

Then:

```bash
./scripts/build.sh
```

The script clones ZONOS3-Mini at the pinned commit this app was developed against,
applies `patches/`, fetches the ONNX Runtime AAR, cross-compiles the core and the text
normalizer (the Rust crate uses fat LTO — expect **~30 min** there), builds the JNI
library, stages everything under `app/src/main/jniLibs/` and runs Gradle to produce
`app/build/outputs/apk/release/app-release.apk`.

Notes:

- The release APK is signed with your debug keystore for now; set up a real release
  signature before distributing beyond testing.
- The build is CPU-only (`GGML_VULKAN=OFF`): no Vulkan SDK or shader compiler needed.
- The upstream CMake applies its own `patches/*.patch` set to the pinned ggml submodule at
  configure time; our two patches on top are applied by `scripts/build.sh` before that.
- Gradle quirk: after replacing native libraries, `app/build` is wiped (the script does
  it) — otherwise stale `.so` files can survive packaging.

## Model files

| File | Size | Source | Role |
|---|---|---|---|
| `backbone-ptq.gguf` | 663 MB | [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) `gguf/backbone-ptq.gguf` (Apache-2.0) | the language model (Q4_0 experts / Q8_0 mixers) |
| `zonos3-vocoder.onnx` + `.onnx.data` | 0.4 + 382 MB | this project's releases (built from the upstream decoder, Apache-2.0) | neural vocoder for ONNX Runtime, 8-bit block-quantized |
| `zac-keep2.gguf` *(optional)* | 452 MB | upstream `gguf/zac-keep2.gguf` | ggml vocoder fallback (slower; only needed if you delete the ONNX files) |
| `voices/<lang>/*.codes.npy` | ~250 KB each | bundled in the APK (30 voices) | speaker references |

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
- **Diagnostics** — the setup screen shows the tail of `debug.log` and `timing.log`
  (also at `/sdcard/Android/data/it.zonos3tts/files/`); both rotate at 4 MB.

## Roadmap

- In-app voice recording & cloning (no PC needed)
- Streaming synthesis (sentence-level pipelining is internal already; expose partial audio
  to the framework)
- Investigate Adreno Vulkan again on a fixed driver, or int4 backbone variants
- x86_64 build for emulators
- Larger context/reading modes (the engine caps groups at ~30 s of audio per synthesis)

## License and credits

- This project's code: **MIT** — see [LICENSE](LICENSE).
- ZONOS3-Mini source: MIT by Zyphra; **model weights (including every voice and the
  vocoder): Apache-2.0** — see [licenses/THIRD-PARTY-NOTICES.md](licenses/THIRD-PARTY-NOTICES.md)
  for the full list (ggml, zyphra-textnorm/NeMo/CLDR, ONNX Runtime, …).
- Built on [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini),
  [ggml](https://github.com/ggml-org/ggml),
  [ONNX Runtime](https://github.com/microsoft/onnxruntime) and
  [zyphra-textnorm](https://github.com/Zyphra/zyphra-textnorm). Thank you.
