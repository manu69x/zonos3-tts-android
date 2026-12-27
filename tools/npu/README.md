# tools/npu/ — build the Hexagon DSP contexts for the NPU vocoder

The optional NPU path in the app executes two fp16 QNN graphs per 112-frame chunk:
the vocoder stages graph (`zac_sub9_rope.bin`, ~331 MB) and the iSTFT head
(`zac_head_v2.bin`, ~74 MB). This folder reproduces them from the fp32 ONNX vocoder export.
The app loads them from `models/npu/` (see the main README, "NPU acceleration"); the
contexts are SoC-specific and not shipped in the repository or the APK.

## 1. Input graphs

The repository does not carry the fp32 vocoder export (it is ~800 MB). You need two subgraphs
cut from it (Python with `onnx`):

- `zac_sub9.onnx` — the vocoder stages subgraph: input `codes` `[1,10,112]`, output
  `/stages.8/Transpose_9_output_0` `[1,768,1792]`;
- `zac_head.onnx` — the iSTFT head: input `/stages.8/Transpose_9_output_0` `[1,768,1792]`,
  output `audio`.

```bash
python -c "import onnx.utils; onnx.utils.extract_model('zac_t112.onnx', 'zac_sub9.onnx', ['codes'], ['/stages.8/Transpose_9_output_0'])"
python -c "import onnx.utils; onnx.utils.extract_model('zac_t112.onnx', 'zac_head.onnx', ['/stages.8/Transpose_9_output_0'], ['audio'])"
```

`zac_t112.onnx` is the fp32 vocoder export, the same fp32 graph that
`tools/quantize_vocoder.py` quantizes.

## 2. Graph rewrites

The rewrites need Python with `numpy`, `onnx` and `onnxruntime` (validated with onnx 1.16 and
onnxruntime on the CPU):

```bash
python tools/npu/rewrite_rope.py zac_sub9.onnx  zac_sub9_rope.onnx
python tools/npu/rewrite_v2.py   zac_head.onnx  zac_head_v2.onnx --head
```

- `rewrite_rope.py` turns the RoPE of the vocoder attention blocks (`Split` / `Concat` /
  `Squeeze` chains) into plain `MatMul` + `Mul`/`Add` — those layout ops cost most of the DSP
  cycles. The output is bit-identical to the original (the validation prints the SNR).
- `rewrite_v2.py --head` rewrites the iSTFT tail for the HTP: overlap-add without the diagonal
  `ConvTranspose`, the mixer and the 44.1 kHz sinc resample as `MatMul` blocks, the window
  absorbed into the irfft tables, `Clip` → `Min` (QAIRT 2.52 has no Clip opset 13).

Both scripts validate against the fp32 reference with ONNX Runtime and print the SNR; pass
`--no-validate` to skip the check (and `--codes`, `--audio-ref`, `--feed` to point at the
reference files).

## 3. QNN model libraries (QAIRT `qnn-onnx-converter`, fp16)

Run on Windows with the Python that ships with the QAIRT converter (the QAIRT 2.52.0.261104
Community build's SOC list is empty; `qnn_convert.py` bypasses the gate):

```bat
set QAIRT_ROOT=C:\qairt\2.52.0.261104
python tools\npu\qnn_convert.py zac_sub9_rope.onnx zac_sub9_rope_model.cpp
python tools\npu\qnn_convert.py zac_head_v2.onnx  zac_head_v2_model.cpp ^
    --input_dim /stages.8/Transpose_9_output_0 1,768,1792
```

The converter writes `<name>_model.cpp` and `<name>_model.bin` in the current folder (it
needs `setuptools` and `onnx==1.16.2` for its Python package).

## 4. Android model libraries (NDK)

```bash
QNN_SDK_ROOT=/path/to/qairt/2.52.0.261104 \
ANDROID_NDK_HOME=$HOME/android-sdk/ndk/27.2.12479018 \
    bash tools/npu/build-modellib.sh zac_sub9_rope
QNN_SDK_ROOT=... ANDROID_NDK_HOME=... bash tools/npu/build-modellib.sh zac_head_v2
```

Output: `build/npu/<name>/libs/arm64-v8a/lib<name>.so` (the two libraries are 333 MB and
70 MB; they are only needed to generate the contexts, not in the APK).

## 5. Generate the contexts on the phone

Contexts compiled on a PC do **not** restore on the device; generate them **on the phone**
with the aarch64 QAIRT tools. Push to `/data/local/tmp/zac-ort/`:

- `qnn-context-binary-generator` (QAIRT `bin/aarch64-android/`)
- `qnn/`: `libQnnHtp.so`, `libQnnHtpV79Stub.so`, `libQnnHtpPrepare.so`, `libQnnSystem.so`
  (QAIRT `lib/aarch64-android/`) and `libQnnHtpV79Skel.so`
  (QAIRT `lib/hexagon-v79/unsigned/`)
- `libzac_sub9_rope.so`, `libzac_head_v2.so`

Then on the device:

```sh
cd /data/local/tmp/zac-ort
export LD_LIBRARY_PATH=$PWD/qnn:$PWD
export ADSP_LIBRARY_PATH="$PWD/qnn;"
./qnn-context-binary-generator --backend qnn/libQnnHtp.so --model libzac_sub9_rope.so \
    --binary_file sub9_rope --output_dir ctx-cache
./qnn-context-binary-generator --backend qnn/libQnnHtp.so --model libzac_head_v2.so \
    --binary_file head_v2 --output_dir ctx-cache
```

The vocoder stages context takes ~50 s (~331 MB) and the head ~20 s (~74 MB). Copy the two
files under the names the app expects:

```bash
adb push ctx-cache/sub9_rope.bin /sdcard/Android/data/it.zonos3tts/files/models/npu/zac_sub9_rope.bin
adb push ctx-cache/head_v2.bin /sdcard/Android/data/it.zonos3tts/files/models/npu/zac_head_v2.bin
```

Optional check with `qnn-net-run` on the phone (same environment variables): the vocoder
stages graph wants input `codes` in the QNN layout `[1,112,10]` int32 (the transpose of the
ONNX `[1,10,112]`), and the head input is fp16 `[1,1792,768]` (the transpose of the stages
output `[1,768,1792]`); `qnn-net-run` 2.52 needs `--use_native_input_files
--use_native_output_files` for raw fp16/fp32 files to be read correctly.
