#!/usr/bin/env python3
"""Decode the same code grid with two vocoder ONNX models and compare the audio.

Use it to measure what quantization costs: the signal-to-noise ratio of the quantized model
against the fp32 export (and to prove that re-running the export gives the same file).

The codes are the codec grid the model consumes, in its input layout [1, 10, T]:
    * a raw dump of that tensor (int32, no header) — what dump-codes tooling writes;
    * any `.codes.npy` reference file of a Zonos3 voice ([frames, 10], unsheared), transposed.

Usage:
    python compare_vocoder.py <reference.onnx> <other.onnx> <codes.raw|codes.npy> [--threads N]
"""
import argparse
import sys

import numpy as np
import onnxruntime as ort

SR = 44100


def load_codes(path, frames):
    """The model's input tensor [1, 10, T]: codebook c, frame t."""
    if path.endswith(".npy"):
        grid = np.load(path)  # a voice's reference codes: unsheared [frames, 10]
        if grid.ndim != 2 or grid.shape[1] != 10:
            raise SystemExit("%s: expected shape [frames, 10], got %s" % (path, grid.shape))
        codes = grid.T[None, :, :]
    else:
        # a raw dump of the input tensor: int32, flat [1, 10, T], no header
        codes = np.fromfile(path, dtype=np.int32).reshape(1, 10, -1)
    return codes[:, :, : min(frames, codes.shape[2])].astype(np.int64)


def run(model_path, codes, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.enable_mem_pattern = False
    session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    return session.run(None, {"codes": codes})[0].ravel().astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("other")
    ap.add_argument("codes")
    ap.add_argument("--frames", type=int, default=112, help="frames to decode (default: 112, the export chunk)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    codes = load_codes(args.codes, args.frames)
    ref = run(args.reference, codes, args.threads)
    other = run(args.other, codes, args.threads)
    err = ref - other
    peak = np.abs(err).max()
    snr = 99.0 if peak == 0 else 10 * np.log10(np.sum(ref ** 2) / np.sum(err ** 2))
    print("frames=%d  SNR=%.1f dB  max|diff|=%.6f  corr=%.5f  identical=%s"
          % (codes.shape[2], snr, peak, np.corrcoef(ref, other)[0, 1], bool(np.array_equal(ref, other))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
