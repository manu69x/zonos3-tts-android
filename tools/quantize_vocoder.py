#!/usr/bin/env python3
"""Quantize the exported Zonos3 vocoder to 8-bit block-wise weights.

The fp32 export is ~800 MB and keeps the vocoder's MatMul weights in memory; this step rewrites
every MatMul into ONNX Runtime's MatMulNBits (8-bit blocks of 128, fp32 scales), which gives the
same output within a few dB of noise (see compare_vocoder.py), a ~380 MB file whose weights
ONNX Runtime memory-maps from the sidecar `<model>.onnx.data`, and a faster decoder on ARM.

Needs `onnxruntime` (the quantizer lives there). Run it from the folder that should hold the
output: the sidecar's name is written into the model relative to it.

Usage:
    python quantize_vocoder.py <vocoder-fp32.onnx> <zonos3-vocoder.onnx>
"""
import argparse
import logging
import os
import sys

from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

logging.getLogger("onnxruntime.quantization").setLevel(logging.WARNING)  # one INFO line per node otherwise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="fp32 ONNX export (vocoder-fp32.onnx)")
    ap.add_argument("dst", help="output model, e.g. zonos3-vocoder.onnx (a .onnx.data sidecar is written next to it)")
    args = ap.parse_args()

    dst = os.path.basename(args.dst)  # the sidecar location is embedded verbatim: keep it relative
    for stale in (dst, dst + ".data"):  # onnx refuses to overwrite an existing sidecar
        if os.path.exists(stale):
            os.remove(stale)
    config = DefaultWeightOnlyQuantConfig(block_size=128, bits=8, op_types_to_quantize=("MatMul",))
    quantizer = MatMulNBitsQuantizer(model=args.src, algo_config=config)
    quantizer.process()
    quantizer.model.save_model_to_file(dst, True)

    sidecar = dst + ".data"
    if not (os.path.isfile(dst) and os.path.isfile(sidecar)):
        print("quantization failed: %s / %s missing" % (dst, sidecar), file=sys.stderr)
        return 1
    print("%s: %d bytes, %s: %d bytes" % (dst, os.path.getsize(dst), sidecar, os.path.getsize(sidecar)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
