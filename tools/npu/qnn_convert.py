#!/usr/bin/env python3
"""Wrapper for the QAIRT `qnn-onnx-converter` (model library sources .cpp + .bin, fp16 weights).

The Community build's Python backend reports an empty SoC list (PyBackendInfo looks for DLLs
missing from the package), so the SOC gate is bypassed here; the HTP backend still validates
the real SoC at compile time.

Environment:
    QAIRT_ROOT   QAIRT SDK root holding bin/, lib/, include/, share/ (required)

Usage:
    python qnn_convert.py <input.onnx> <output.cpp> [--input_dim <tensor> <d1,d2,...> ...]

Runs on Windows (the converter ships as a Windows binary; the Python package lives in
`lib/python` of the SDK).
"""
import argparse
import os
import runpy
import sys

import setuptools  # noqa: F401  (py3.12: distutils removed, the converter imports it: setuptools provides the shim)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input ONNX graph")
    ap.add_argument("dst", help="output .cpp (the converter writes <dst>.bin next to it)")
    ap.add_argument("--input_dim", nargs=2, action="append", metavar=("TENSOR", "DIMS"),
                    help="override an input shape, e.g. --input_dim codes 1,10,112")
    args = ap.parse_args()

    sdk = os.environ.get("QAIRT_ROOT", "")
    if not sdk or not os.path.isdir(sdk):
        raise SystemExit("QAIRT_ROOT is not set or is not a folder (the QAIRT 2.52.0.261104 SDK root)")
    for sub in ("bin/x86_64-windows-msvc", "lib/x86_64-windows-msvc", "lib/python"):
        if not os.path.isdir(os.path.join(sdk, sub)):
            raise SystemExit(f"missing {sub} under QAIRT_ROOT={sdk}")

    sys.path.insert(0, os.path.join(sdk, "lib", "python"))
    msvc = os.path.join(sdk, "lib", "x86_64-windows-msvc")
    sys.path.insert(1, msvc)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(msvc)

    from qti.aisw.converters.common import backend_info  # noqa: E402

    backend_info.is_soc_model_supported = lambda soc_model: True   # Community build: empty SOC list
    print("[wrapper] SOC gate bypassed", flush=True)

    conv_args = [sys.argv[0], "--input_network", args.src, "--output_path", args.dst, "--float_bitwidth", "16"]
    for pair in args.input_dim or []:
        conv_args += ["--input_dim"] + list(pair)
    print("[wrapper] argv:", conv_args[1:], flush=True)
    sys.argv = conv_args
    runpy.run_path(os.path.join(sdk, "bin", "x86_64-windows-msvc", "qnn-onnx-converter"), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
