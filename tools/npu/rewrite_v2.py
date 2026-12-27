#!/usr/bin/env python3
"""Rewrite the vocoder's iSTFT tail into HTP-friendly ops, bit-identical to the exported graph.

  (1) OLA: the four diagonal ConvTranspose layers become Mul(window) + Reshape[T,K,H] -> Transpose
      -> K branches (Slice, Pad shifted along the frame axis) -> Add -> Slice[n//2 : n//2+T*H]
      -> Mul(1/window-sum constant)
  (2) Clip(x, max=c) -> Min(x, c)               (the QAIRT 2.52 converter has no Clip opset 13)
  (3) the window is absorbed into the Mcos/Msin matrices of the irfft (no Mul over 4M elements)
  (4) mixer Conv[1,2,127] -> MatMul blocks of one frame: U[1792,736] @ M[736,184]
  (5) resample sinc Conv[735,1,770] stride 736 -> 2 MatMul [451,736] @ [736,735]
      (padding and sample order of torchaudio _apply_sinc_resample_kernel)

Usage:
    python rewrite_v2.py <in.onnx> <out.onnx> [--head] [--no-validate] [--audio-ref FILE] [--feed FILE]

--head rewrites the iSTFT head graph (validation feed = backbone output); otherwise the full
vocoder graph (validation feed = the code grid). Both expect the node names of the exported
graphs (zac_t112.onnx / zac_head.onnx from the upstream exporter).

Validation (default on) runs the rewritten graph with ONNX Runtime and prints the SNR against
the fp32 reference audio. `--audio-ref` is that reference (329280 samples at 44100 Hz,
float32 .npy, default audio_ref_t112.npy); `--feed` is the input for the validation run
(default: codes_t112.npy for the full graph, ref_sub9.npy for the head). If either file is
missing, the validation is skipped.
"""
import argparse
import collections
import math
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def log(*a):
    print(*a, flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src", help="iSTFT head ONNX (zac_head.onnx, use with --head) or full vocoder (zac_t112.onnx)")
ap.add_argument("dst", help="rewritten ONNX (zac_head_v2.onnx / zac_t112_v2.onnx)")
ap.add_argument("--head", action="store_true", help="source is the iSTFT head graph, not the whole vocoder")
ap.add_argument("--no-validate", action="store_true", help="skip the ONNX Runtime check")
ap.add_argument("--audio-ref", default="audio_ref_t112.npy", help="fp32 reference audio (.npy) for validation")
ap.add_argument("--feed", default="", help="validation input (default: ref_sub9.npy with --head, codes_t112.npy else)")
args = ap.parse_args()

MODE = "head" if args.head else "full"
FEED = args.feed or ("ref_sub9.npy" if args.head else "codes_t112.npy")
T, HOP = 1792, 184            # iSTFT frame = 240 Hz * 7.47 s (NOT the 112 codec frames at 15 fps)
NEED = L = T * HOP            # 329728 samples at 44160 Hz
ORIG, NEW, LOWPASS_WIDTH = 44160, 44100, 16     # torchaudio Resample(44160, 44100, lowpass_filter_width=16)
TARGET = math.ceil(NEW * L / ORIG)              # 329280 samples at 44100 Hz


t0 = time.time()
m = onnx.load(args.src)
g = m.graph
names = [n.name for n in g.node]
const_nodes = {n.output[0]: n for n in g.node if n.op_type == "Constant"}
init_by_name = {i.name: i for i in g.initializer}
log(f"load {time.time()-t0:.0f}s: {len(g.node)} nodes, {len(g.initializer)} initializers")


def const_arr(name):
    for a in const_nodes[name].attribute:
        if a.name == "value":
            return numpy_helper.to_array(a.t)
    raise KeyError(name)


def set_const(name, arr):
    for a in const_nodes[name].attribute:
        if a.name == "value":
            a.t.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(arr.astype(np.float32)), name))
            return
    raise KeyError(name)


new_inits, ola_nodes, tail_nodes = [], [], []
cur = ola_nodes                                   # current list of nodes being built


def init_f(name, arr):
    new_inits.append(numpy_helper.from_array(np.ascontiguousarray(arr.astype(np.float32)), name))


def init_i(name, arr):
    new_inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name))


init_f("ola_zero", np.zeros((), dtype=np.float32))  # constant_value = 0 for every Pad


def node(name, op, inputs, out, **attrs):
    cur.append(helper.make_node(op, inputs, [out], name=name, **attrs))


def slice_node(name, data, out, starts, ends, axes):
    init_i(name + "_st", starts)
    init_i(name + "_en", ends)
    init_i(name + "_ax", axes)
    node(name, "Slice", [data, name + "_st", name + "_en", name + "_ax"], out)


def reshape_node(name, data, out, shape):
    init_i(name + "_sh", shape)
    node(name, "Reshape", [data, name + "_sh"], out)


def pad_node(name, data, out, pads):
    init_i(name + "_pads", pads)
    node(name, "Pad", [data, name + "_pads", "ola_zero"], out, mode="constant")


# ---------------------------------------------------------------- (1) OLA
wname = {"num0": "onnx::ConvTranspose_3030", "den0": "onnx::ConvTranspose_3042",
         "num1": "onnx::ConvTranspose_3096", "den1": "onnx::ConvTranspose_3108"}
wts = {k: const_arr(v) for k, v in wname.items()}


def ola_branch(x_in, y_out, tag, wn, wd):
    """x_in [1,T,n] (windowed already: see (3)) -> y_out [1, T*H]. Returns the window (numerator diagonal)."""
    n = wn.shape[0]
    K = n // HOP
    assert K * HOP == n
    dn = wn[np.arange(n), 0, np.arange(n)].astype(np.float64)
    dd = wd[np.arange(n), 0, np.arange(n)].astype(np.float64)
    assert np.abs(dn ** 2 - dd).max() < 1e-5, "denominator is not win^2"
    Lfull = (T - 1) * HOP + n
    wsum = np.zeros(Lfull)
    for t in range(T):
        wsum[t * HOP: t * HOP + n] += dd
    s0 = n // 2
    p = f"ola_{tag}"
    init_f(p + "_inv", (1.0 / wsum[s0: s0 + NEED]).reshape(1, 1, NEED))
    reshape_node(p + "_r0", x_in, p + "_x", [T, K, HOP])
    node(p + "_tr", "Transpose", [p + "_x"], p + "_z", perm=[1, 0, 2])
    acc = None
    for k in range(K):
        slice_node(f"{p}_k{k}", p + "_z", f"{p}_s{k}", [k], [k + 1], [0])
        reshape_node(f"{p}_kr{k}", f"{p}_s{k}", f"{p}_r{k}", [T, HOP])
        pad_node(f"{p}_kp{k}", f"{p}_r{k}", f"{p}_q{k}", [k, 0, K - 1 - k, 0])   # shift of k FRAME (axis 0)
        if acc is None:
            acc = f"{p}_q{k}"
        else:
            node(f"{p}_a{k}", "Add", [acc, f"{p}_q{k}"], f"{p}_acc{k}")
            acc = f"{p}_acc{k}"
    reshape_node(p + "_rl", acc, p + "_flat", [1, 1, (T + K - 1) * HOP])
    slice_node(p + "_cut", p + "_flat", p + "_cutd", [s0], [s0 + NEED], [2])
    node(p + "_norm", "Mul", [p + "_cutd", p + "_inv"], p + "_normd")
    reshape_node(p + "_out", p + "_normd", y_out, [1, NEED])
    log(f"  OLA {tag}: n={n} K={K} s0={s0} | window-sum min {wsum[s0:s0+NEED].min():.4f} max {wsum[s0:s0+NEED].max():.4f}")
    return dn


dn0 = ola_branch("/head/Add_1_output_0", "/head/Gather_3_output_0", "b0", wts["num0"], wts["den0"])
dn1 = ola_branch("/head/Add_4_output_0", "/head/Gather_6_output_0", "b1", wts["num1"], wts["den1"])

# ---------------------------------------------------------------- (3) window inside Mcos/Msin
for nm, dn in (("/head/Constant_9_output_0", dn0), ("/head/Constant_10_output_0", dn0),
               ("/head/Constant_26_output_0", dn1), ("/head/Constant_27_output_0", dn1)):
    a = const_arr(nm)
    assert a.shape[1] == dn.size, (a.shape, dn.size)
    set_const(nm, a * dn[None, :])
log("window absorbed into the Mcos/Msin of both branches")

# ---------------------------------------------------------------- (4) mixer + (5) resample
cur = tail_nodes
Kres = numpy_helper.to_array(init_by_name["to_external.kernel"])[:, 0, :].astype(np.float64)   # [735, 770]
Wm = numpy_helper.to_array(init_by_name["head.mixer.weight"])[0].astype(np.float64)           # [2, 127]
assert Kres.shape == (735, 770) and Wm.shape == (2, 127), (Kres.shape, Wm.shape)
# y[b, r] = sum_c sum_j w[c, j] * xpad[c, b*H + r + j];  U[b, c*H + q] = xpad[c, b*H + q] per q < H,
# U[b, 368 + c*H + m] = xpad[c, b*H + H + m]   (q = r + j in [0, H+126))
Mx = np.zeros((736, HOP))
for c in range(2):
    for j in range(127):
        for r in range(HOP):
            q = r + j
            row = c * HOP + q if q < HOP else 368 + c * HOP + (q - HOP)
            Mx[row, r] += Wm[c, j]
init_f("tail_M", Mx)                                                  # [736, 184]
reshape_node("tm_r", "/head/Cast_2_output_0", "tm_x", [2, L])
pad_node("tm_p", "tm_x", "tm_xp", [0, 63, 0, HOP + T * HOP - L - 63])  # 63 left, 121 right
for i, off in enumerate((0, HOP)):
    slice_node(f"tm_s{i}", "tm_xp", f"tm_y{i}", [0, off], [2, off + T * HOP], [0, 1])
    reshape_node(f"tm_r{i}b", f"tm_y{i}", f"tm_z{i}", [2, T, HOP])
    node(f"tm_t{i}", "Transpose", [f"tm_z{i}"], f"tm_u{i}", perm=[1, 0, 2])
    reshape_node(f"tm_f{i}", f"tm_u{i}", f"tm_X{i}", [T, 368])
node("tm_cat", "Concat", ["tm_X0", "tm_X1"], "tm_U", axis=1)          # [1792, 736]
node("tm_mm", "MatMul", ["tm_U", "tail_M"], "tm_Y")                    # [1792, 184]
reshape_node("tm_out", "tm_Y", "tm_ymix", [1, 1, L])

og, ng = ORIG // math.gcd(ORIG, NEW), NEW // math.gcd(ORIG, NEW)      # 736, 735 (reduced frequencies)
width = math.ceil(LOWPASS_WIDTH * og / ng)                          # 17: torchaudio uses reduced (16*736/735)
Lp = L + 2 * width + og                                             # pad (width, width + 736)
nb = (Lp - 770) // og + 1                                           # conv blocks (stride 736) = 449
N = nb + 1
KA = Kres[:, :736]
KB = np.zeros((735, 736))
KB[:, :34] = Kres[:, 736:]
init_f("tr_KA", KA.T)                                                 # [736, 735]
init_f("tr_KB", KB.T)
reshape_node("tr_r", "tm_ymix", "tr_x", [L])
pad_node("tr_p", "tr_x", "tr_xp", [width, N * 736 - L - width])
reshape_node("tr_rb", "tr_xp", "tr_X", [N, 736])
slice_node("tr_sX", "tr_X", "tr_Xa", [0], [N - 1], [0])
slice_node("tr_sXn", "tr_X", "tr_Xn", [1], [N], [0])
node("tr_m1", "MatMul", ["tr_Xa", "tr_KA"], "tr_Y1")
node("tr_m2", "MatMul", ["tr_Xn", "tr_KB"], "tr_Y2")
node("tr_add", "Add", ["tr_Y1", "tr_Y2"], "tr_Y")                      # [451, 735]
reshape_node("tr_rf", "tr_Y", "tr_flat", [1, 1, (N - 1) * 735])
slice_node("tr_cut", "tr_flat", "audio", [0], [TARGET], [2])
log(f"mixer -> MatMul U[{T},736] @ M[736,{HOP}] ({T*736*HOP/1e6:.0f} MMAC) | "
    f"resample -> 2 MatMul [{N-1},736] @ [736,735] ({2*(N-1)*736*735/1e6:.0f} MMAC), width={width}, nb={nb}, target={TARGET}")

# ---------------------------------------------------------------- reassembly
drop_idx = set()
for a, b in (("/head/ConvTranspose", "/head/Gather_3"), ("/head/ConvTranspose_2", "/head/Gather_6"),
             ("/head/mixer/Conv", "/Slice")):
    ia, ib = names.index(a), names.index(b)
    drop_idx.update(range(ia, ib + 1))
insert_at = names.index("/head/Unsqueeze_6")          # first consumer of the OLA; tail nodes go last
last_ola_prod = max(names.index("/head/Add_1"), names.index("/head/Add_4"))
assert last_ola_prod < insert_at and insert_at not in drop_idx
new_graph_nodes = ([n for i, n in enumerate(g.node) if i not in drop_idx and i < insert_at]
                   + ola_nodes
                   + [n for i, n in enumerate(g.node) if i not in drop_idx and i >= insert_at]
                   + tail_nodes)
log(f"removed {len(drop_idx)} nodes, added {len(ola_nodes) + len(tail_nodes)}")

n_clip = 0
for i, n in enumerate(new_graph_nodes):
    if n.op_type == "Clip":
        assert n.input[1] == "", "Clip with min: handle Max+Min"
        new_graph_nodes[i] = helper.make_node("Min", [n.input[0], n.input[2]], list(n.output), name=n.name + "_min")
        n_clip += 1
used = {x for n in new_graph_nodes for x in n.input}
new_initializers = [i for i in list(g.initializer) + new_inits if i.name in used]
log(f"Clip(max)->Min: {n_clip} | initializers: {len(g.initializer)} -> {len(new_initializers)} (orphans removed)")
ops = collections.Counter(n.op_type for n in new_graph_nodes)
log("op histogram: " + ", ".join(f"{k}={v}" for k, v in ops.most_common()))

outs = [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, TARGET]) if o.name == "audio" else o
        for o in g.output]
m2 = helper.make_model(helper.make_graph(new_graph_nodes, g.name, list(g.input), outs, initializer=new_initializers),
                       opset_imports=list(m.opset_import), producer_name="rewrite_v2")
m2.ir_version = m.ir_version
onnx.save(m2, args.dst)
log(f"saved {args.dst}")
del m, g, m2

# ---------------------------------------------------------------- validation with ORT
if args.no_validate:
    log("validation skipped")
elif not (os.path.exists(args.audio_ref) and os.path.exists(FEED)):
    log(f"validation skipped: missing {args.audio_ref if not os.path.exists(args.audio_ref) else FEED}")
else:
    ref = np.load(args.audio_ref).reshape(-1).astype(np.float64)
    feed = np.load(FEED)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    t1 = time.time()
    sess = ort.InferenceSession(args.dst, so, providers=["CPUExecutionProvider"])
    key = sess.get_inputs()[0].name
    times = []
    for i in range(5):
        t2 = time.time()
        out = sess.run(None, {key: feed})[0]
        times.append(time.time() - t2)
    out = np.asarray(out, dtype=np.float32).reshape(-1).astype(np.float64)
    assert out.size == ref.size, (out.size, ref.size)
    d = ref - out
    snr = 10 * math.log10(float((ref ** 2).sum()) / (float((d ** 2).sum()) + 1e-300))
    seg = 44100 * 2
    snr_seg = [10 * math.log10(float((ref[i*seg:(i+1)*seg] ** 2).sum()) / (float((d[i*seg:(i+1)*seg] ** 2).sum()) + 1e-300))
               for i in range(4)]
    log(f"session {time.time()-t1:.1f}s | run ms {[round(1000*x) for x in times]} | median warm {1000*float(np.median(times[1:])):.0f} ms")
    log(f"SNR vs fp32 reference: {snr:.1f} dB | per 2 s stretch {[round(s, 1) for s in snr_seg]} | "
        f"max|diff| {np.abs(d).max():.2e} | NaN {int(np.isnan(out).sum())} Inf {int(np.isinf(out).sum())}")
    log("OK")
