#!/usr/bin/env python3
"""Rewrite the vocoder attention blocks into plain MatMul + Mul/Add ops (HTP-friendly).

The exported graph applies RoPE through Split / Unsqueeze / Concat / Squeeze chains; on the
Hexagon DSP those layout ops cost most of the cycles. This rewrite replaces each (q, k) pair
with the complex rotation written as two MatMuls:
    y = x*cos(t, f) + (-i*x)*sin(t, f)          (re, im pairs adjacent, f = 0..31)
"-i*x" is a constant 64x64 matrix, so:  x4 = x reshaped [B,T,H,64]; ix = MatMul(x4, M);
y = x4*cos + ix*sin. The cos/sin tables [1,T,1,32] are tiled x2 on the last axis. The v
project's Squeeze becomes a Reshape. The output is bit-identical to the original graph.

Usage:
    python rewrite_rope.py <in.onnx> <out.onnx> [--no-validate] [--codes FILE] [--ref FILE]

Validation (default on) runs the rewritten graph with ONNX Runtime on the CPU and prints the
SNR against the original graph. `--codes` is the vocoder input code grid [1,10,112]
(int64, default codes_t112.npy in the current folder); `--ref` is an optional precomputed
output to compare against instead of running the original graph.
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
from onnx import helper, numpy_helper


def log(*a):
    print(*a, flush=True)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src", help="vocoder stages subgraph ONNX (zac_sub9.onnx)")
ap.add_argument("dst", help="rewritten ONNX (e.g. zac_sub9_rope.onnx)")
ap.add_argument("--no-validate", action="store_true", help="skip the ONNX Runtime check")
ap.add_argument("--codes", default="codes_t112.npy", help="code grid [1,10,112] for validation")
ap.add_argument("--ref", help="precomputed reference output (avoids running the original graph)")
args = ap.parse_args()

t0 = time.time()
m = onnx.load(args.src)
g = m.graph
nodes = list(g.node)
log(f"load {time.time()-t0:.0f}s: {len(nodes)} nodes, {len(g.initializer)} initializers")
init_by_name = {i.name: i for i in g.initializer}
const_val = {}
for n in nodes:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value":
                const_val[n.output[0]] = numpy_helper.to_array(a.t)


def cval(name):
    if name in init_by_name:
        return numpy_helper.to_array(init_by_name[name])
    return const_val.get(name)


def attr(n, k, default=None):
    for a in n.attribute:
        if a.name == k:
            if a.type == onnx.AttributeProto.INTS:
                return list(a.ints)
            if a.type == onnx.AttributeProto.INT:
                return a.i
    return default


prod = {o: n for n in nodes for o in n.output}
cons = collections.defaultdict(list)
for n in nodes:
    for i in n.input:
        cons[i].append(n)
graph_out = {o.name for o in g.output}


def only(t, op=None):
    """Single consumer (Shape nodes, used only to compute a Reshape shape, are ignored)."""
    cs = [c for c in cons[t] if c.op_type != "Shape"]
    assert len(cs) == 1, (t, [c.name for c in cs])
    if op:
        assert cs[0].op_type == op, (t, cs[0].op_type)
    return cs[0]


new_inits, tiled = [], {}
insert_at = {}                                   # id(node) -> nodes inserted at its place
remove = set()
n_rope = n_v = 0


def init_i(name, arr):
    new_inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name))


def tile_table(tab, tag, out):
    """[1,T,1,32] -> out [1,T,1,64] (every value repeated x2: valid for the re,im pair).
    Returns (output name, new nodes to insert): q and k of a layer share the same table."""
    if tab in tiled:
        return tiled[tab], []
    ax = helper.make_node("Unsqueeze", [tab, tag + "_ax"], [tag + "_u5"], name=tag + "_unsq")   # [1,T,1,32,1]
    cc = helper.make_node("Concat", [tag + "_u5", tag + "_u5"], [tag + "_t2"], name=tag + "_tile", axis=4)   # [1,T,1,32,2]
    rs = helper.make_node("Reshape", [tag + "_t2", tag + "_sh"], [out], name=tag + "_resh")
    tiled[tab] = out
    return out, [ax, cc, rs]


for n in nodes:
    if n.op_type != "Split" or len(n.output) != 3:
        continue
    r = prod.get(n.input[0])
    if r is None or r.op_type != "Reshape":
        continue
    mm = prod.get(r.input[0])
    if mm is None or mm.op_type != "MatMul" or "qkv" not in mm.name:
        continue
    q5, k5, v5 = n.output
    layer = mm.name.rsplit("/", 1)[0]             # e.g. /stages.0  or  /stages.0/qkv_1 (unique names)
    shq = prod[r.input[1]]                         # Concat of the qkv shape: [B, T, 3, H, 64]
    dims = None
    for t5, lab in ((q5, "q"), (k5, "k")):
        p = f"{layer}/rope_{lab}"
        sq = only(t5, "Squeeze")
        nxt = only(sq.output[0])
        rm = [sq]
        if nxt.op_type == "Cast":
            rs = only(nxt.output[0], "Reshape")
            rm.append(nxt)
        else:
            rs = nxt
        shc = prod[rs.input[1]]
        assert shc.op_type == "Concat", shc.name
        if dims is None:
            dims = (shc.input[0], shc.input[1]) + tuple(int(np.asarray(cval(x)).ravel()[0]) for x in shc.input[2:5])
        dimB, dimT, H, F, two = dims
        assert two == 2, two
        D = F * two
        sp2 = only(rs.output[0], "Split")
        assert len(sp2.output) == 2 and attr(sp2, "axis", 0) in (-1, 4), sp2.name
        sqa, sqb = only(sp2.output[0], "Squeeze"), only(sp2.output[1], "Squeeze")
        a, b = sqa.output[0], sqb.output[0]
        rm += [rs, sp2, sqa, sqb]
        muls_a = [c for c in cons[a] if c.op_type == "Mul"]
        assert len(muls_a) == 2, [c.name for c in muls_a]
        mul_ac = next(c for c in muls_a if cons[c.output[0]][0].op_type == "Sub")
        sub = cons[mul_ac.output[0]][0]
        mul_bs = prod[sub.input[1]]
        cosT = next(x for x in mul_ac.input if x != a)
        sinT = next(x for x in mul_bs.input if x != b)
        mul_as = next(c for c in muls_a if c is not mul_ac)
        add = only(mul_as.output[0], "Add")
        mul_bc = prod[add.input[1]]
        # pattern consistency: re = a*cos - b*sin ; im = a*sin + b*cos
        assert {x for x in mul_bs.input if x != b} == {sinT}
        assert {x for x in mul_as.input if x != a} == {sinT} and {x for x in mul_bc.input if x != b} == {cosT}
        assert prod[cosT].op_type == "Unsqueeze" and prod[sinT].op_type == "Unsqueeze"
        u1, u2 = only(sub.output[0], "Unsqueeze"), only(add.output[0], "Unsqueeze")
        cc = only(u1.output[0], "Concat")
        assert cc.input[1] == u2.output[0] and attr(cc, "axis", 0) in (-1, 4)
        rs2 = only(cc.output[0], "Reshape")
        y_last = only(rs2.output[0])
        y_out = y_last.output[0]
        rm += [mul_ac, mul_bs, sub, mul_as, mul_bc, add, u1, u2, cc, rs2, y_last]
        assert not any(o in graph_out for nd in rm for o in nd.output), "graph output inside the block"
        # --- replacement
        extra = []
        outs = []
        for tab, tg in ((cosT, p + "_cos"), (sinT, p + "_sin")):
            name, new = tile_table(tab, tg, f"{tg}_t64")
            outs.append(name)
            if new:
                init_i(tg + "_ax", [4])                   # [1,T,1,32] -> [1,T,1,32,1]
                init_i(tg + "_sh", [1, -1, 1, D])          # only T is dynamic
                extra += new
        cos4, sin4 = outs
        shc2 = helper.make_node("Concat", [dimB, dimT, f"rope_c{H}", f"rope_c{D}"], [p + "_sh"], name=p + "_shape", axis=0)
        x4 = helper.make_node("Reshape", [t5, p + "_sh"], [p + "_x4"], name=p + "_reshape")
        ix = helper.make_node("MatMul", [p + "_x4", f"rope_M{D}"], [p + "_ix"], name=p + "_mul_i")
        m1 = helper.make_node("Mul", [p + "_x4", cos4], [p + "_xc"], name=p + "_x_cos")
        m2 = helper.make_node("Mul", [p + "_ix", sin4], [p + "_xs"], name=p + "_ix_sin")
        y = helper.make_node("Add", [p + "_xc", p + "_xs"], [p + "_y"], name=p + "_y")
        rm_ids = {id(x) for x in rm}
        for c in cons[y_out]:
            if id(c) not in rm_ids:
                for j, x in enumerate(c.input):
                    if x == y_out:
                        c.input[j] = p + "_y"
        insert_at[id(y_last)] = extra + [shc2, x4, ix, m1, m2, y]
        remove.update(rm_ids)
        n_rope += 1
    # --- v: Squeeze -> Reshape [B,T,H,64] (Squeeze copies 3-4 M cycles on the HTP, Reshape ~1)
    #     the shape reuses the B, T and constants already computed before the Split
    sqv = only(v5, "Squeeze")
    if sqv.output[0] not in graph_out:
        p = f"{layer}/rope_v"
        shv = helper.make_node("Concat", [shq.input[0], shq.input[1], shq.input[3], shq.input[4]], [p + "_sh"],
                               name=p + "_shape", axis=0)
        rv = helper.make_node("Reshape", [v5, p + "_sh"], [sqv.output[0]], name=p + "_reshape")
        insert_at[id(sqv)] = [shv, rv]
        remove.add(id(sqv))
        n_v += 1

log(f"RoPE blocks rewritten: {n_rope}, Reshape for v: {n_v} (expected 2 per stage)")
const_names = {k for nds in insert_at.values() for x in nds for k in x.input if k.startswith("rope_")}
for k in sorted(const_names):
    if k.startswith("rope_c"):
        init_i(k, [int(k[6:])])
    elif k.startswith("rope_M"):
        D = int(k[6:])
        M = np.zeros((D, D), dtype=np.float32)
        for i in range(0, D, 2):
            M[i, i + 1] = 1.0
            M[i + 1, i] = -1.0
        new_inits.append(numpy_helper.from_array(M, k))
        log(f"-i matrix: D={D}")

new_list = []
for x in nodes:
    if id(x) in insert_at:
        new_list.extend(insert_at[id(x)])
    if id(x) not in remove:
        new_list.append(x)
# --- drop dead nodes (orphaned Shape/Slice/Concat/Constant)
need = set(graph_out)
alive = []
for x in reversed(new_list):
    if any(o in need for o in x.output):
        alive.append(x)
        need.update(i for i in x.input if i)
new_list = list(reversed(alive))
# --- topological order (Kahn): replaced nodes go after all their inputs
prod2 = {o: x for x in new_list for o in x.output}
avail = {i.name for i in g.input} | {i.name for i in g.initializer}
pend = [(k, x) for k, x in enumerate(new_list)]
order, placed = [], set()
while pend:
    rest, progressed = [], False
    for k, x in pend:
        if all((i in avail or i in placed or i not in prod2) for i in x.input if i):
            order.append(x)
            placed.update(x.output)
            progressed = True
        else:
            rest.append((k, x))
    if not progressed:
        raise RuntimeError(f"cycle: {[(x.op_type, x.name) for _, x in rest[:5]]}")
    pend = rest
moved = sum(1 for a, b in zip(new_list, order) if a is not b)
new_list = order
log(f"topological order: {moved} nodes moved")
used = {i for x in new_list for i in x.input}
new_init = [i for i in list(g.initializer) + new_inits if i.name in used]
ops = collections.Counter(x.op_type for x in new_list)
old_ops = collections.Counter(x.op_type for x in nodes)
log("ops before -> after: " + ", ".join(f"{k} {old_ops.get(k,0)}->{ops.get(k,0)}" for k in
                                     ("Split", "Concat", "Squeeze", "Unsqueeze", "Reshape", "Slice", "Shape", "Cast",
                                      "MatMul", "Mul", "Constant")))
m2 = helper.make_model(helper.make_graph(new_list, g.name, list(g.input), list(g.output), initializer=new_init),
                       opset_imports=list(m.opset_import), producer_name="rewrite_rope")
m2.ir_version = m.ir_version
onnx.save(m2, args.dst)
log(f"saved {args.dst}: {len(new_list)} nodes (was {len(nodes)}), {len(new_init)} initializers, {time.time()-t0:.0f}s")
del m, g, m2

if not args.no_validate:
    if not os.path.exists(args.codes):
        log(f"validation skipped: {args.codes} not found")
    else:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.log_severity_level = 3
        codes = np.load(args.codes)
        t1 = time.time()
        sess = ort.InferenceSession(args.dst, so, providers=["CPUExecutionProvider"])
        times = []
        for i in range(4):
            t2 = time.time()
            out = sess.run(None, {sess.get_inputs()[0].name: codes})[0]
            times.append(time.time() - t2)
        out = np.asarray(out, dtype=np.float64)
        log(f"ORT rewritten: session+3 runs {time.time()-t1:.1f}s | run ms {[round(1000*x) for x in times]} | out {out.shape}")
        if args.ref and os.path.exists(args.ref):
            ref = np.load(args.ref)
        else:
            s0 = ort.InferenceSession(args.src, so, providers=["CPUExecutionProvider"])
            ref = s0.run(None, {s0.get_inputs()[0].name: codes})[0]
        ref = np.asarray(ref, dtype=np.float64).reshape(out.shape)
        d = ref - out
        snr = 10 * math.log10(float((ref ** 2).sum()) / (float((d ** 2).sum()) + 1e-300))
        log(f"SNR rewritten vs original: {snr:.1f} dB | max|diff| {np.abs(d).max():.3e} | "
            f"NaN {int(np.isnan(out).sum())} Inf {int(np.isinf(out).sum())}")
