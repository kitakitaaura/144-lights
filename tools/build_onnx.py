"""Step 2: build the browser graph straight from the GPT-2 weights.

Inputs
  input_ids   int32  [B, T]        tokens, T <= MAX_TOKENS
  head_mask   float  [B, 12, 12]   1 keeps a head, 0 replaces its output
  use_mean    float  [1]           0: replace with zero, 1: replace with its average output
Outputs
  logits      float  [B, 50257]          scores for the word after the last token
  attentions  float  [B, 12, 12, T, T]   layer, head, from token, to token

In the 8-bit build, a few of the 768 columns of the word table get a correction.
After the last LayerNorm, GPT-2's hidden state has a handful of positions with
values up to 500 times larger than the median. Rounding errors in the matching
columns are multiplied by those values: uncorrected, one column carries about 75%
of the total error. Storing what rounding lost for the 16 worst columns costs
1.6 MB and removes most of it.

Usage: build_onnx.py [fp32|q8] [--block N] [--accuracy N] [--exact N]
"""

import argparse
import json

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from safetensors.numpy import load_file

from common import BUILD, D_HEAD, MAX_TOKENS, N_EMBD, N_HEAD, N_LAYER, N_VOCAB, gpt2_dir

MS = "com.microsoft"


def quantize_blocks(w, block):
    """8-bit weights, one scale and zero point per `block` numbers along each row."""
    rows, cols = w.shape
    assert cols % block == 0
    b = w.reshape(rows, cols // block, block)
    lo = np.minimum(b.min(-1), 0)
    hi = np.maximum(b.max(-1), 0)
    scale = np.where(hi > lo, (hi - lo) / 255.0, 1.0).astype(np.float32)
    zero = np.clip(np.round(-lo / scale), 0, 255).astype(np.uint8)
    q = np.clip(np.round(b / scale[..., None]) + zero[..., None], 0, 255).astype(np.uint8)
    return q, scale, zero


def dequantize(q, scale, zero):
    x = (q.astype(np.float32) - zero[..., None]) * scale[..., None]
    return x.reshape(len(q), -1)


def final_activation_size():
    """RMS of each hidden position after the last LayerNorm, over mean_sample.txt."""
    path = BUILD / "final_rms.npy"
    if not path.exists():
        raise SystemExit("Run reference.py first: build/final_rms.npy is missing.")
    return np.load(path)


class Graph:
    def __init__(self, quant, block, accuracy):
        self.nodes, self.inits, self.n = [], [], 0
        self.quant, self.block, self.accuracy = quant, block, accuracy

    def const(self, name, value):
        self.inits.append(numpy_helper.from_array(np.ascontiguousarray(value), name))
        return name

    def op(self, kind, *inputs, outputs=1, out=None, domain="", **attrs):
        self.n += 1
        names = [out] if out else [f"{kind}_{self.n}" + (f"_{i}" if outputs > 1 else "")
                                   for i in range(outputs)]
        self.nodes.append(h.make_node(kind, list(inputs), names, name=f"{kind}_{self.n}",
                                      domain=domain, **attrs))
        return names if outputs > 1 else names[0]

    def linear(self, name, x, weight, bias):
        """x @ weight + bias, where weight is [in, out] as in the GPT-2 checkpoint."""
        if self.quant:
            y = self.matmul_nbits(name, x, *quantize_blocks(weight.T, self.block))
        else:
            y = self.op("MatMul", x, self.const(f"{name}.weight", weight))
        return self.op("Add", y, self.const(f"{name}.bias", bias))

    def matmul_nbits(self, name, x, q, scale, zero, out=None):
        inputs = [x, self.const(f"{name}.q", q), self.const(f"{name}.scale", scale),
                  self.const(f"{name}.zero", zero)]
        return self.op("MatMulNBits", *inputs, out=out, domain=MS, K=q.shape[1] * q.shape[2],
                       N=q.shape[0], bits=8, block_size=self.block, accuracy_level=self.accuracy)


def build(quant=False, block=32, accuracy=1, exact=16):
    w = {k.removeprefix("transformer."): v for k, v in load_file(gpt2_dir() / "model.safetensors").items()}
    means = np.load(BUILD / "head_means.npy").astype(np.float32)
    g = Graph(quant, block, accuracy)

    i64 = lambda name, *v: g.const(name, np.array(v, np.int64))
    split_shape = i64("shape.heads", 0, 0, N_HEAD, D_HEAD)
    join_shape = i64("shape.join", 0, 0, N_EMBD)
    head_shape = i64("shape.head_mask", -1, N_HEAD, 1, 1)
    ax0, ax1, one = i64("axis0", 0), i64("axis1", 1), i64("one", 1)
    scale = g.const("attn.scale", np.array(1 / np.sqrt(D_HEAD), np.float32))
    unit = g.const("unit", np.array(1, np.float32))
    blocked = np.where(np.tril(np.ones((MAX_TOKENS, MAX_TOKENS), bool)), 0, -1e9).astype(np.float32)

    # Token count, used to cut the position table and the look-ahead mask to size.
    shape = g.op("Shape", "input_ids")
    length = g.op("Slice", shape, one, i64("two", 2), ax0)
    zero2, len2 = i64("zeros2", 0, 0), g.op("Concat", length, length, axis=0)
    causal = g.op("Slice", g.const("causal", blocked), zero2, len2, i64("axes01", 0, 1))
    pos = g.op("Slice", g.const("wpe", w["wpe.weight"][:MAX_TOKENS]), i64("zero1", 0), length, ax0)

    # The word table is used twice: to read words in and to score words out. Store it once.
    if quant:
        table = quantize_blocks(w["wte.weight"], block)
        for part, value in zip(("q", "scale", "zero"), table):
            g.const(f"wte.{part}", value)
        flat = g.op("Reshape", "wte.q", i64("shape.wte", N_VOCAB, N_EMBD))
        words = g.op("GatherBlockQuantized", flat, "input_ids", "wte.scale", "wte.zero", domain=MS,
                     bits=8, block_size=block, gather_axis=0, quantize_axis=1)
    else:
        words = g.op("Gather", g.const("wte", w["wte.weight"]), "input_ids", axis=0)
    x = g.op("Add", words, pos)

    # WebGPU guarantees only 8 storage buffers per shader, so nothing here may
    # split into or join 12 layers at once. Masks are sliced; patterns join in fours.
    masks = [g.op("Slice", "head_mask", i64(f"layer{i}", i), i64(f"layer{i}.end", i + 1), ax1)
             for i in range(N_LAYER)]
    patterns = []

    def norm(name, value):
        return g.op("LayerNormalization", value, g.const(f"{name}.weight", w[f"{name}.weight"]),
                    g.const(f"{name}.bias", w[f"{name}.bias"]), axis=-1, epsilon=1e-5)

    for i in range(N_LAYER):
        p = f"h.{i}"
        qkv = g.linear(f"{p}.attn.c_attn", norm(f"{p}.ln_1", x),
                       w[f"{p}.attn.c_attn.weight"], w[f"{p}.attn.c_attn.bias"])
        q, k, v = g.op("Split", qkv, outputs=3, axis=2, num_outputs=3)
        q = g.op("Transpose", g.op("Reshape", q, split_shape), perm=[0, 2, 1, 3])
        k = g.op("Transpose", g.op("Reshape", k, split_shape), perm=[0, 2, 3, 1])
        v = g.op("Transpose", g.op("Reshape", v, split_shape), perm=[0, 2, 1, 3])
        scores = g.op("Mul", g.op("MatMul", q, k), scale)
        attn = g.op("Softmax", g.op("Add", scores, causal), axis=-1)
        patterns.append(g.op("Unsqueeze", attn, ax1))
        z = g.op("MatMul", attn, v)

        # The switch. Heads are still separate here; c_proj below mixes them.
        m = g.op("Reshape", masks[i], head_shape)
        mean = g.op("Mul", g.const(f"{p}.head_mean", means[i].reshape(1, N_HEAD, 1, D_HEAD)), "use_mean")
        z = g.op("Add", g.op("Mul", z, m), g.op("Mul", g.op("Sub", unit, m), mean))

        z = g.op("Reshape", g.op("Transpose", z, perm=[0, 2, 1, 3]), join_shape)
        x = g.op("Add", x, g.linear(f"{p}.attn.c_proj", z,
                                    w[f"{p}.attn.c_proj.weight"], w[f"{p}.attn.c_proj.bias"]))
        y = g.linear(f"{p}.mlp.c_fc", norm(f"{p}.ln_2", x),
                     w[f"{p}.mlp.c_fc.weight"], w[f"{p}.mlp.c_fc.bias"])
        y = g.op("Gelu", y, approximate="tanh")
        x = g.op("Add", x, g.linear(f"{p}.mlp.c_proj", y,
                                    w[f"{p}.mlp.c_proj.weight"], w[f"{p}.mlp.c_proj.bias"]))

    last = g.op("Slice", x, i64("minus1", -1), i64("end", 2**31 - 1), ax1)
    last = norm("ln_f", last)
    if quant:
        inputs = [last, "wte.q", "wte.scale", "wte.zero"]
        scores = g.op("MatMulNBits", *inputs, domain=MS, K=N_EMBD, N=N_VOCAB, bits=8,
                      block_size=block, accuracy_level=accuracy)
        if exact:
            lost = w["wte.weight"] - dequantize(*table)
            cols = np.sort(np.argsort(-final_activation_size() * np.sqrt((lost**2).mean(0)))[:exact])
            fix = g.op("Cast", g.const("wte.fix", lost[:, cols].T.astype(np.float16)), to=T.FLOAT)
            big = g.op("Gather", last, g.const("wte.fix_columns", cols.astype(np.int64)), axis=2)
            scores = g.op("Add", scores, g.op("MatMul", big, fix))
    else:
        scores = g.op("MatMul", last, g.op("Transpose", "wte", perm=[1, 0]))
    g.op("Squeeze", scores, ax1, out="logits")
    fours = [g.op("Concat", *patterns[i:i + 4], axis=1) for i in range(0, N_LAYER, 4)]
    g.op("Concat", *fours, axis=1, out="attentions")

    graph = h.make_graph(
        g.nodes, "gpt2-small-head-switches",
        [h.make_tensor_value_info("input_ids", T.INT32, ["B", "T"]),
         h.make_tensor_value_info("head_mask", T.FLOAT, ["B", N_LAYER, N_HEAD]),
         h.make_tensor_value_info("use_mean", T.FLOAT, [1])],
        [h.make_tensor_value_info("logits", T.FLOAT, ["B", N_VOCAB]),
         h.make_tensor_value_info("attentions", T.FLOAT, ["B", N_LAYER, N_HEAD, "T", "T"])],
        g.inits)
    model = h.make_model(graph, ir_version=10,
                         opset_imports=[h.make_opsetid("", 20), h.make_opsetid(MS, 1)])
    onnx.checker.check_model(model)
    return model


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=["fp32", "q8"])
    a.add_argument("--block", type=int, default=32)
    a.add_argument("--accuracy", type=int, default=1)
    a.add_argument("--exact", type=int, default=16)
    a.add_argument("--name")
    a = a.parse_args()
    name = a.name or a.kind
    model = build(a.kind == "q8", a.block, a.accuracy, a.exact)
    path = BUILD / f"gpt2-heads-{name}.onnx"
    onnx.save(model, path)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")
