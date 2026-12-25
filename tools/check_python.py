"""Compare a built graph with the original GPT-2 reference, using onnxruntime on the CPU."""

import json
import sys
import time

import numpy as np
import onnxruntime as ort

from common import BUILD, TESTS


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def check(name):
    s = ort.InferenceSession(BUILD / f"gpt2-heads-{name}.onnx", providers=["CPUExecutionProvider"])
    ref, spec = np.load(BUILD / "reference.npz"), json.loads((TESTS / "reference.json").read_text())

    def run(ids, mask, mode):
        ids = np.broadcast_to(np.array(ids, np.int32), (len(mask), len(ids)))
        return s.run(None, dict(input_ids=ids, head_mask=mask.astype(np.float32),
                                use_mean=np.array([mode == "mean"], np.float32)))

    dl, dp, order = [], [], 0
    for c, want in zip(spec["cases"], ref["logits"]):
        mask = np.ones((1, 12, 12))
        for layer, head in c["off"]:
            mask[0, layer, head] = 0
        got = run(c["ids"], mask, c["mode"])[0][0]
        dl.append(np.abs(got - want).max())
        dp.append(np.abs(softmax(got) - softmax(want)).max())
        order += list(np.argsort(-got)[:5]) == list(np.argsort(-want)[:5])
    n_clean = sum(not c["off"] for c in spec["cases"])
    print(f"\n{name}: all heads on, {n_clean} texts: max logit diff {max(dl[:n_clean]):.4f}, "
          f"max probability diff {100 * max(dp[:n_clean]):.3f} points")
    print(f"  with heads off, {len(dl) - n_clean} cases: max logit diff {max(dl[n_clean:]):.4f}, "
          f"max probability diff {100 * max(dp[n_clean:]):.3f} points; same top 5 in order {order}/{len(dl)}")

    v = [run(i, np.ones((1, 12, 12)), "zero")[0][0] for i in json.loads((BUILD / "validation.json").read_text())]
    v, want = np.stack(v), ref["validation"]
    d = 100 * np.abs(softmax(v) - softmax(want)).max(-1)
    print(f"  {len(v)} other prompts: probability diff median {np.median(d):.3f}, 95th percentile "
          f"{np.percentile(d, 95):.3f}, max {d.max():.3f} points; same top word "
          f"{(v.argmax(-1) == want.argmax(-1)).sum()}/{len(v)}")

    ids, top = spec["sweep_ids"], spec["top_id"]
    clean, attn = run(ids, np.ones((1, 12, 12)), "zero")
    print(f"  attention max diff {np.abs(attn[0] - ref['attn']).max():.5f}")
    for mode in ("zero", "mean"):
        mask = np.ones((144, 12, 12))
        mask[np.arange(144), np.arange(144) // 12, np.arange(144) % 12] = 0
        t = time.time()
        got = np.concatenate([run(ids, mask[i:i + 16], mode)[0] for i in range(0, 144, 16)])
        t = time.time() - t
        alone = run(ids, mask[100:101], mode)[0][0]
        lp = lambda x: np.log(softmax(x)[..., top])
        a, b = lp(got) - lp(clean[0]), lp(ref[f"sweep_{mode}"]) - lp(ref["clean"])
        c, d = got[:, top] - clean[0, top], ref[f"sweep_{mode}"][:, top] - ref["clean"][top]
        print(f"  grid, {mode}: logit effect max diff {np.abs(c - d).max():.4f} (range {d.min():.2f}..{d.max():.2f}), "
              f"log-prob effect max diff {np.abs(a - b).max():.4f}, r={np.corrcoef(a, b)[0, 1]:.5f}, "
              f"batched vs alone {np.abs(alone - got[100]).max():.1e}, {t:.1f}s")


for name in sys.argv[1:]:
    check(name)
