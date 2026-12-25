"""Check the three examples on the page against the original GPT-2 and the shipped 8-bit file."""

import json
import os
import re

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import onnxruntime as ort
import torch

from common import BUILD, ROOT
from reference import Reference, mask_without


def main():
    # The page's own list is the source, so this can't drift from what people see.
    source = (ROOT / "site" / "examples.js").read_text()
    examples = json.loads(re.search(r"= (\[.*\]);", source, re.S).group(1))
    ref = Reference()
    means = torch.tensor(np.load(BUILD / "head_means.npy"))
    session = ort.InferenceSession(BUILD / "gpt2-heads-q8.onnx", providers=["CPUExecutionProvider"])

    def original(ids, off):
        return ref.run(ids, mask_without(off), means)[0][0].softmax(-1).numpy()

    def shipped(ids, off):
        out = session.run(["logits"], dict(
            input_ids=ids.numpy().astype(np.int32), head_mask=mask_without(off).numpy(),
            use_mean=np.ones(1, np.float32)))[0][0]
        return torch.tensor(out).softmax(-1).numpy()

    for e in examples:
        ids = ref.ids(e["text"])
        print(f'\n{e["text"]}   [off: {", ".join(f"{a}.{b}" for a, b in e["heads"])}]')
        for name, run in (("original", original), ("shipped", shipped)):
            before, after = run(ids, []), run(ids, [tuple(h) for h in e["heads"]])
            top, now = before.argmax(), after.argmax()
            word = lambda i: ref.tok.decode([int(i)])
            print(f"  {name:9s}{word(top)!r} {100 * before[top]:.1f}% -> {100 * after[top]:.1f}%, "
                  f"top word now {word(now)!r} {100 * after[now]:.1f}%")


if __name__ == "__main__":
    main()
