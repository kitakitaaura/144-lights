"""Step 1: reference outputs from the original GPT-2.

Uses the unmodified Hugging Face GPT-2 with a hook on the input of each
attention output projection (attn.c_proj). At that point the 12 heads are still
12 separate 64-number slices, so one head can be replaced without touching the
others:

    z = mask * z + (1 - mask) * replacement

replacement is 0 (zero ablation) or the head's average output over
mean_sample.txt (mean ablation).
"""

import json
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from common import (BUILD, D_HEAD, IOI, N_EMBD, N_HEAD, N_LAYER, NAME_MOVERS,
                    NEGATIVE_NAME_MOVERS, ROOT, SENTENCES, TESTS, gpt2_dir)

torch.set_grad_enabled(False)


class Reference:
    def __init__(self):
        path = gpt2_dir()
        self.tok = GPT2TokenizerFast.from_pretrained(path)
        self.model = GPT2LMHeadModel.from_pretrained(
            path, attn_implementation="eager", dtype=torch.float32).eval()
        self.mask = None
        self.replacement = None
        self.captured = None
        for layer, block in enumerate(self.model.transformer.h):
            block.attn.c_proj.register_forward_pre_hook(self._hook(layer))

    def _hook(self, layer):
        def hook(_module, args):
            z = args[0]
            heads = z.view(*z.shape[:-1], N_HEAD, D_HEAD)
            if self.captured is not None:
                self.captured[layer] = heads.clone()
            if self.mask is None:
                return None
            m = self.mask[:, layer].view(-1, 1, N_HEAD, 1)
            heads = m * heads + (1 - m) * self.replacement[layer]
            return (heads.reshape(z.shape),)
        return hook

    def ids(self, text):
        return self.tok(text, return_tensors="pt").input_ids

    def head_means(self, text):
        """Average output of each head over every token except the first of each passage.

        GPT-2 treats position 0 very differently from the rest, so it is left out.
        """
        total = torch.zeros(N_LAYER, N_HEAD, D_HEAD, dtype=torch.float64)
        final = torch.zeros(N_EMBD, dtype=torch.float64)
        count = 0
        for passage in [p.strip() for p in text.split("\n\n") if p.strip()]:
            self.mask, self.captured = None, {}
            hidden = self.model.transformer(self.ids(passage)).last_hidden_state
            final += (hidden[0, 1:].double() ** 2).sum(0)
            for layer in range(N_LAYER):
                total[layer] += self.captured[layer][0, 1:].double().sum(0)
            count += self.captured[0].shape[1] - 1
        self.captured = None
        return (total / count).float(), (final / count).sqrt().float(), count

    def run(self, ids, mask=None, means=None):
        """Last-position logits [B, vocab] and attention [B, layer, head, T, T]."""
        self.mask = mask
        if mask is not None:
            self.replacement = means if means is not None else torch.zeros(N_LAYER, N_HEAD, D_HEAD)
            ids = ids.expand(mask.shape[0], -1)
        out = self.model(ids, output_attentions=True)
        return out.logits[:, -1], torch.stack(out.attentions, 1)


def mask_without(heads):
    m = torch.ones(1, N_LAYER, N_HEAD)
    for layer, head in heads:
        m[0, layer, head] = 0
    return m


def single_head_masks():
    m = torch.ones(144, N_LAYER, N_HEAD)
    for i in range(144):
        m[i, i // 12, i % 12] = 0
    return m


def main():
    BUILD.mkdir(exist_ok=True)
    ref = Reference()
    sample = (ROOT / "tools" / "mean_sample.txt").read_text()
    means, final_rms, n_tokens = ref.head_means(sample)
    np.save(BUILD / "head_means.npy", means.numpy())
    np.save(BUILD / "final_rms.npy", final_rms.numpy())
    print(f"head means: {n_tokens} tokens")

    # An all-ones mask must change nothing.
    ids = ref.ids(IOI)
    a, _ = ref.run(ids)
    b, _ = ref.run(ids, torch.ones(1, N_LAYER, N_HEAD))
    assert torch.equal(a, b)

    rng = np.random.default_rng(0)
    some = [tuple(int(v) for v in divmod(int(i), 12)) for i in rng.choice(144, 20, replace=False)]
    cases = [dict(text=s, off=[], mode="zero") for s in SENTENCES]
    for mode in ("zero", "mean"):
        for off in ([(9, 9)], [(0, 1)], NAME_MOVERS, NEGATIVE_NAME_MOVERS, some,
                    [(0, h) for h in range(12)]):
            cases.append(dict(text=IOI, off=off, mode=mode))
        cases.append(dict(text=SENTENCES[-1], off=[(5, 5), (6, 9), (11, 3)], mode=mode))
        cases.append(dict(text=IOI, off=[divmod(i, 12) for i in range(144)], mode=mode))

    logits = []
    for c in cases:
        ids = ref.ids(c["text"])
        c["ids"] = ids[0].tolist()
        out, _ = ref.run(ids, mask_without(c["off"]), means if c["mode"] == "mean" else None)
        logits.append(out[0].numpy())
    logits = np.stack(logits).astype("<f4")

    ids = ref.ids(IOI)
    clean, attn = ref.run(ids)
    sweep = {}
    for mode in ("zero", "mean"):
        full, _ = ref.run(ids, single_head_masks(), means if mode == "mean" else None)
        sweep[mode] = full.numpy().astype("<f4")
        # A row of a batch must equal the same run done alone.
        alone, _ = ref.run(ids, single_head_masks()[117:118], means if mode == "mean" else None)
        print(f"{mode}: batch row vs alone, max |diff| = {np.abs(sweep[mode][117] - alone.numpy()).max():.2e}")

    # A wider check of the 8-bit file: clean predictions on prompts used for nothing else.
    prompts = (ROOT / "tools" / "validation_prompts.txt").read_text().splitlines()
    prompt_ids = [ref.ids(t) for t in prompts]
    (BUILD / "validation.json").write_text(json.dumps([i[0].tolist() for i in prompt_ids]))
    validation = np.stack([ref.run(i)[0][0].numpy() for i in prompt_ids])

    np.savez(BUILD / "reference.npz", validation=validation, logits=logits, attn=attn[0].numpy(),
             sweep_zero=sweep["zero"], sweep_mean=sweep["mean"], clean=clean[0].numpy())

    TESTS.mkdir(exist_ok=True)
    top = int(clean[0].argmax())
    logits.tofile(TESTS / "reference_logits.f32")
    attn[0].numpy().astype("<f4").tofile(TESTS / "reference_attn.f32")
    np.stack([np.stack([sweep[m][:, top], torch.logsumexp(torch.tensor(sweep[m]), -1).numpy()])
              for m in ("zero", "mean")]).astype("<f4").tofile(TESTS / "reference_sweep.f32")
    (TESTS / "reference.json").write_text(json.dumps(
        dict(cases=cases, top_id=top, sweep_ids=ids[0].tolist(), mean_tokens=n_tokens), indent=1))

    # Tokenizer cases for the JavaScript port.
    texts = SENTENCES + ["", " ", "  two  spaces ", "trailing space ", "it's we'll they'd I'm",
                         "naïve façade 東京タワー Привет", "a\n\n\tb", "👩‍👩‍👧 family", "x" * 40,
                         "$12.50 (approx.) #1!", "\u00a0nbsp", "ALL CAPS and MiXeD", "<|endoftext|>",
                         sample]
    # split_special_tokens: typed "<|endoftext|>" is treated as plain text, as in the page.
    (TESTS / "tokenizer.json").write_text(json.dumps(
        [dict(text=t, ids=ref.tok(t, split_special_tokens=True).input_ids) for t in texts]))

    # Summary against the numbers in the paper.
    p = torch.softmax(clean[0], -1)
    print("\ntop 5:", [(ref.tok.decode([i]), round(p[i].item(), 4)) for i in p.topk(5).indices.tolist()])
    mary, john = ref.ids(" Mary")[0, 0], ref.ids(" John")[0, 0]
    print(f"Mary - John logit difference: {clean[0, mary] - clean[0, john]:.2f} (paper average: 3.56)")
    for mode in ("zero", "mean"):
        s = torch.tensor(sweep[mode])
        d_logit = (s[:, top] - clean[0, top]).numpy()
        d_logp = (s.log_softmax(-1)[:, top] - p[top].log()).numpy()
        d_diff = ((s[:, mary] - s[:, john]) - (clean[0, mary] - clean[0, john])).numpy()
        flips = int((np.sign(d_logit) != np.sign(d_logp)).sum())
        big = np.abs(d_logp) > 0.02
        print(f"\n== {mode} ablation, one head at a time")
        print(f"   logit and probability disagree in sign for {flips} of 144 heads; "
              f"{int(((np.sign(d_logit) != np.sign(d_logp)) & big).sum())} of the {int(big.sum())} "
              f"with >2% probability change. correlation {np.corrcoef(d_logit, d_logp)[0, 1]:.2f}")
        for name, d in (("top-word logit", d_logit), ("probability (relative %)", 100 * (np.exp(d_logp) - 1)),
                        ("Mary-John logit difference", d_diff)):
            o = np.argsort(d)
            f = lambda idx: ", ".join(f"{i // 12}.{i % 12}:{d[i]:+.2f}" for i in idx)
            print(f"   {name}\n      lowest  {f(o[:8])}\n      highest {f(o[::-1][:6])}")
        for name, heads in (("name movers 9.9 9.6 10.0", NAME_MOVERS), ("negative 10.7 11.10", NEGATIVE_NAME_MOVERS)):
            out, _ = ref.run(ids, mask_without(heads), means if mode == "mean" else None)
            q = out[0].softmax(-1)
            print(f"   {name} all off: P(Mary) {p[mary]:.3f} -> {q[mary]:.3f}, "
                  f"logit difference {clean[0, mary] - clean[0, john]:.2f} -> {out[0, mary] - out[0, john]:.2f}, "
                  f"top {ref.tok.decode([int(q.argmax())])!r}")


if __name__ == "__main__":
    main()
