# 144 lights

A web page that runs GPT-2 small in your browser, shows its next-word guesses, and lets you switch off any of its 144 attention heads to see what changes. There is no backend. What you type stays on your device.

**Try it: https://kitakitaaura.github.io/144-lights/** (the first visit downloads about 175 MB)

## Run it yourself

```bash
git clone https://github.com/kitakitaaura/144-lights
cd 144-lights
python3 tools/serve.py
```

The clone downloads about 150 MB, because the model file is included. The server needs only Python 3.

Open http://localhost:8144/site/. To publish it, upload the `site/` folder to any static host. `site/_headers` sets the headers in the format Cloudflare Pages and Netlify read. Without those headers the page still works, but the WASM fallback runs on one thread and is several times slower. GitHub Pages can't send them, so the live page has that limit. WebGPU isn't affected. No file is larger than 20 MiB, because some static hosts limit file size.

## How it works

- **The model.** Standard ONNX exports of GPT-2 don't offer per-head attention or a way to disable heads. Xenova, onnx-community and openai-community were checked on 2026-12-25, and all three output only logits and key/value caches. `tools/build_onnx.py` writes a custom graph from the original weights. It takes tokens, a 12 x 12 head mask and a zero/average setting. It returns the scores for the next word and every attention pattern.
- **Switching a head off.** The head's 64 output numbers are replaced just before the 12 heads are mixed together (`attn.c_proj`). They become zeros, or the head's average output over `tools/mean_sample.txt`, 24 short passages written for this project (499 tokens, leaving out the first token of each passage because GPT-2 treats it unusually).
- **Average is the default.** Zeros also remove the constant part of a head's output, which later layers may rely on. Wang et al. make the same argument. Their averages come from sentences built on the same templates, which keeps more of the sentence's grammar than ours does, so numbers won't match theirs exactly.
- **The board.** Each light is one run with one head off and the other 143 on. The runs go in batches of 12, one layer at a time. Clicks go ahead of the rest of the board, and results for old text are thrown away.
- **Light size.** Area and brightness follow the change in the top word's probability (the log of the ratio). Full size means half as likely, or twice. Filled means less likely and hollow means more likely.
- **Why not the raw logit.** The original plan used it. Switching a head off can shift every word's logit together, which changes no prediction. For the Mary and John sentence, logit and probability moved in opposite directions for 51 of 144 heads with zeros and 47 with averages. The raw logit change is still shown for each head.
- **Runtime.** onnxruntime-web 1.31.1 in a worker, WebGPU first. It makes two test runs while loading. If WebGPU is missing, fails to start or fails a test run, it uses WASM. Files are served by the page itself, checked against a SHA-256 hash and kept with the Cache API.

## Accuracy

Reference: the unmodified Hugging Face GPT-2 in float32, with hooks to replace head outputs (`tools/reference.py`).

| file | all heads on, 8 texts | heads off, 16 cases | board, largest error in log-probability change |
|---|---|---|---|
| float32 graph, browser | within 0.0004 logits | within 0.0004 logits | 0.0001 |
| shipped 8-bit file, browser | within 0.5 percentage points (0.52 logits) | within 1.3 points (0.87 logits) | 0.046 (zeros), 0.008 (average) |

Tolerances with all heads on:

- **float32 graph:** 0.001 logits.
- **Shipped file:** every probability within 2.5 percentage points, and the same top word. The first target was 1 point, and it was missed. The 8 test texts met it, but on 40 other prompts the worst error was 2.1 points (median 0.22, 95th percentile 0.81). The tolerance was raised after seeing that. The top word was right for all 48.

The 40 prompts were checked in Python, not in a browser. In the browser, the shipped file had the same top word in 24 of 24 cases (8 with all heads on, 16 with heads off) and the same top five in the same order in 19 of 24. So neighbouring words in the list can swap places. WebGPU and WASM give the same largest errors to three decimal places.

Plain 8-bit rounding was not good enough: up to 7.2 points off with heads switched off. After the last layer, GPT-2's hidden state has a few positions up to 480 times larger than the median, and they multiply rounding errors in the word table. The build stores the rounding loss for the 16 worst of 768 columns, which costs 1.6 MB.

## Compared with the paper

Wang et al., [Interpretability in the Wild](https://arxiv.org/abs/2211.00593) (2022), figure 2, lists 9.9, 9.6 and 10.0 as name mover heads and 10.7 and 11.10 as negative name movers. On "When Mary and John went to the store, John gave a drink to", in the original model:

| switched off | "Mary" with averages | "Mary" with zeros |
|---|---|---|
| nothing | 44.6% | 44.6% |
| 9.9 | 13% less likely | 8% less likely |
| 9.6 | 9% more likely | 9% more likely |
| 10.0 | 27% less likely | 28% less likely |
| all three | down to 24.3%, "them" now first | down to 25.2%, "them" now first |
| 10.7 | 71% more likely | 52% more likely |
| 11.10 | 66% more likely | 63% more likely |

Four of the five heads move "Mary" the way the paper's labels suggest. The exception is 9.6: the paper calls it a name mover, but switching it off alone made "Mary" slightly more likely here. The paper found that backup heads step in when name movers are removed, which could explain that and the small effect of 9.9, but this page doesn't test it. Switching off all three name movers together does lower "Mary" a lot. Two of the heads it lists as backups, 10.2 and 11.2, are among the strongest lights here. The methods differ: the paper averages a logit difference (Mary minus John) over many sentences and traces direct paths, while this page measures the whole effect on one sentence. The logit difference here is 2.01, against the paper's average of 3.56.

## The examples

36 sentences were searched for ones where one or two heads change the top word. `tools/check_examples.py` checks the three on the page, in average mode:

| sentence | off | original GPT-2 | shipped file |
|---|---|---|---|
| When Mary and John went to the store, John gave a drink to | 10.2 | Mary 44.6% to 28.6%, now "them" | Mary 44.1% to 28.2%, now "them" |
| Berlin is in Germany. Madrid is in | 0.3 | Spain 28.7% to 3.2%, now "Germany" | Spain 28.9% to 2.9%, now "Germany" |
| January, February, March, | 4.4 and 3.10 | April 91.2% to 10.5%, now "February" | April 91.2% to 10.0%, now "February" |

They were picked because they are dramatic. Most sentences and most heads change less.

## Measured

Apple M4, 16 GB, macOS 15.6.1, Chrome 159, on 2026-12-25. Mary and John sentence, 14 tokens.

| | WebGPU | WASM, 5 threads |
|---|---|---|
| first download | 175.5 MB | 161.6 MB |
| of which model | 145.2 MB | 145.2 MB |
| one prediction, median of 12 | 35 to 80 ms | about 210 ms |
| click to updated guesses | 130 ms (median of 7) | 320 ms (median of 5) |
| all 144 heads | 1.3 to 1.9 s | 8 to 11 s |

All timings are from a visible Chrome tab, with other programs open. The first guess after loading can be slower. WASM on one thread took 36 s for all 144 heads. While a large build was using the same processor, WASM on five threads took 55 s.

Sizes are uncompressed. A host that compresses `.wasm` files saves about 22 MB on WebGPU and 11 MB on WASM. In the other Chromium browser, a 60-token sentence took about 2.7 s for the board on WebGPU.

## Rebuild the model file

Needs Python 3.12 and the original weights (548 MB, from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2)).

```bash
uv venv --python 3.12 .venv
uv pip install -r tools/requirements.txt
uvx hf download openai-community/gpt2 model.safetensors config.json vocab.json merges.txt tokenizer.json
sh tools/get_ort.sh
.venv/bin/python tools/reference.py            # original outputs, head averages
.venv/bin/python tools/build_onnx.py fp32
.venv/bin/python tools/build_onnx.py q8
.venv/bin/python tools/check_python.py fp32 q8 # compare both with the original
.venv/bin/python tools/package_model.py        # split into site/model/
.venv/bin/python tools/check_examples.py
```

Then, with the server running, open these. Each prints a report:

- `/tests/parity.html?backend=webgpu&model=q8` (also `wasm`, and `model=fp32`)
- `/tests/fallback.html`

`/site/?backend=wasm` forces the fallback on the page itself.

## Limits

- It measures what changes when a head is off. That doesn't say what the head is for, and other heads can cover for a missing one.
- Attention lines show where a head looks, not why the model answered.
- The averages come from a small sample. A different sample would shift the numbers somewhat.
- The board always measures one head at a time with the others on. It doesn't update for heads you have already switched off.
- Changes of a percent or two are close to the error of the 8-bit file.
- Sentences are limited to 64 tokens. Spaces at the end are ignored, because GPT-2 stores the space as part of the next word.
- GPT-2 small is from 2019. It is often wrong and can repeat biases from its training text.
- The page needs roughly 175 MB of storage and more memory than that while loading. Older phones may fail to load it.
- Tested in Chrome 159 and one other Chromium browser on macOS. Not tested in Safari, Firefox or on a real phone. Phone layout was checked at 390 x 844 in an emulated window. The page turns off its transitions for people who ask for reduced motion, but that was checked only by reading the code.

## Similar tools

- [LLM Microscope](https://github.com/vincentwesley/llm-microscope) also runs GPT-2 small in the browser with head switches, attention views, a logit lens and share links. Its README doesn't mention a measured map of all 144 heads or average ablation.
- [Transformer Explainer](https://github.com/poloclub/transformer-explainer) shows how the numbers flow through GPT-2, step by step.

## Credits

GPT-2 weights by OpenAI, converted to 8-bit here (modified MIT licence, see `site/vendor/gpt2/LICENSE`). onnxruntime-web by Microsoft (MIT, see `site/vendor/ort/LICENSE`).
