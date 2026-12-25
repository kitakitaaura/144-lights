import { Model, maskWithout, softmax, topWords } from "../site/model.js";
import { Tokenizer } from "../site/tokenizer.js";

const params = new URLSearchParams(location.search);
const backend = params.get("backend") ?? "webgpu";
const which = params.get("model") ?? "q8";
const VOCAB = 50257;
const log = (line) => { document.getElementById("log").textContent += line + "\n"; };
const floats = async (url) => new Float32Array(await (await fetch(url)).arrayBuffer());
const maxDiff = (a, b) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);
const report = { backend, model: which };

try {
  const [spec, wantLogits, wantAttn, wantSweep, tokenCases] = await Promise.all([
    fetch("reference.json").then((r) => r.json()), floats("reference_logits.f32"),
    floats("reference_attn.f32"), floats("reference_sweep.f32"),
    fetch("tokenizer.json").then((r) => r.json())]);

  const model = new Model();
  let t = performance.now();
  const info = await model.ask("load", {
    backend, modelUrl: which === "fp32" ? new URL("../build/gpt2-heads-fp32.onnx", location).href : undefined });
  if (info.backend !== backend) throw new Error(`asked for ${backend}, got ${info.backend}`);
  report.threads = info.threads;
  report.loadMs = Math.round(performance.now() - t);

  const tok = new Tokenizer(info.vocab, info.merges);
  const wrong = tokenCases.filter((c) => JSON.stringify(tok.encode(c.text)) !== JSON.stringify(c.ids));
  const lossy = tokenCases.filter((c) => tok.decode(c.ids) !== c.text);
  report.tokenizer = `${tokenCases.length - wrong.length}/${tokenCases.length} encode, ${tokenCases.length - lossy.length}/${tokenCases.length} decode`;

  const groups = { on: { logit: 0, points: 0, n: 0 }, off: { logit: 0, points: 0, n: 0 } };
  let sameOrder = 0;
  let sameTop = 0;
  for (const [i, c] of spec.cases.entries()) {
    const { logits, ms } = await model.ask("run", { ids: c.ids, masks: maskWithout(c.off), useMean: c.mode === "mean" });
    report.firstGuessMs ??= ms;
    const want = wantLogits.subarray(i * VOCAB, (i + 1) * VOCAB);
    const g = groups[c.off.length ? "off" : "on"];
    const [p, q] = [softmax(logits), softmax(want)];
    g.logit = Math.max(g.logit, maxDiff(logits, want));
    g.points = Math.max(g.points, 100 * maxDiff(p, q));
    g.n++;
    sameOrder += topWords(p).join() === topWords(q).join();
    sameTop += topWords(p, 1)[0] === topWords(q, 1)[0];
  }
  report.allHeadsOn = groups.on;
  report.headsOff = groups.off;
  report.sameTop5 = `${sameOrder}/${spec.cases.length}`;
  report.sameTopWord = `${sameTop}/${spec.cases.length}`;

  const ids = spec.sweep_ids;
  const clean = await model.ask("run", { ids, masks: maskWithout([]), useMean: false, attention: true });
  report.attentionMaxDiff = maxDiff(clean.attentions, wantAttn);

  const logSum = (x) => { const m = x.reduce((a, b) => Math.max(a, b), -Infinity); return m + Math.log(x.reduce((s, v) => s + Math.exp(v - m), 0)); };
  const top = spec.top_id;
  const cleanLogit = clean.logits[top];
  const cleanLogP = cleanLogit - logSum(clean.logits);
  const refClean = wantLogits.subarray(0, VOCAB);
  for (const [m, mode] of ["zero", "mean"].entries()) {
    let effect = 0, effectLogP = 0;
    t = performance.now();
    for (let start = 0; start < 144; start += 16) {
      const masks = new Float32Array(16 * 144).fill(1);
      for (let r = 0; r < 16; r++) masks[r * 144 + start + r] = 0;
      const { logits } = await model.ask("run", { ids, masks, useMean: mode === "mean" });
      for (let r = 0; r < 16; r++) {
        const row = logits.subarray(r * VOCAB, (r + 1) * VOCAB);
        const wantLogit = wantSweep[m * 288 + start + r];
        const wantLogP = wantLogit - wantSweep[m * 288 + 144 + start + r];
        effect = Math.max(effect, Math.abs((row[top] - cleanLogit) - (wantLogit - refClean[top])));
        effectLogP = Math.max(effectLogP, Math.abs((row[top] - logSum(row) - cleanLogP) - (wantLogP - (refClean[top] - logSum(refClean)))));
      }
    }
    report[`grid_${mode}`] = { ms: Math.round(performance.now() - t), logitEffectMaxDiff: effect, logProbEffectMaxDiff: effectLogP };
  }

  const times = [];
  for (let i = 0; i < 12; i++) times.push((await model.ask("run", { ids, masks: maskWithout([[9, 9]]), useMean: false, attention: true })).ms);
  report.onePredictionMs = times.slice(2).sort((a, b) => a - b)[5];
  report.visible = document.visibilityState;
  report.done = true;
} catch (error) {
  report.error = error.stack ?? String(error);
}
window.report = report;
log(JSON.stringify(report, null, 1));
