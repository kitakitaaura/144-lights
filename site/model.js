// Main-thread side of worker.js: promises in, promises out.

export class Model {
  constructor({ onProgress = () => {}, onStarting = () => {} } = {}) {
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.waiting = new Map();
    this.nextId = 1;
    this.worker.onmessage = ({ data }) => {
      if (data.type === "progress") return onProgress(data.done, data.total);
      if (data.type === "starting") return onStarting();
      const { resolve, reject } = this.waiting.get(data.id);
      this.waiting.delete(data.id);
      return data.type === "error" ? reject(new Error(data.message)) : resolve(data.result);
    };
    this.worker.onerror = (event) => {
      for (const { reject } of this.waiting.values()) reject(new Error(event.message || "the worker stopped"));
      this.waiting.clear();
    };
  }

  ask(type, payload = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      this.worker.postMessage({ type, id, ...payload });
    });
  }
}

export function maskWithout(heads) {
  const mask = new Float32Array(144).fill(1);
  for (const [layer, head] of heads) mask[layer * 12 + head] = 0;
  return mask;
}

export function softmax(logits) {
  let max = -Infinity;
  for (const x of logits) if (x > max) max = x;
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += out[i] = Math.exp(logits[i] - max);
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

export function topWords(probs, count = 5) {
  const best = [];
  for (let id = 0; id < probs.length; id++) {
    if (best.length === count && probs[id] <= probs[best[count - 1]]) continue;
    const at = best.findIndex((other) => probs[id] > probs[other]);
    best.splice(at < 0 ? best.length : at, 0, id);
    if (best.length > count) best.pop();
  }
  return best;
}
