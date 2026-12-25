// Runs the model off the main thread. One request runs at a time.

const CACHE = "gpt2-head-switches-v1";
const base = new URL("./", import.meta.url);

let ort;
let session;
let queue = Promise.resolve();

const post = (message, transfer) => self.postMessage(message, transfer ?? []);

async function pickBackend(wanted) {
  if (wanted === "wasm") return "wasm";
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  return adapter ? "webgpu" : "wasm";
}

async function openCache() {
  try {
    return await caches.open(CACHE);
  } catch {
    return null; // Private windows can refuse storage. The page still works, uncached.
  }
}

// Cached copies are keyed by content hash, so a rebuilt model never mixes with an old one.
const keyFor = (file) => new URL(`${file.path}?sha256=${file.sha256}`, base).href;

async function sha256(bytes) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function getFile(file, cache, onBytes) {
  const saved = await cache?.match(keyFor(file));
  if (saved) {
    const bytes = new Uint8Array(await saved.arrayBuffer());
    if (bytes.length === file.bytes) {
      onBytes(bytes.length);
      return bytes;
    }
  }
  const response = await fetch(new URL(file.path, base));
  if (!response.ok) throw new Error(`${file.path}: HTTP ${response.status}`);
  const bytes = new Uint8Array(file.bytes);
  let at = 0;
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > bytes.length) throw new Error(`${file.path}: larger than expected`);
    bytes.set(value, at);
    at += value.length;
    onBytes(value.length);
  }
  if (at !== file.bytes || (await sha256(bytes)) !== file.sha256) {
    throw new Error(`${file.path}: the download was incomplete or damaged`);
  }
  await cache?.put(keyFor(file), new Response(bytes)).catch(() => {});
  return bytes;
}

const filesFor = (manifest, backend) =>
  [...manifest.tokenizer, ...manifest.runtime[backend], ...manifest.model];

function join(parts) {
  const whole = new Uint8Array(parts.reduce((sum, p) => sum + p.length, 0));
  let at = 0;
  for (const part of parts) {
    whole.set(part, at);
    at += part.length;
  }
  return whole;
}

async function readManifest() {
  const response = await fetch(new URL("model/manifest.json", base), { cache: "no-cache" });
  if (!response.ok) throw new Error(`model/manifest.json: HTTP ${response.status}`);
  return response.json();
}

// What would loading cost? Answered before anything large is fetched.
async function plan({ backend: wanted }) {
  const manifest = await readManifest();
  const backend = await pickBackend(wanted);
  const cache = await openCache();
  const files = filesFor(manifest, backend);
  let missing = 0;
  for (const file of files) if (!(await cache?.match(keyFor(file)))) missing += file.bytes;
  return { backend, bytes: files.reduce((sum, f) => sum + f.bytes, 0), missing, maxTokens: manifest.max_tokens };
}

async function startRuntime(backend, wasmBinary) {
  ort = await import(backend === "webgpu" ? "./vendor/ort/ort.webgpu.min.mjs" : "./vendor/ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("vendor/ort/", base).href;
  ort.env.wasm.wasmBinary = wasmBinary;
  if (backend === "wasm") {
    // Threads need the two headers in _headers. Without them, one thread still works.
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(8, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;
  }
}

async function load({ backend: wanted, modelUrl }) {
  const manifest = await readManifest();
  const cache = await openCache();
  let backend = await pickBackend(wanted);
  let note = "";

  const attempt = async () => {
    const files = filesFor(manifest, backend);
    const total = files.reduce((sum, f) => sum + f.bytes, 0);
    let done = 0;
    const onBytes = (n) => post({ type: "progress", done: (done += n), total });
    const [vocab, merges, ...parts] = await Promise.all(files.map((f) => getFile(f, cache, onBytes)));
    const wasm = join(parts.splice(0, manifest.runtime[backend].length));
    const model = modelUrl
      ? new Uint8Array(await (await fetch(modelUrl)).arrayBuffer()) // tests only
      : join(parts);
    post({ type: "starting" });
    await startRuntime(backend, wasm.buffer);
    session = await ort.InferenceSession.create(model, { executionProviders: [backend] });
    // Try both kinds of run now. Some WebGPU limits only show up on a real run, and
    // failing here means the fallback below can still take over. It also compiles the
    // shaders, so the first real guess isn't slow.
    const ids = [464, 3797, 3332, 319, 262, 2603, 13, 383];
    await run({ ids, masks: new Float32Array(144).fill(1), useMean: true, attention: true });
    await run({ ids, masks: new Float32Array(12 * 144).fill(1), useMean: true });
    const text = new TextDecoder();
    return { vocab: JSON.parse(text.decode(vocab)), merges: text.decode(merges) };
  };

  let words;
  try {
    words = await attempt();
  } catch (error) {
    if (backend !== "webgpu" || wanted === "webgpu") throw error;
    console.warn("webgpu failed, using wasm instead", error);
    note = "webgpu didn't start";
    backend = "wasm";
    words = await attempt();
  }
  return { ...words, backend, note, maxTokens: manifest.max_tokens, threads: backend === "wasm" ? ort.env.wasm.numThreads : 0 };
}

// masks: one 144-long row per run, 1 = head on, 0 = head off.
async function run({ ids, masks, useMean, attention }) {
  const rows = masks.length / 144;
  const tokens = new Int32Array(rows * ids.length);
  for (let r = 0; r < rows; r++) tokens.set(ids, r * ids.length);
  const started = performance.now();
  const out = await session.run(
    {
      input_ids: new ort.Tensor("int32", tokens, [rows, ids.length]),
      head_mask: new ort.Tensor("float32", masks, [rows, 12, 12]),
      use_mean: new ort.Tensor("float32", Float32Array.of(useMean ? 1 : 0), [1]),
    },
    attention ? ["logits", "attentions"] : ["logits"]);
  const result = { logits: out.logits.data.slice(), ms: performance.now() - started };
  if (attention) result.attentions = out.attentions.data.slice();
  for (const tensor of Object.values(out)) tensor.dispose();
  return result;
}

// Switch off each of one layer's 12 heads in turn, as one batch. Reports what
// happened to the top word, plus the new top word.
async function sweep({ ids, layer, useMean, top }) {
  const masks = new Float32Array(12 * 144).fill(1);
  for (let head = 0; head < 12; head++) masks[head * 144 + layer * 12 + head] = 0;
  const { logits, ms } = await run({ ids, masks, useMean });
  const vocab = logits.length / 12;
  const rows = [];
  for (let head = 0; head < 12; head++) {
    const row = logits.subarray(head * vocab, (head + 1) * vocab);
    let best = 0;
    for (let i = 1; i < vocab; i++) if (row[i] > row[best]) best = i;
    let sum = 0;
    for (let i = 0; i < vocab; i++) sum += Math.exp(row[i] - row[best]);
    rows.push({ logit: row[top], prob: Math.exp(row[top] - row[best]) / sum, now: best });
  }
  return { rows, ms };
}

const handlers = { plan, load, run, sweep };

self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      const result = await handlers[data.type](data);
      const transfer = [result.logits?.buffer, result.attentions?.buffer].filter(Boolean);
      post({ type: "result", id: data.id, result }, transfer);
    } catch (error) {
      post({ type: "error", id: data.id, message: error?.message ?? String(error) });
    }
  });
};
