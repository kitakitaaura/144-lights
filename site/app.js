import { EXAMPLES } from "./examples.js";
import { Model, maskWithout, softmax, topWords } from "./model.js";
import { drawLines, input, layOut, wordAtCursor } from "./sentence.js";
import { Tokenizer } from "./tokenizer.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const wanted = params.get("backend") ?? "auto"; // ?backend=wasm forces the fallback, for testing

const HEADS = 144;
const FULL = Math.log(2); // a light is full size at half as likely, or twice
const name = (i) => `${Math.floor(i / 12)}.${i % 12}`;
const index = ([layer, head]) => layer * 12 + head;
const megabytes = (bytes) => `${Math.round(bytes / 1e6)} MB`;
const percent = (p) => (p >= 0.0995 ? `${Math.round(100 * p)}%` : `${(100 * p).toFixed(1)}%`);

const state = {
  off: new Set(),
  useMean: true,
  ids: [],
  spans: [],
  from: 0,          // word the lines start from
  problem: "",      // why the current text can't run
  clean: null,      // result with every head on
  after: null,      // result with state.off switched off
  sweep: [],        // per head: { prob, logit, now }
  hover: null,      // head under the mouse
  chosen: null,     // head last focused, or switched off by a button
  looked: false,    // the "click a word" hint goes away once it's been used
};

let tokenizer;
let maxTokens = 64;
let backend = "";
let sweepStarted = 0;
let sweepTime = "";

const model = new Model({
  onProgress(done, total) {
    $("progress").value = done / total;
    $("loadNote").textContent = `${megabytes(done)} of ${megabytes(total)}`;
    // The board doubles as the progress bar: one light per 1/144 of the download.
    cells.forEach((cell, i) => cell.classList.toggle("loading", i < Math.floor((done / total) * HEADS)));
  },
  onStarting() {
    $("loadNote").textContent = "got it. starting the model…";
  },
});

/* ---------- words ---------- */

const visible = (text) => text.trim() || (text.includes("\n") ? "(new line)" : "(space)");
const word = (id) => visible(tokenizer.decode([id]));

// "31% less likely", from two probabilities.
function likelihood(before, after) {
  const ratio = after / before;
  if (ratio >= 2) return `${ratio.toFixed(1)} times as likely`;
  const change = Math.round(100 * (ratio - 1));
  if (change === 0) return "about as likely as before";
  return `${Math.abs(change)}% ${change < 0 ? "less" : "more"} likely`;
}

const listOff = () => [...state.off].sort((a, b) => a - b).map(name);

/* ---------- the board ---------- */

const cells = [];
for (let layer = 0; layer < 12; layer++) {
  if (layer === 0) {
    $("grid").append(tick("layer", "corner"), ...Array.from({ length: 12 }, (_, head) => tick(head)));
  }
  $("grid").append(tick(layer));
  for (let head = 0; head < 12; head++) {
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "cell";
    cell.tabIndex = cells.length ? -1 : 0;
    cell.dataset.head = cells.length;
    cell.append(document.createElement("i"));
    cells.push(cell);
    $("grid").append(cell);
  }
}

function tick(text, kind = "") {
  const el = document.createElement("span");
  el.className = `tick ${kind}`;
  el.setAttribute("aria-hidden", "true");
  el.textContent = kind ? "" : text;
  return el;
}

function activeHead() {
  if (state.hover !== null) return state.hover;
  if (state.chosen !== null) return state.chosen;
  return strongest();
}

// The unswitched head whose loss hurts the top word most.
function strongest() {
  if (!state.clean || state.sweep.length < HEADS) return null;
  let best = null;
  state.sweep.forEach(({ prob }, i) => {
    if (!state.off.has(i) && (best === null || prob < state.sweep[best].prob)) best = i;
  });
  return best;
}

function paintBoard() {
  const active = activeHead();
  for (const el of document.querySelectorAll(".topword")) {
    el.textContent = state.clean ? `“${word(state.clean.top)}”` : "the top word";
  }
  cells.forEach((cell, i) => {
    const off = state.off.has(i);
    const measured = state.sweep[i];
    cell.setAttribute("aria-pressed", off);
    cell.classList.toggle("here", i === active);
    let label = `head ${name(i)}${off ? ", switched off" : ""}`;
    let effect = 0;
    if (measured && state.clean) {
      effect = Math.log(measured.prob / state.clean.probs[state.clean.top]);
      label += `: off makes “${word(state.clean.top)}” ${likelihood(state.clean.probs[state.clean.top], measured.prob)}`;
    }
    cell.classList.toggle("down", Boolean(measured) && effect <= 0);
    cell.classList.toggle("up", Boolean(measured) && effect > 0);
    const size = Math.min(1, Math.abs(effect) / FULL);
    cell.style.setProperty("--e", size.toFixed(3));
    cell.style.setProperty("--s", Math.sqrt(size).toFixed(3));
    cell.setAttribute("aria-label", label);
  });
}

/* ---------- lines ---------- */

function paintLines() {
  const shown = state.off.size ? state.after ?? state.clean : state.clean;
  const head = activeHead();
  if (!shown || head === null) {
    drawLines(state.from, null);
    $("look").textContent = "";
    $("detail").textContent = "";
    return;
  }
  const count = state.ids.length;
  const row = head * count * count + state.spans[state.from].last * count;
  const weights = state.spans.map(({ first, last }) => {
    let sum = 0;
    for (let i = first; i <= last; i++) sum += shown.attentions[row + i];
    return sum;
  });
  drawLines(state.from, weights);

  const text = (i) => visible(input.value.slice(state.spans[i].start, state.spans[i].end));
  const best = weights.map((w, i) => [w, i]).sort((a, b) => b[0] - a[0]).slice(0, 3).filter(([w]) => w >= 0.05);
  $("look").textContent = `from “${text(state.from)}”, head ${name(head)} looks at `
    + (best.map(([w, i]) => `“${text(i)}” ${Math.round(100 * w)}%`).join(", ") || "everything a little")
    + (state.spans.length > 1 && !state.looked ? ". click a word to look from there." : ".");

  const measured = state.sweep[head];
  if (!measured) {
    $("detail").textContent = `head ${name(head)}: measuring…`;
    return;
  }
  const { top, probs, logits } = state.clean;
  const shift = measured.logit - logits[top];
  $("detail").textContent = `head ${name(head)}: switching only this off made “${word(top)}” `
    + `${likelihood(probs[top], measured.prob)} (${percent(probs[top])} to ${percent(measured.prob)}). `
    + (measured.now === top ? "" : `gpt-2 would say “${word(measured.now)}”. `)
    + `raw logit ${shift < 0 ? "−" : "+"}${Math.abs(shift).toFixed(2)}.`;
}

/* ---------- guesses ---------- */

function paintList(list, result, scale, known) {
  list.replaceChildren(...result.best.map((id) => {
    const item = document.createElement("li");
    const row = document.createElement("div");
    row.className = "row";
    const [left, right] = [document.createElement("span"), document.createElement("span")];
    left.textContent = word(id);
    right.textContent = percent(result.probs[id]);
    if (known && !known.includes(id)) {
      const tag = document.createElement("span");
      tag.className = "new";
      tag.textContent = " new";
      left.append(tag);
    }
    row.append(left, right);
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = `${(100 * result.probs[id]) / scale}%`;
    item.append(row, bar);
    return item;
  }));
}

function headline() {
  const { clean, after, off } = state;
  if (state.problem) return [state.problem];
  if (!clean) return [];
  const top = `“${word(clean.top)}”`;
  if (!off.size) return ["gpt-2's best guess is ", mark(top), `, at ${percent(clean.probs[clean.top])}.`];
  if (!after) return null; // keep the old line until the new one is measured
  const names = listOff();
  const what = names.length <= 3 ? names.join(" and ").replace(/ and (?=.* and )/, ", ") : `${names.length} heads`;
  const change = likelihood(clean.probs[clean.top], after.probs[clean.top]);
  const line = change.startsWith("about")
    ? [`switching off ${what} left `, mark(top), ` ${change}.`]
    : [`switching off ${what} made `, mark(top), ` ${change}.`];
  if (after.top !== clean.top) line.push(" now it says ", mark(`“${word(after.top)}”`), ".");
  return line;
}

function mark(text) {
  const el = document.createElement("mark");
  el.textContent = text;
  return el;
}

function paintGuesses() {
  const { clean, after, off } = state;
  const line = headline();
  if (line) $("headline").replaceChildren(...line);
  const showAfter = off.size > 0;
  $("nothingOff").hidden = showAfter || !clean;
  $("after").hidden = !showAfter;
  $("afterTitle").textContent = !showAfter ? "with some off"
    : off.size === 1 ? `${listOff()[0]} off` : `${off.size} heads off`;
  $("reset").disabled = !off.size;
  $("strongest").disabled = strongest() === null;
  if (!clean) {
    $("before").replaceChildren();
    $("after").replaceChildren();
    return;
  }
  const result = showAfter ? after : null;
  const scale = Math.max(clean.probs[clean.top], result ? result.probs[result.top] : 0);
  paintList($("before"), clean, scale);
  if (result) paintList($("after"), result, scale, clean.best);

  const heads = suggestion();
  $("suggest").hidden = !heads;
  if (heads) $("suggest").textContent = `switch off ${heads.map(name).join(" and ")}`;
}

// Our own examples come with heads worth trying. Anything else gets its strongest light.
function suggestion() {
  const example = EXAMPLES.find(({ text }) => text === input.value);
  if (example) return example.heads.map(index);
  const best = strongest();
  return best === null ? null : [best];
}

function paint() {
  paintBoard();
  paintLines();
  paintGuesses();
}

/* ---------- running the model ---------- */

// One request is in flight at a time. The next job is chosen when it returns, so a
// click always goes ahead of the rest of the grid, and work for old text is dropped.
let busy = false;
let version = 0; // bumped whenever the text or the ablation type changes

function nextJob() {
  if (!tokenizer || state.problem) return null;
  if (!state.clean) return measureClean;
  if (state.off.size && !state.after) return measureAfter;
  if (state.sweep.length < HEADS) return measureLayer;
  return null;
}

async function pump() {
  if (busy) return;
  busy = true;
  try {
    for (let job = nextJob(); job; job = nextJob()) await job();
  } catch (error) {
    state.problem = `that run failed: ${error.message}. reload to try again.`;
    paint();
  } finally {
    busy = false;
  }
}

async function measure(off) {
  const result = await model.ask("run", {
    ids: state.ids, masks: maskWithout([...off].map((i) => [Math.floor(i / 12), i % 12])),
    useMean: state.useMean, attention: true });
  const probs = softmax(result.logits);
  const best = topWords(probs);
  return { ...result, probs, best, top: best[0] };
}

async function measureClean() {
  const mine = version;
  const result = await measure([]);
  if (mine !== version) return;
  state.clean = result;
  sweepStarted = performance.now();
  timing(result.ms, "measuring every head…");
  paint();
}

async function measureAfter() {
  const mine = version;
  const off = listOff().join();
  const result = await measure(state.off);
  if (mine !== version || off !== listOff().join()) return;
  state.after = result;
  timing(result.ms, sweepTime);
  paint();
}

function timing(ms, rest) {
  sweepTime = rest;
  $("status").textContent = `last guess took ${Math.round(ms)} ms on ${backend}. ${rest}`;
}

async function measureLayer() {
  const mine = version;
  const { rows } = await model.ask("sweep", {
    ids: state.ids, layer: state.sweep.length / 12, useMean: state.useMean, top: state.clean.top });
  if (mine !== version) return;
  state.sweep.push(...rows);
  if (state.sweep.length === HEADS) {
    const seconds = ((performance.now() - sweepStarted) / 1000).toFixed(1);
    timing((state.after ?? state.clean).ms, `measuring all 144 heads took ${seconds} s.`);
    paint();
  } else {
    paintBoard();
    paintLines();
  }
}

function forget({ keepClean = false } = {}) {
  version++;
  if (!keepClean) state.clean = null;
  state.after = null;
  state.sweep = [];
}

function readText() {
  forget();
  const typed = input.value;
  // GPT-2 stores the space as part of the next word, so " Mary" is one token. A
  // space left at the end leaves no normal word to follow, and it guesses "____".
  const text = typed.replace(/ +$/, "");
  state.ids = tokenizer ? tokenizer.encode(text) : [];
  state.problem = !tokenizer ? ""
    : !state.ids.length ? "type something first."
    : state.ids.length > maxTokens ? `that's ${state.ids.length} tokens. the limit here is ${maxTokens}, so trim it a bit.`
    : "";
  state.spans = state.problem || !tokenizer ? [] : tokenizer.spans(text, state.ids);
  state.from = Math.max(0, state.spans.length - 1);
  layOut(typed, state.spans);
  paint();
  pump();
}

/* ---------- links ---------- */

function saveLink() {
  const hash = new URLSearchParams({ text: input.value });
  if (state.off.size) hash.set("off", listOff().join(","));
  if (!state.useMean) hash.set("swap", "zero");
  history.replaceState(null, "", `#${hash}`);
}

function openLink() {
  const hash = new URLSearchParams(location.hash.slice(1));
  input.value = hash.get("text") ?? EXAMPLES[0].text;
  state.useMean = hash.get("swap") !== "zero";
  document.querySelector(`[name=swap][value=${state.useMean ? "mean" : "zero"}]`).checked = true;
  state.off = new Set((hash.get("off") ?? "").split(",")
    .map((s) => /^(\d|1[01])\.(\d|1[01])$/.exec(s)).filter(Boolean)
    .map(([, layer, head]) => index([+layer, +head])));
  readText();
}

/* ---------- controls ---------- */

function setOff(heads) {
  state.off = new Set(heads);
  state.after = null;
  saveLink();
  paint();
  pump();
}

function toggle(i) {
  const off = new Set(state.off);
  if (!off.delete(i)) off.add(i);
  setOff(off);
}

function point(kind, i) {
  state[kind] = i;
  paintLines();
  const active = activeHead();
  cells.forEach((cell, j) => cell.classList.toggle("here", j === active));
}

const headOf = (event) => {
  const cell = event.target.closest(".cell");
  return cell ? Number(cell.dataset.head) : null;
};

$("grid").addEventListener("click", (event) => {
  const i = headOf(event);
  if (i === null) return;
  state.chosen = i; // Safari doesn't focus a tapped button, so don't rely on focus
  toggle(i);
});
$("grid").addEventListener("pointerover", (event) => {
  if (event.pointerType === "mouse" && headOf(event) !== null) point("hover", headOf(event));
});
$("grid").addEventListener("pointerleave", () => point("hover", null));
$("grid").addEventListener("focusin", (event) => {
  const i = headOf(event);
  if (i === null) return;
  cells.forEach((cell, j) => { cell.tabIndex = i === j ? 0 : -1; });
  point("chosen", i);
});
$("grid").addEventListener("keydown", (event) => {
  const i = headOf(event);
  if (i === null) return;
  const [layer, head] = [Math.floor(i / 12), i % 12];
  const to = {
    ArrowLeft: [layer, Math.max(0, head - 1)], ArrowRight: [layer, Math.min(11, head + 1)],
    ArrowUp: [Math.max(0, layer - 1), head], ArrowDown: [Math.min(11, layer + 1), head],
    Home: [layer, 0], End: [layer, 11],
  }[event.key];
  if (!to) return;
  event.preventDefault();
  state.hover = null; // a mouse left resting on the board shouldn't win over the keyboard
  cells[index(to)].focus();
});

let typing;
input.addEventListener("input", () => {
  layOut(input.value, []);
  drawLines(0, null);
  clearTimeout(typing);
  typing = setTimeout(() => {
    state.chosen = null;
    saveLink();
    readText();
  }, 150);
});
function lookFromCursor() {
  if (!state.clean) return;
  state.from = wordAtCursor(state.spans);
  state.looked = true;
  paintLines();
}
input.addEventListener("click", lookFromCursor);
input.addEventListener("keyup", (event) => {
  if (/^(Arrow|Home|End)/.test(event.key)) lookFromCursor();
});

for (const example of EXAMPLES) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = example.name;
  button.addEventListener("click", () => {
    input.value = example.text;
    state.off = new Set();
    state.chosen = null;
    saveLink();
    readText();
  });
  $("examples").append(button);
}

document.querySelectorAll("[name=swap]").forEach((radio) => radio.addEventListener("change", () => {
  state.useMean = radio.value === "mean";
  forget({ keepClean: true }); // with every head on, the swap makes no difference
  sweepStarted = performance.now();
  saveLink();
  paint();
  pump();
}));

$("suggest").addEventListener("click", () => {
  const heads = suggestion();
  state.chosen = heads[0];
  setOff(heads);
  $("reset").focus({ preventScroll: true }); // the pressed button is gone now
});
$("strongest").addEventListener("click", () => {
  state.chosen = strongest();
  setOff([...state.off, state.chosen]);
});
$("reset").addEventListener("click", () => setOff([]));
$("copy").addEventListener("click", async () => {
  saveLink();
  try {
    await navigator.clipboard.writeText(location.href);
    $("copy").textContent = "copied";
  } catch {
    $("copy").textContent = "copy it from the address bar";
  }
  setTimeout(() => { $("copy").textContent = "copy link"; }, 2500);
});

const themeName = () => (document.documentElement.dataset.theme === "light" ? "light" : "dark");
function paintTheme() {
  const other = themeName() === "light" ? "dark" : "light";
  $("theme").textContent = other;
  $("theme").setAttribute("aria-label", `switch to the ${other} theme`);
}
$("theme").addEventListener("click", () => {
  const next = themeName() === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch { /* not saved, still applied */ }
  paintTheme();
});

addEventListener("hashchange", openLink);
new ResizeObserver(() => {
  layOut(input.value, state.spans);
  paintLines();
}).observe(document.querySelector(".bench"));

/* ---------- start ---------- */

async function load() {
  $("load").hidden = true;
  $("progress").hidden = false;
  try {
    const info = await model.ask("load", { backend: wanted });
    tokenizer = new Tokenizer(info.vocab, info.merges);
    maxTokens = info.maxTokens;
    backend = info.backend + (info.threads ? ` (${info.threads} thread${info.threads === 1 ? "" : "s"})` : "") + (info.note ? `, because ${info.note}` : "");
    cells.forEach((cell) => cell.classList.remove("loading"));
    $("loader").hidden = true;
    document.body.classList.add("ready");
    readText();
  } catch (error) {
    cells.forEach((cell) => cell.classList.remove("loading"));
    $("loadNote").textContent = `couldn't load the model: ${error.message}`;
    $("load").textContent = "try again";
    $("load").hidden = false;
    $("progress").hidden = true;
  }
}

paintTheme();
openLink();
$("load").addEventListener("click", load);
try {
  const plan = await model.ask("plan", { backend: wanted });
  $("load").disabled = false;
  $("load").textContent = `wake it up (${megabytes(plan.missing)} download)`;
  $("loadNote").textContent = `your browser keeps it for next time.${plan.backend === "wasm" ? " no webgpu here, so it runs on your processor, which is slower." : ""}`;
  if (plan.missing === 0) load();
} catch (error) {
  $("load").textContent = "can't load";
  $("loadNote").textContent = error.message;
}
