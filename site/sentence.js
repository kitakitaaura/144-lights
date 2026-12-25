// The sentence box and the lines drawn over it.

const SVG = "http://www.w3.org/2000/svg";
const box = document.querySelector(".sentence");
const stage = document.getElementById("stage");
const mirror = document.getElementById("mirror");
const svg = document.getElementById("lines");
export const input = document.getElementById("text");

let words = []; // one <span> per token group, matching tokenizer.spans()

function draw(tag, attributes, text) {
  const el = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) el.setAttribute(name, value);
  if (text) el.textContent = text;
  svg.append(el);
}

// Copy the text under the box, one span per word, so words can be measured.
export function layOut(text, spans) {
  mirror.replaceChildren();
  words = spans.map(({ start, end }) => {
    const piece = text.slice(start, end);
    const lead = piece.trim() ? piece.length - piece.trimStart().length : 0;
    const span = document.createElement("span");
    span.textContent = piece.slice(lead);
    mirror.append(piece.slice(0, lead), span);
    return span;
  });
  // The rest: trailing spaces, or everything while there are no tokens yet.
  // A last line break needs something after it to count as a line.
  mirror.append(text.slice(spans.at(-1)?.end ?? 0), /(^|\n)$/.test(text) ? "\u200b" : "");
  stage.classList.toggle("tall", stage.offsetHeight > innerHeight * 0.45);
}

// weights: how much of the head's attention lands on each word, adding up to 1.
export function drawLines(from, weights) {
  svg.replaceChildren();
  words.forEach((span, i) => span.classList.toggle("from", i === from));
  if (!weights || !words[from]) return;

  const origin = box.getBoundingClientRect();
  const place = (span) => {
    const rect = span.getClientRects()[0];
    return rect && { x: rect.left - origin.left + rect.width / 2, top: rect.top - origin.top, bottom: rect.bottom - origin.top };
  };
  const start = place(words[from]);
  if (!start) return;
  const order = weights.map((w, i) => [w, i]).filter(([w]) => w >= 0.03).sort((a, b) => b[0] - a[0]);
  const farthest = Math.max(1, ...order.map(([, i]) => Math.abs((place(words[i])?.x ?? start.x) - start.x)));
  const headroom = parseFloat(getComputedStyle(mirror).paddingTop) + 14;

  for (const [weight, i] of order) {
    const end = place(words[i]);
    if (!end) continue;
    const look = { "stroke-width": (1 + 6 * weight).toFixed(2), "stroke-opacity": (0.25 + 0.75 * weight).toFixed(2) };
    if (i === from) {
      draw("path", { ...look, "stroke-width": (1 + 3 * weight).toFixed(2), d: `M${start.x - 5} ${start.top} C${start.x - 18} ${start.top - 26} ${start.x + 18} ${start.top - 26} ${start.x + 5} ${start.top}` });
    } else {
      const lift = 14 + (headroom - 14) * Math.abs(start.x - end.x) / farthest;
      draw("path", { ...look, d: `M${start.x} ${start.top} C${start.x} ${start.top - lift} ${end.x} ${end.top - lift} ${end.x} ${end.top}` });
    }
  }

  // Percentages under the strongest words, skipping any that would collide.
  const placed = [];
  for (const [weight, i] of order.filter(([w]) => w >= 0.05).slice(0, 5)) {
    const at = place(words[i]);
    if (!at || placed.some((p) => Math.abs(p.x - at.x) < 34 && Math.abs(p.bottom - at.bottom) < 10)) continue;
    placed.push(at);
    draw("text", { x: at.x, y: at.bottom + 13 }, `${Math.round(100 * weight)}%`);
  }
}

// Which word holds the text cursor? Lets a click on a word choose where lines start.
export function wordAtCursor(spans) {
  const at = input.selectionStart;
  const i = spans.findIndex(({ end }) => at <= end);
  return i < 0 ? spans.length - 1 : i;
}
