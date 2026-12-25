import { maskWithout } from "../site/model.js";

const spec = await (await fetch("reference.json")).json();
window.report = {};
for (const name of ["no-gpu", "broken-gpu", "tight-gpu"]) {
  const worker = new Worker(`${name}-worker.js`, { type: "module" });
  const ask = (type, payload) => new Promise((resolve, reject) => {
    worker.onerror = (e) => reject(new Error(e.message));
    worker.onmessage = ({ data }) => {
      if (data.type === "result") resolve(data.result);
      if (data.type === "error") reject(new Error(data.message));
    };
    worker.postMessage({ type, id: 1, ...payload });
  });
  try {
    const info = await ask("load", { backend: "auto" });
    const { logits } = await ask("run", { ids: spec.sweep_ids, masks: maskWithout([]), useMean: true });
    const top = logits.reduce((best, x, i) => (x > logits[best] ? i : best), 0);
    window.report[name] = { backend: info.backend, note: info.note, topWordMatches: top === spec.top_id };
  } catch (error) {
    window.report[name] = { error: error.message };
  }
  worker.terminate();
}
window.report.done = true;
document.getElementById("log").textContent = JSON.stringify(window.report, null, 1);
