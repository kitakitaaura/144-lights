// Loaded before the page paints, so a saved light theme doesn't flash dark first.
try {
  if (localStorage.getItem("theme") === "light") document.documentElement.dataset.theme = "light";
} catch { /* storage can be blocked. dark it is. */ }
