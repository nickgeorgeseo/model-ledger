// Shared helpers. No dependencies. All model output is inserted with textContent, never innerHTML.
"use strict";

const L = {
  async json(path) {
    const r = await fetch(path, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    return r.json();
  },
  async text(path) {
    const r = await fetch(path, { cache: "no-cache" });
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    return r.text();
  },
  el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) {
      if (c === null || c === undefined || c === false) continue;
      e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return e;
  },
  num(x, digits = 3) { return x === null || x === undefined ? "—" : Number(x).toFixed(digits); },
  pct(x) { return x === null || x === undefined ? "—" : `${Math.round(x * 100)}%`; },
  param(name) { return new URLSearchParams(location.search).get(name); },
  modelName(index, id) { const m = index.models[id]; return (m && m.display_name) || id; },
  spark(values) {
    const pts = values.map((v, i) => [i, v]).filter(([, v]) => v !== null && v !== undefined);
    if (pts.length < 2) return null;
    const w = 54, h = 16, xs = values.length - 1 || 1;
    const lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]));
    const span = hi - lo || 1;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "spark"); svg.setAttribute("width", w); svg.setAttribute("height", h);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("aria-hidden", "true");
    const pl = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    pl.setAttribute("points", pts.map(([i, v]) => `${(i / xs) * (w - 2) + 1},${h - 1 - ((v - lo) / span) * (h - 2)}`).join(" "));
    svg.append(pl);
    return svg;
  },
  // Word-level diff (LCS). Returns [[op, text], ...] with op in "=", "+", "-".
  diff(a, b) {
    // Tokens are words with their trailing whitespace, so spaces alone never count as "unchanged".
    const tok = (s) => (s || "").match(/\S+\s*|\s+/g) || [];
    const A = tok(a), B = tok(b);
    const n = A.length, m = B.length;
    if (n * m > 4e6) return [["-", a || ""], ["+", b || ""]];
    const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
      dp[i][j] = A[i] === B[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    const out = []; let i = 0, j = 0;
    const push = (op, t) => { if (out.length && out[out.length - 1][0] === op) out[out.length - 1][1] += t; else out.push([op, t]); };
    while (i < n && j < m) {
      if (A[i] === B[j]) { push("=", A[i]); i++; j++; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) { push("-", A[i]); i++; }
      else { push("+", B[j]); j++; }
    }
    while (i < n) push("-", A[i++]);
    while (j < m) push("+", B[j++]);
    return out;
  },
  async sha256Hex(str) {
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
    return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
  },
  fail(container, err) {
    container.replaceChildren(L.el("p", { class: "empty" }, `Could not load data: ${err.message}. If you opened this file directly, serve the folder instead (python -m http.server).`));
  },
};
