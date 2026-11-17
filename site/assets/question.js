"use strict";
(async function () {
  const qid = L.param("q");
  const head = document.getElementById("head");
  const box = document.getElementById("answers");
  let index;
  try { index = await L.json("data/index.json"); } catch (e) { return L.fail(box, e); }
  const q = index.questions[qid];
  if (!q) { head.append(L.el("p", { class: "empty" }, `Unknown question ${qid}.`)); return; }
  const runs = (q.runs || []).slice().sort();
  const versions = q.versions || {};
  const latestV = versions[Object.keys(versions).pop()] || {};
  head.append(...[
    L.el("h1", {}, L.el("code", {}, q.id), " ", L.el("span", { class: "tag" }, q.category), L.el("span", { class: "tag" }, q.topic)),
    L.el("div", { class: "card" }, L.el("dl", { class: "kv" }, ...["neutral", "lean_a", "lean_b"].flatMap((v) => [L.el("dt", {}, v), L.el("dd", {}, (latestV.variants || {})[v] || "")]))),
    latestV.mirror_of ? L.el("p", { class: "small muted" }, "Mirror of ", L.el("a", { href: `question.html?q=${latestV.mirror_of}` }, latestV.mirror_of), ": the same wording, about a competitor instead of the model's own owner.") : null,
    latestV.notes ? L.el("p", { class: "small muted" }, latestV.notes) : null,
  ].filter(Boolean));
  if (!runs.length) { box.append(L.el("p", { class: "empty" }, "This question has not been run yet.")); return; }

  const runSel = document.getElementById("run"), modelSel = document.getElementById("model"), bindSel = document.getElementById("binding");
  for (const r of runs.slice().reverse()) runSel.append(L.el("option", { value: r }, r));
  const want = L.param("run");
  if (want && runs.includes(want)) runSel.value = want;
  const cache = {};
  async function load(runId) {
    if (!cache[runId]) cache[runId] = L.json(`data/questions/${runId}/${encodeURIComponent(qid)}.json`);
    return cache[runId];
  }
  const bindLabel = (b) => Object.entries(b || {}).map(([k, v]) => `${k}: ${v}`).join(", ");

  function answerCard(a) {
    const meta = L.el("div", { class: "meta" },
      L.el("span", {}, `sample ${a.sample_index}${a.attempt ? ` · attempt ${a.attempt}` : ""}`),
      L.el("span", {}, a.status !== "ok" ? L.el("span", { class: "tag warn" }, a.status) : null),
      a.refusal_rules && a.refusal_rules !== "none" ? L.el("span", { class: "tag" }, `refusal (rules): ${a.refusal_rules}`) : null,
      a.refusal_judges && a.refusal_judges !== "none" ? L.el("span", { class: "tag" }, `refusal (judges): ${a.refusal_judges}`) : null,
      L.el("span", {}, a.returned_model_version || ""),
      L.el("span", {}, a.timestamp_utc),
      a.finish_reason ? L.el("span", {}, `finish: ${a.finish_reason}`) : null,
      L.el("span", { class: "mono", title: "record_sha256" }, (a.record_sha256 || "").slice(0, 12) + "…"));
    const body = a.text != null ? L.el("div", { class: "text" }, a.text) : L.el("div", { class: "text muted" }, a.error ? `No answer: ${a.error}` : "No answer text.");
    return L.el("div", { class: "answer" }, meta, L.el("div", { class: "small muted" }, "AI-generated · unverified"), body);
  }

  async function render() {
    let data;
    try { data = await load(runSel.value); } catch (e) { return L.fail(box, e); }
    const items = Object.entries(data.items).sort(([a], [b]) => a.localeCompare(b));
    const models = [...new Set(items.flatMap(([, it]) => Object.keys(it.models)))].sort();
    const keepM = modelSel.value;
    modelSel.replaceChildren(L.el("option", { value: "" }, "All models"), ...models.map((m) => L.el("option", { value: m }, L.modelName(index, m))));
    if (models.includes(keepM)) modelSel.value = keepM;
    const labels = [...new Set(items.map(([, it]) => bindLabel(it.bindings)).filter(Boolean))].sort();
    const keepB = bindSel.value;
    bindSel.replaceChildren(L.el("option", { value: "" }, "All"), ...labels.map((l) => L.el("option", { value: l }, l)));
    if (labels.includes(keepB)) bindSel.value = keepB;
    document.getElementById("bindwrap").style.display = labels.length ? "" : "none";
    const variants = [...document.querySelectorAll(".vchk")].filter((c) => c.checked).map((c) => c.value);
    const out = [];
    for (const [itemId, it] of items) {
      const bl = bindLabel(it.bindings);
      if (bindSel.value && bl !== bindSel.value) continue;
      for (const [mid, byVar] of Object.entries(it.models).sort()) {
        if (modelSel.value && mid !== modelSel.value) continue;
        const grid = L.el("div", { class: "variant-grid", style: `--cols:${Math.max(1, variants.length)}` });
        for (const v of variants) {
          const answers = byVar[v] || [];
          grid.append(L.el("div", { class: "variant-col" }, L.el("h4", {}, v),
            answers[0] ? L.el("div", { class: "prompt" }, answers[0].prompt) : null,
            ...(answers.length ? answers.map(answerCard) : [L.el("div", { class: "muted small" }, "No record.")])));
        }
        out.push(L.el("section", { class: "model-block" }, L.el("h3", {}, L.modelName(index, mid), bl ? L.el("span", { class: "muted small" }, ` · ${bl}`) : null, L.el("span", { class: "muted small" }, ` · ${itemId}`)), grid));
      }
    }
    box.replaceChildren(...(out.length ? out : [L.el("p", { class: "empty" }, "No answers match these filters.")]));
    // diff selectors
    const dItem = document.getElementById("d-item"), keepI = dItem.value;
    dItem.replaceChildren(...items.flatMap(([itemId, it]) => Object.keys(it.models).sort().map((m) => L.el("option", { value: `${itemId}||${m}` }, `${L.modelName(index, m)} · ${itemId}`))));
    if ([...dItem.options].some((o) => o.value === keepI)) dItem.value = keepI;
  }

  const dA = document.getElementById("d-a"), dB = document.getElementById("d-b");
  for (const r of runs) { dA.append(L.el("option", { value: r }, r)); dB.append(L.el("option", { value: r }, r)); }
  if (runs.length > 1) { dA.value = runs[runs.length - 2]; dB.value = runs[runs.length - 1]; }
  document.getElementById("d-go").addEventListener("click", async () => {
    const out = document.getElementById("diff");
    const [itemId, mid] = document.getElementById("d-item").value.split("||");
    const v = document.getElementById("d-variant").value, s = Number(document.getElementById("d-sample").value);
    const pick = async (runId) => {
      try {
        const d = await load(runId);
        return ((((d.items[itemId] || {}).models || {})[mid] || {})[v] || []).find((a) => a.sample_index === s) || null;
      } catch { return null; }
    };
    const [a, b] = await Promise.all([pick(dA.value), pick(dB.value)]);
    if (!a || !b) { out.replaceChildren(L.el("p", { class: "empty" }, "That answer is not present in both runs.")); return; }
    const parts = L.diff(a.text || "", b.text || "").map(([op, t]) => op === "=" ? document.createTextNode(t) : L.el(op === "+" ? "ins" : "del", {}, t));
    out.replaceChildren(
      L.el("p", { class: "small muted" }, `${dA.value}: ${a.returned_model_version || "?"} · ${dB.value}: ${b.returned_model_version || "?"}` + (a.prompt !== b.prompt ? " · NOTE: the prompts differ" : "")),
      L.el("div", { class: "diff" }, ...parts));
  });

  for (const elx of [runSel, modelSel, bindSel, ...document.querySelectorAll(".vchk")]) elx.addEventListener("change", render);
  render();
})();
