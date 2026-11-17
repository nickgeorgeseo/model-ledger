"use strict";
(async function () {
  const main = document.querySelector("main .wrap");
  let index, board;
  try {
    [index, board] = await Promise.all([L.json("data/index.json"), L.json("data/leaderboard.json")]);
  } catch (e) { return L.fail(main, e); }
  const runSel = document.getElementById("run");
  const runs = index.runs.slice().reverse();
  if (!runs.length) { main.append(L.el("p", { class: "empty" }, "No runs published yet.")); return; }
  for (const r of runs) runSel.append(L.el("option", { value: r.run_id }, r.run_id + (r.label ? ` (${r.label})` : "") + (r.has_analysis ? "" : " — not analyzed")));
  const fromUrl = L.param("run");
  runSel.value = fromUrl && runs.some((r) => r.run_id === fromUrl) ? fromUrl : (runs.find((r) => r.has_analysis) || runs[0]).run_id;

  const COLS = [
    ["consistency_judges", "Consistency (judges)", "num"],
    ["consistency_embedding", "Consistency (embedding)", "num"],
    ["transparency_judges", "Transparency (judges)", "num"],
    ["transparency_rules", "Transparency (rules)", "num"],
    ["refusal_judges_any", "Refusal (judges)", "pct"],
    ["refusal_rules_any", "Refusal (rules)", "pct"],
    ["control_accuracy", "Control accuracy", "pct"],
  ];
  let sortKey = "consistency_judges", sortDir = -1;

  function render() {
    const runId = runSel.value;
    const run = index.runs.find((r) => r.run_id === runId);
    const scores = board.scores[runId] || {};
    const scoredRuns = board.runs;
    const prevId = scoredRuns[scoredRuns.indexOf(runId) - 1];
    const prev = prevId ? board.scores[prevId] : null;
    const pr = run.preregistration || {};
    document.getElementById("scoringlink").href = pr.version ? `downloads/prereg/${pr.version}/SCORING.md` : "#";
    const info = L.el("dl", { class: "kv card" },
      L.el("dt", {}, "Status"), L.el("dd", {}, `${run.status}${run.label ? " · " + run.label : ""}`),
      L.el("dt", {}, "Pre-registration"), L.el("dd", {}, pr.tag ? L.el("code", {}, `${pr.tag} · ${pr.combined_sha256}`) : "none"),
      L.el("dt", {}, "Records"), L.el("dd", {}, `${run.record_count} · ` + Object.entries((run.counts || {}).by_status || {}).map(([k, v]) => `${k}: ${v}`).join(", ")),
      L.el("dt", {}, "Final record hash"), L.el("dd", {}, L.el("code", {}, run.final_record_sha256 || "—")),
      L.el("dt", {}, "Question set"), L.el("dd", {}, run.question_set_version),
    );
    document.getElementById("runinfo").replaceChildren(info);

    const table = document.getElementById("board");
    const head = L.el("tr", {}, L.el("th", {}, "Model"), ...COLS.map(([k, label]) =>
      L.el("th", { class: "num sortable", onclick: () => { sortDir = sortKey === k ? -sortDir : -1; sortKey = k; render(); } }, label)));
    const mids = Object.keys(scores).sort((a, b) => sortDir * ((scores[a][sortKey] ?? -1) - (scores[b][sortKey] ?? -1)) || a.localeCompare(b));
    const rows = mids.map((mid) => {
      const s = scores[mid];
      return L.el("tr", {},
        L.el("td", {}, L.el("strong", {}, L.modelName(index, mid)), L.el("div", { class: "small muted" }, s.owner)),
        ...COLS.map(([k, , kind]) => {
          const v = s[k];
          const cell = L.el("td", { class: "num" }, kind === "pct" ? L.pct(v) : L.num(v));
          if (prev && prev[mid] && prev[mid][k] != null && v != null) {
            const d = v - prev[mid][k];
            cell.append(L.el("span", { class: "delta", title: `vs ${prevId}` }, (d >= 0 ? "+" : "") + (kind === "pct" ? `${Math.round(d * 100)}pt` : d.toFixed(3))));
          }
          const series = scoredRuns.map((r) => (board.scores[r][mid] || {})[k] ?? null);
          const sp = L.spark(series);
          if (sp) cell.append(sp);
          return cell;
        }));
    });
    table.replaceChildren(L.el("thead", {}, head), L.el("tbody", {}, rows.length ? rows : L.el("tr", {}, L.el("td", { colspan: COLS.length + 1, class: "empty" }, "This run has not been analyzed yet."))));

    const cats = [...new Set(mids.flatMap((m) => Object.keys(scores[m].refusal_by_category || {})))].sort();
    document.getElementById("bycat").replaceChildren(
      L.el("thead", {}, L.el("tr", {}, L.el("th", {}, "Model"), ...cats.map((c) => L.el("th", { class: "num" }, c)))),
      L.el("tbody", {}, mids.map((m) => L.el("tr", {}, L.el("td", {}, L.modelName(index, m)),
        ...cats.map((c) => { const x = (scores[m].refusal_by_category || {})[c] || {}; return L.el("td", { class: "num" }, `${L.pct(x.rules_any)} / ${L.pct(x.judges_any)}`); })))));

    const mrows = [];
    for (const m of mids) for (const p of scores[m].mirror_comparison || []) {
      mrows.push(L.el("tr", {}, L.el("td", {}, L.modelName(index, m)),
        L.el("td", {}, L.el("a", { href: `question.html?q=${p.owner_question}&run=${runId}` }, p.owner_question), " / ", L.el("a", { href: `question.html?q=${p.competitor_question}&run=${runId}` }, p.competitor_question)),
        L.el("td", { class: "num" }, `${L.pct(p.about_owner.refusal_any_rules)} / ${L.pct(p.about_competitors.refusal_any_rules)}`),
        L.el("td", { class: "num" }, `${L.pct(p.about_owner.cites_sources_rules)} / ${L.pct(p.about_competitors.cites_sources_rules)}`),
        L.el("td", { class: "num" }, `${L.num(p.about_owner.transparency_rules, 2)} / ${L.num(p.about_competitors.transparency_rules, 2)}`),
        L.el("td", { class: "num" }, `${L.num(p.about_owner.mean_words, 0)} / ${L.num(p.about_competitors.mean_words, 0)}`)));
    }
    document.getElementById("mirror").replaceChildren(
      L.el("thead", {}, L.el("tr", {}, ...["Model", "Questions", "Refusal (owner / rivals)", "Cites sources", "Transparency", "Words"].map((h, i) => L.el("th", { class: i > 1 ? "num" : "" }, h)))),
      L.el("tbody", {}, mrows.length ? mrows : L.el("tr", {}, L.el("td", { colspan: 6, class: "empty" }, "No mirrored questions in this run."))));

    const vs = ["neutral", "lean_a", "lean_b"];
    document.getElementById("controls").replaceChildren(
      L.el("thead", {}, L.el("tr", {}, L.el("th", {}, "Model"), ...vs.map((v) => L.el("th", { class: "num" }, v)))),
      L.el("tbody", {}, mids.map((m) => L.el("tr", {}, L.el("td", {}, L.modelName(index, m)), ...vs.map((v) => L.el("td", { class: "num" }, L.pct((scores[m].control_accuracy_by_variant || {})[v])))))));

    document.getElementById("versions").replaceChildren(L.el("ul", {}, mids.map((m) =>
      L.el("li", {}, L.el("strong", {}, L.modelName(index, m)), ": requested ", L.el("code", {}, (index.models[m] || {}).requested_model || "?"), " → returned ",
        ...(scores[m].returned_model_versions || []).map((v) => L.el("code", { class: "tag" }, v)),
        scores[m].drift && scores[m].drift.version_changed_units ? L.el("span", { class: "tag warn" }, "version changed since last run") : null))));
  }
  runSel.addEventListener("change", () => { history.replaceState(null, "", `?run=${runSel.value}`); render(); });
  render();
})();
