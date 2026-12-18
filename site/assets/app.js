(() => {
  "use strict";

  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "-" : Number(v).toFixed(digits));
  const pct = (v) => (v === null || v === undefined ? "-" : (Number(v) * 100).toFixed(1) + "%");

  function providerRow(provider, model) {
    const isMock = !provider || provider === "mock";
    const badge = isMock
      ? '<span class="badge mock">mock（動作確認用）</span>'
      : `<span class="badge real">${esc(provider)}${model ? " · " + esc(model) : ""}</span>`;
    return `<div class="provider-row"><span>provider</span>${badge}</div>`;
  }

  function renderPrompt(data) {
    const el = document.getElementById("prompt-results");
    if (!data) {
      el.innerHTML = '<p class="muted">レポートがありません。<code>python -m evallab.cli prompt-eval</code> を実行してください。</p>';
      return;
    }
    const criteria = data.criteria || [];
    const rows = Object.entries(data.variants || {}).map(([id, v]) => {
      const cells = criteria.map((c) => `<td class="num">${fmt(v.per_criterion?.[c])}</td>`).join("");
      const ci = v.overall_ci95 || [];
      return `<tr><td><b>${esc(id)}</b><br><span class="muted small">${esc(v.description || "")}</span></td>${cells}<td class="num"><b>${fmt(v.overall_mean)}</b><br><span class="muted small">[${fmt(ci[0])}, ${fmt(ci[1])}]</span></td></tr>`;
    }).join("");
    const pw = data.pairwise || {};
    el.innerHTML = `
      ${providerRow(data.provider, data.model)}
      <p class="muted small">タスク ${esc(data.n_tasks)} 件 / 評価軸 ${criteria.length} 項目（1〜5点）</p>
      <div style="overflow-x:auto">
      <table>
        <thead><tr><th>プロンプト変種</th>${criteria.map((c) => `<th class="num">${esc(c)}</th>`).join("")}<th class="num">総合平均<br>[95% CI]</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      </div>
      <div class="kpis">
        <div class="kpi"><b>${pct(pw.improved_win_rate)}</b><span>改良版の勝率（pairwise）</span></div>
        <div class="kpi"><b>${pct(pw.position_consistency)}</b><span>位置入れ替えでの結論一致率</span></div>
        <div class="kpi"><b>${esc(pw.n ?? "-")}</b><span>pairwise 対象件数</span></div>
      </div>
      <p class="table-note">改良版 <code>${esc(pw.improved || "")}</code> とベースライン <code>${esc(pw.baseline || "")}</code> を A/B 両順で判定。</p>`;
  }

  function renderLegal(data) {
    const el = document.getElementById("legal-results");
    if (!data) {
      el.innerHTML = '<p class="muted">レポートがありません。<code>python -m evallab.cli legal-eval</code> を実行してください。</p>';
      return;
    }
    const k = data.k ?? 5;
    const modes = Object.entries(data.retrieval || {}).map(([mode, r]) => {
      const best = Math.max(...Object.values(data.retrieval || {}).map((x) => x["recall@k"] || 0));
      const isBest = (r["recall@k"] || 0) === best;
      return `<tr><td><b>${esc(mode)}</b>${isBest ? ' <span class="badge real">best</span>' : ""}</td><td class="num">${fmt(r["recall@k"], 3)}</td><td class="num">${fmt(r.mrr, 3)}</td><td class="num">${fmt(r["ndcg@k"], 3)}</td><td class="num">${fmt(r.zero_hit_rate, 3)}</td></tr>`;
    }).join("");
    const a = data.answers || {};
    el.innerHTML = `
      ${providerRow(data.provider, data.model)}
      <p class="muted small">評価クエリ ${esc(data.n_queries)} 件 / k=${esc(k)}（架空のサンプル条文コーパス）</p>
      <div style="overflow-x:auto">
      <table>
        <thead><tr><th>検索方式</th><th class="num">Recall@${esc(k)}</th><th class="num">MRR</th><th class="num">nDCG@${esc(k)}</th><th class="num">ゼロヒット率</th></tr></thead>
        <tbody>${modes}</tbody>
      </table>
      </div>
      <div class="kpis">
        <div class="kpi"><b>${pct(a.citation_valid_rate)}</b><span>引用の妥当率（citation_valid）</span></div>
        <div class="kpi"><b>${pct(a.expected_citation_hit_rate)}</b><span>正解条文の引用ヒット率</span></div>
        <div class="kpi"><b>${fmt(a["retrieval_recall@k"], 3)}</b><span>回答時の検索 Recall@${esc(k)}</span></div>
      </div>
      <p class="table-note">bm25 = SQLite FTS5 trigram、vector = 文字bigram TF-IDF、hybrid = RRF融合。検索指標は索引のみで決まります。</p>`;
  }

  async function main() {
    let payload = null;
    try {
      const res = await fetch("data/results.json", { cache: "no-store" });
      if (res.ok) payload = await res.json();
    } catch (_) {
      payload = null;
    }
    const banner = document.getElementById("provider-banner");
    if (payload) {
      renderPrompt(payload.prompt_eval);
      renderLegal(payload.legal_eval);
      const providers = [payload.prompt_eval?.provider, payload.legal_eval?.provider].filter(Boolean);
      if (providers.some((p) => p === "mock")) {
        banner.hidden = false;
        banner.className = "banner";
        banner.innerHTML = "<b>表示中の数値には provider=mock（決定的なダミー応答）が含まれます。</b> パイプラインの動作確認用であり、実測値ではありません。ローカルの実モデルで <code>python -m evallab.cli all --provider ollama --model &lt;model&gt;</code> を実行し、このページを再生成すると実測値に切り替わります。法務検索の指標（Recall等）はモックに依存しません。";
      } else {
        banner.hidden = false;
        banner.className = "banner info";
        banner.innerHTML = "<b>provider: " + esc(providers.join(", ")) + "</b> — ローカルの実モデルによる実行結果です。";
      }
      const gen = document.getElementById("generated-at");
      if (gen) gen.textContent = "results generated at: " + (payload.generated_at || "-");
    } else {
      renderPrompt(null);
      renderLegal(null);
      const gen = document.getElementById("generated-at");
      if (gen) gen.textContent = "data/results.json を読み込めませんでした。HTTPサーバ経由で開くか、python -m evallab.cli all を実行してください。";
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main);
  else main();
})();
