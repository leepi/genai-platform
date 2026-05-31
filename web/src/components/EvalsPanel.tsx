import { useState } from "react";
import { api, EvalResult } from "../api";

export default function EvalsPanel() {
  const [k, setK] = useState(3);
  const [rerank, setRerank] = useState(true);
  const [out, setOut] = useState<EvalResult | null>(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    try { setOut(await api.evals({ k, rerank })); } finally { setBusy(false); }
  }

  return (
    <div className="grid2">
      <div className="panel">
        <div className="panel-head"><span>Eval run</span><span className="tag">/api/evals/run</span></div>
        <div className="panel-body">
          <label className="field">
            <span className="lab">Top-k retrieved <span className="val">{k}</span></span>
            <input type="range" min={1} max={5} value={k} onChange={(e) => setK(+e.target.value)} />
          </label>
          <label className="check"><input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} /> Apply rerank pass</label>
          <button className="btn" onClick={run} disabled={busy}>{busy ? <span className="spin" /> : "Run eval suite"}</button>
          <p className="intro" style={{ marginTop: 18, fontSize: 12.5 }}>
            Runs the golden RAG set. Retrieval metrics (<b>recall@k</b>, <b>precision@k</b>,
            <b> MRR</b>) are measured separately from generation (<b>answer coverage</b>).
            The gate is the kind of check you'd wire into CI.
          </p>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head"><span>Report</span>{out && <span className={`gate ${out.passed ? "pass" : "fail"}`}>{out.passed ? "PASS" : "FAIL"}</span>}</div>
        <div className="panel-body">
          {!out && <div className="empty">Run the suite to see metrics and a CI gate.</div>}
          {out && (
            <>
              <div className="metrics">
                <div className="metric"><div className="ml">recall@k</div><div className="mv amber">{out.recall_at_k}</div></div>
                <div className="metric"><div className="ml">precision@k</div><div className="mv">{out.precision_at_k}</div></div>
                <div className="metric"><div className="ml">mrr</div><div className="mv">{out.mrr}</div></div>
                <div className="metric"><div className="ml">coverage</div><div className="mv teal">{out.answer_coverage}</div></div>
              </div>
              <div className="subhead">Per-question</div>
              <table>
                <thead>
                  <tr><th>question</th><th>retrieved</th><th>recall</th><th>rr</th><th>cov</th></tr>
                </thead>
                <tbody>
                  {out.per_question.map((r, i) => (
                    <tr key={i}>
                      <td style={{ maxWidth: 230, whiteSpace: "normal", fontFamily: "var(--ui)" }}>{r.q}</td>
                      <td style={{ color: "var(--faint)" }}>{r.retrieved.join(", ")}</td>
                      <td><span className={r.recall >= 1 ? "ok" : "bad"}>{r.recall}</span></td>
                      <td>{r.rr}</td>
                      <td><span className={r.coverage >= 0.6 ? "ok" : "bad"}>{r.coverage}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
