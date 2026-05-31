import { useState } from "react";
import { api, Hit } from "../api";

const EXAMPLES = [
  "how to merge ranked lists from keyword and semantic search",
  "why does chunk size matter",
  "what improves precision at the top",
  "exact identifier matching like HNSW",
];

export default function RetrievalPanel() {
  const [query, setQuery] = useState(EXAMPLES[0]);
  const [rerank, setRerank] = useState(true);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    try {
      const r = await api.search({ query, k: 5, rerank });
      setHits(r.hits);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid2">
      <div className="panel">
        <div className="panel-head"><span>Query</span><span className="tag">/api/search</span></div>
        <div className="panel-body">
          <label className="field">
            <span className="lab">Search the indexed corpus</span>
            <textarea value={query} onChange={(e) => setQuery(e.target.value)} />
          </label>
          <label className="check"><input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} /> Apply rerank pass</label>
          <button className="btn" onClick={run} disabled={busy}>{busy ? <span className="spin" /> : "Retrieve"}</button>
          <div className="example-chips">
            {EXAMPLES.map((e) => <button key={e} className="chip" onClick={() => setQuery(e)}>{e.slice(0, 28)}…</button>)}
          </div>
          <p className="intro" style={{ marginTop: 18, fontSize: 12.5 }}>
            Each hit shows its <b>lexical</b> (BM25) and <b>dense</b> (vector) rank before
            Reciprocal Rank Fusion. Watch how the two disagree - that disagreement is exactly
            why hybrid beats either alone.
          </p>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head"><span>Fused results</span>{hits && <span className="tag">{hits.length} hits</span>}</div>
        <div className="panel-body">
          {!hits && <div className="empty">Run a query to see ranked passages.</div>}
          {hits?.length === 0 && <div className="empty">No documents matched.</div>}
          {hits?.map((h, i) => (
            <div className="hit" key={i}>
              <div className="hh">
                <span className="docid">{h.doc_id}</span>
                <span className="rank-chip">fused {h.score}</span>
                <span className="rank-chip lex">lex #{(h.lexical_rank ?? 0) + 1}</span>
                <span className="rank-chip dense">dense #{(h.dense_rank ?? 0) + 1}</span>
              </div>
              <div className="txt">{h.text}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
