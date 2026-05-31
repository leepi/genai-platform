import { useState } from "react";
import { api, GroundedResult } from "../api";

const EXAMPLES: Record<string, string[]> = {
  health: [
    "How many hours of sleep do healthy adults need?",
    "What is the normal blood pressure range?",
    "How long should I wash my hands?",
    "Which cryptocurrency should I buy today?",
  ],
  tax: [
    "What determines the standard deduction?",
    "What is the difference between accrual and cash accounting?",
    "When are estimated tax payments required?",
    "What is the boiling point of water?",
  ],
  legal: [
    "What makes a contract binding?",
    "What remedies exist for breach of contract?",
    "What does a governing law clause do?",
    "What is the best pizza topping?",
  ],
  compliance: [
    "What does KYC require before onboarding?",
    "What is transaction monitoring for?",
    "What is sanctions screening?",
    "What time does the moon rise tonight?",
  ],
};

export default function GroundedPanel({ division }: { division: string }) {
  const ex = EXAMPLES[division] ?? EXAMPLES.health;
  const [query, setQuery] = useState(ex[0]);
  const [out, setOut] = useState<GroundedResult | null>(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    try {
      setOut(await api.grounded({ query, division }));
    } finally {
      setBusy(false);
    }
  }

  const confPct = out ? Math.round(out.confidence * 100) : 0;

  return (
    <div className="grid2">
      <div className="panel">
        <div className="panel-head"><span>Ask · {division}</span><span className="tag">/api/rag/answer</span></div>
        <div className="panel-body">
          <label className="field">
            <span className="lab">Question against the curated knowledge base</span>
            <textarea value={query} onChange={(e) => setQuery(e.target.value)} />
          </label>
          <button className="btn" onClick={run} disabled={busy}>{busy ? <span className="spin" /> : "Get grounded answer"}</button>
          <div className="example-chips">
            {ex.map((e, i) => <button key={i} className="chip" onClick={() => setQuery(e)}>{e.slice(0, 30)}…</button>)}
          </div>
          <p className="intro" style={{ marginTop: 16, fontSize: 12.5 }}>
            The system answers <b>only</b> from retrieved sources and cites each one. When grounding
            confidence falls below threshold it <b>abstains</b> rather than guessing - the trust
            posture regulated professional workflows require.
          </p>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <span>Answer</span>
          <span style={{ display: "flex", gap: 8 }}>
            {out?.cached && <span className="rank-chip dense">cached</span>}
            {out && <span className={`gate ${out.grounded ? "pass" : "fail"}`}>{out.grounded ? "GROUNDED" : "ABSTAINED"}</span>}
          </span>
        </div>
        <div className="panel-body">
          {!out && <div className="empty">Ask a question to get a cited, grounded answer.</div>}
          {out && (
            <>
              <div className="bar-row">
                <div className="bl"><span className="nm">grounding confidence</span><span className="sc">{confPct}%</span></div>
                <div className="bar-track"><div className={`bar-fill ${out.grounded ? "" : "teal"}`} style={{ width: `${confPct}%`, background: out.grounded ? "var(--amber)" : "var(--red)" }} /></div>
              </div>
              <div className={`answer-box ${out.grounded ? "" : "blocked-box"}`} style={{ marginTop: 14 }}>
                {!out.grounded && <div className="bl-title">Abstained - insufficient grounding</div>}
                {out.answer}
              </div>
              {out.citations.length > 0 && (
                <>
                  <div className="subhead">Citations</div>
                  {out.citations.map((c) => (
                    <div className="hit" key={c.marker}>
                      <div className="hh">
                        <span className="docid">{c.marker} {c.doc_id}</span>
                        <span className="rank-chip">score {c.score}</span>
                      </div>
                      <div className="txt">{c.snippet}</div>
                    </div>
                  ))}
                </>
              )}
              {out.faithfulness && (
                <>
                  <div className="subhead" style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    Faithfulness (LLM-as-judge)
                    <span className={`gate ${out.faithfulness.all_supported ? "pass" : "fail"}`}>
                      {Math.round(out.faithfulness.score * 100)}% supported
                    </span>
                  </div>
                  {out.faithfulness.verdicts.map((v, i) => (
                    <div className="finding" key={i}>
                      <span className={`pill ${v.supported ? "allow" : "block"}`}>{v.supported ? "supported" : "unsupported"}</span>
                      <span style={{ fontFamily: "var(--ui)", fontSize: 13 }}>{v.sentence}</span>
                    </div>
                  ))}
                  <p className="intro" style={{ marginTop: 8, fontSize: 11, color: "var(--faint)" }}>
                    Each answer sentence is graded against the cited sources. A real judge model
                    catches sentences that drift beyond the evidence; the offline grader uses
                    lexical support.
                  </p>
                </>
              )}
              <p className="intro" style={{ marginTop: 16, fontSize: 11, color: "var(--faint)" }}>{out.disclaimer}</p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
