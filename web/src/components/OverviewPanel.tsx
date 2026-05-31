import { useEffect, useState } from "react";
import { api, Scenario } from "../api";

const PILLARS = [
  { t: "Model pluralism", d: "Route each workload to the right model across GPT, Claude and open-weights under cost, latency and residency constraints." },
  { t: "Grounded & cited", d: "Answers are drawn only from curated sources and cite them; weak grounding triggers an abstain instead of a guess." },
  { t: "Guardrails", d: "Injection, PII and context checks at input, retrieval and output - policy decided by the platform, not the model." },
  { t: "Observability", d: "Every run is a span tree with latency, tokens and cost attributed per division." },
  { t: "Evaluation-driven", d: "A trust gate (retrieval recall + grounding) decides whether a workflow is fit to ship." },
  { t: "Multi-division", d: "One platform serving Health, Tax, Legal and Compliance teams - opinionated defaults, configurable edges." },
];

export default function OverviewPanel({ division }: { division: string }) {
  const [scn, setScn] = useState<Scenario | null>(null);
  useEffect(() => { api.scenario().then(setScn).catch(() => {}); }, []);
  const div = scn?.divisions.find((d) => d.id === division);

  return (
    <div>
      <div className="panel" style={{ marginBottom: 22 }}>
        <div className="panel-head"><span>Scenario</span><span className="tag">{division} · residency eu</span></div>
        <div className="panel-body">
          <p style={{ fontSize: 15, lineHeight: 1.6, color: "var(--text)", marginBottom: 12 }}>
            A central GenAI platform for <b>regulated professional workflows</b> - the shared
            substrate many product teams build on: orchestration, grounded retrieval, model
            routing, guardrails, evaluation and cost governance.
          </p>
          {div && <p className="intro" style={{ marginBottom: 0 }}>Active division - <b>{div.label}</b>: {div.blurb}</p>}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 16, marginBottom: 22 }}>
        {PILLARS.map((p) => (
          <div className="panel" key={p.t}>
            <div className="panel-body">
              <div style={{ fontFamily: "var(--mono)", color: "var(--amber)", fontSize: 13, fontWeight: 700, marginBottom: 8 }}>{p.t}</div>
              <div style={{ fontSize: 13, lineHeight: 1.55, color: "var(--muted)" }}>{p.d}</div>
            </div>
          </div>
        ))}
      </div>

      {scn && (
        <div className="panel">
          <div className="panel-body">
            <p className="intro" style={{ margin: 0, fontSize: 11.5, color: "var(--faint)" }}>{scn.disclaimer}</p>
          </div>
        </div>
      )}
    </div>
  );
}
