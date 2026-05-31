import { useState } from "react";
import OverviewPanel from "./components/OverviewPanel";
import GroundedPanel from "./components/GroundedPanel";
import RouterPanel from "./components/RouterPanel";
import ComparePanel from "./components/ComparePanel";
import RetrievalPanel from "./components/RetrievalPanel";
import AgentPanel from "./components/AgentPanel";
import GuardrailsPanel from "./components/GuardrailsPanel";
import EvalsPanel from "./components/EvalsPanel";

type Mod = {
  id: string; label: string; hint: string; crumb: string;
  el: (division: string) => JSX.Element; intro: JSX.Element;
};

const MODULES: Mod[] = [
  { id: "overview", label: "Overview", hint: "the scenario", crumb: "PLATFORM / OVERVIEW",
    el: (d) => <OverviewPanel division={d} />,
    intro: <>A central GenAI platform for regulated professional workflows, framed as a shared substrate many product teams depend on.</> },
  { id: "grounded", label: "Grounded Q&A", hint: "cited · abstains", crumb: "RAG / GROUNDED ANSWER",
    el: (d) => <GroundedPanel division={d} />,
    intro: <>Answers drawn <b>only</b> from curated sources, each claim cited. Below a grounding threshold the system <b>abstains</b> - in regulated domains, not answering is a feature.</> },
  { id: "router", label: "Model Router", hint: "selection across families", crumb: "PROVIDERS / ROUTING",
    el: () => <RouterPanel />,
    intro: <>Hard constraints filter the model registry; soft weights rank the survivors. The decision returns the <b>ranking and the rejection reasons</b>, so any choice is explainable to a product team or auditor.</> },
  { id: "compare", label: "Model Compare", hint: "side-by-side scoring", crumb: "PROVIDERS / COMPARE",
    el: () => <ComparePanel />,
    intro: <>Put two models head to head and see <b>why</b> one outscores the other, axis by axis, under the current weights.</> },
  { id: "retrieval", label: "Retrieval", hint: "hybrid BM25 + dense", crumb: "RAG / RETRIEVAL",
    el: () => <RetrievalPanel />,
    intro: <>Lexical and dense retrieval each catch what the other misses. <b>Reciprocal Rank Fusion</b> merges them; an optional rerank tightens the top.</> },
  { id: "agent", label: "Agent", hint: "tool use + live trace", crumb: "ORCHESTRATION / AGENT",
    el: () => <AgentPanel />,
    intro: <>A thin, bounded plan/act loop. The answer streams over SSE while the <b>span tree</b> fills in live with latency, tokens and cost.</> },
  { id: "guardrails", label: "Guardrails", hint: "input / context / output", crumb: "SAFETY / GUARDRAILS",
    el: () => <GuardrailsPanel />,
    intro: <>Checks at three edges: input (injection), <b>retrieved context</b> (injection-via-RAG), and output (PII, length). Each returns findings; policy lives with the orchestrator.</> },
  { id: "evals", label: "Evaluations", hint: "golden set + CI gate", crumb: "QUALITY / EVALS",
    el: () => <EvalsPanel />,
    intro: <>Evaluation-driven delivery: retrieval quality measured <b>separately</b> from generation, with a pass/fail gate you can wire into CI.</> },
];

const DIVISIONS = [
  { id: "health", label: "Health" },
  { id: "tax", label: "Tax & Accounting" },
  { id: "legal", label: "Legal & Regulatory" },
  { id: "compliance", label: "Financial Compliance" },
];

export default function App() {
  const [active, setActive] = useState(0);
  const [division, setDivision] = useState("health");
  const mod = MODULES[active];

  return (
    <div className="app">
      <aside className="rail">
        <div className="brand">
          <div className="mark"><span className="dot" /> GENAI&nbsp;PLATFORM</div>
          <div className="sub">control plane · v0.2</div>
        </div>
        <nav>
          {MODULES.map((m, i) => (
            <button key={m.id} className={`nav-item ${i === active ? "active" : ""}`} onClick={() => setActive(i)}>
              <span className="idx">{String(i).padStart(2, "0")}</span>
              <span>
                <span className="label">{m.label}</span>
                <span className="hint">{m.hint}</span>
              </span>
            </button>
          ))}
        </nav>
        <div className="rail-foot">
          <div><span className="k">provider</span> mock (offline)</div>
          <div><span className="k">residency</span> eu</div>
          <div><span className="k">division</span> {division}</div>
        </div>
      </aside>

      <main className="main">
        <div className="topbar">
          <div>
            <div className="crumb">{mod.crumb}</div>
            <h1>{mod.label}</h1>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span className="badge" style={{ display: "flex", alignItems: "center", gap: 8 }}>
              division
              <select
                value={division}
                onChange={(e) => setDivision(e.target.value)}
                style={{ width: "auto", padding: "3px 8px", fontFamily: "var(--mono)", fontSize: 11 }}
              >
                {DIVISIONS.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
              </select>
            </span>
            <span className="badge">provider <b>mock</b></span>
          </div>
        </div>
        <div className="view" key={mod.id + division}>
          <p className="intro">{mod.intro}</p>
          {mod.el(division)}
        </div>
      </main>
    </div>
  );
}
