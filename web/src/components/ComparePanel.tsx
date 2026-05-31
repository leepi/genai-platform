import { useEffect, useState } from "react";
import { api, CompareResult, ModelBreakdown } from "../api";

const AXES = [
  { key: "capability", color: "var(--amber)" },
  { key: "cost", color: "var(--teal)" },
  { key: "latency", color: "#7d8bff" },
  { key: "eval", color: "#e06fae" },
] as const;

function StackedBar({ m, max }: { m: ModelBreakdown; max: number }) {
  return (
    <div className="bar-track" style={{ display: "flex", height: 12 }}>
      {AXES.map((a) => (
        <div
          key={a.key}
          title={`${a.key}: ${m.contributions[a.key]}`}
          style={{ width: `${(m.contributions[a.key] / max) * 100}%`, background: a.color, opacity: m.passes ? 1 : 0.3 }}
        />
      ))}
    </div>
  );
}

function ModelCardView({ m }: { m: ModelBreakdown }) {
  return (
    <div className="panel" style={{ flex: 1, opacity: m.passes ? 1 : 0.6 }}>
      <div className="panel-head">
        <span style={{ color: m.passes ? "var(--amber)" : "var(--red)" }}>{m.key}</span>
        <span className="tag">{m.passes ? `score ${m.total}` : "rejected"}</span>
      </div>
      <div className="panel-body">
        <div className="prov" style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--muted)", marginBottom: 12 }}>
          {m.provider} · {m.model}
        </div>
        <div className="kv"><span className="k">capability</span><span className="v">{m.capability} / 5</span></div>
        <div className="kv"><span className="k">eval score</span><span className="v">{m.eval_score}</span></div>
        <div className="kv"><span className="k">p50 latency</span><span className="v">{m.p50_latency_ms} ms</span></div>
        <div className="kv"><span className="k">blended cost</span><span className="v">${m.blended_cost}/M</span></div>
        <div className="kv"><span className="k">cost in / out</span><span className="v">${m.cost_in} / ${m.cost_out}</span></div>
        <div className="kv"><span className="k">context</span><span className="v">{(m.context_window / 1000).toFixed(0)}k</span></div>
        <div className="kv"><span className="k">regions</span><span className="v">{m.regions.join(", ")}</span></div>

        <div className="subhead">Weighted contribution</div>
        {AXES.map((a) => (
          <div className="bar-row" key={a.key}>
            <div className="bl"><span className="nm" style={{ color: a.color }}>{a.key}</span><span className="sc">{m.contributions[a.key]}</span></div>
            <div className="bar-track"><div className="bar-fill" style={{ width: `${(m.contributions[a.key] / 0.4) * 100}%`, background: a.color }} /></div>
          </div>
        ))}
        {!m.passes && (
          <div className="rej" style={{ marginTop: 10 }}><span className="x">✕</span><span className="why">{m.reason}</span></div>
        )}
      </div>
    </div>
  );
}

export default function ComparePanel() {
  const [data, setData] = useState<CompareResult | null>(null);
  const [left, setLeft] = useState("claude-sonnet");
  const [right, setRight] = useState("gpt-4o-mini");
  const [res, setRes] = useState("eu");
  const [busy, setBusy] = useState(false);

  async function load() {
    setBusy(true);
    try {
      setData(await api.compare({ min_capability: 1, residency: res || null }));
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => { load(); /* eslint-disable-next-line */ }, []);

  const models = data?.models ?? [];
  const lm = models.find((m) => m.key === left);
  const rm = models.find((m) => m.key === right);
  const maxTotal = Math.max(0.001, ...models.map((m) => m.total));

  return (
    <div>
      <div className="panel" style={{ marginBottom: 22 }}>
        <div className="panel-head"><span>Select two models</span><span className="tag">/api/route/compare</span></div>
        <div className="panel-body" style={{ display: "flex", gap: 16, alignItems: "flex-end", flexWrap: "wrap" }}>
          <label className="field" style={{ flex: 1, minWidth: 160, marginBottom: 0 }}>
            <span className="lab">Model A</span>
            <select value={left} onChange={(e) => setLeft(e.target.value)}>
              {models.map((m) => <option key={m.key} value={m.key}>{m.key}</option>)}
            </select>
          </label>
          <label className="field" style={{ flex: 1, minWidth: 160, marginBottom: 0 }}>
            <span className="lab">Model B</span>
            <select value={right} onChange={(e) => setRight(e.target.value)}>
              {models.map((m) => <option key={m.key} value={m.key}>{m.key}</option>)}
            </select>
          </label>
          <label className="field" style={{ flex: 1, minWidth: 140, marginBottom: 0 }}>
            <span className="lab">Residency filter</span>
            <select value={res} onChange={(e) => setRes(e.target.value)}>
              {["", "us", "eu", "in", "on-prem"].map((r) => <option key={r} value={r}>{r === "" ? "any" : r}</option>)}
            </select>
          </label>
          <button className="btn ghost" style={{ width: "auto" }} onClick={load} disabled={busy}>{busy ? <span className="spin" /> : "Recompute"}</button>
        </div>
      </div>

      {lm && rm && (
        <div style={{ display: "flex", gap: 16, alignItems: "stretch", marginBottom: 22 }}>
          <ModelCardView m={lm} />
          <div style={{ display: "flex", alignItems: "center", fontFamily: "var(--mono)", color: "var(--faint)", fontSize: 13 }}>vs</div>
          <ModelCardView m={rm} />
        </div>
      )}

      <div className="panel">
        <div className="panel-head"><span>Full registry · stacked score</span></div>
        <div className="panel-body">
          {models.map((m) => (
            <div key={m.key} className="bar-row">
              <div className="bl">
                <span className="nm">{m.key} <span style={{ color: "var(--faint)" }}>{m.passes ? "" : "(rejected)"}</span></span>
                <span className="sc">{m.passes ? m.total : "-"}</span>
              </div>
              <StackedBar m={m} max={maxTotal} />
            </div>
          ))}
          <div style={{ display: "flex", gap: 16, marginTop: 14, flexWrap: "wrap" }}>
            {AXES.map((a) => (
              <span key={a.key} style={{ fontFamily: "var(--mono)", fontSize: 11, color: "var(--muted)", display: "flex", alignItems: "center", gap: 6 }}>
                <span style={{ width: 10, height: 10, background: a.color, borderRadius: 2 }} /> {a.key}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
