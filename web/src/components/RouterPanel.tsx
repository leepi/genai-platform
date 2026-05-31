import { useState } from "react";
import { api, RouteResult } from "../api";

const RESIDENCY = ["", "us", "eu", "in", "on-prem"];

export default function RouterPanel() {
  const [cap, setCap] = useState(3);
  const [cost, setCost] = useState(20);
  const [lat, setLat] = useState(1500);
  const [res, setRes] = useState("eu");
  const [tool, setTool] = useState(false);
  const [wCap, setWCap] = useState(40);
  const [wCost, setWCost] = useState(30);
  const [wLat, setWLat] = useState(20);
  const [result, setResult] = useState<RouteResult | null>(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    try {
      const wEval = Math.max(0, 100 - wCap - wCost - wLat);
      const r = await api.route({
        min_capability: cap,
        max_cost_per_mtok: cost >= 20 ? null : cost,
        max_latency_ms: lat >= 1500 ? null : lat,
        residency: res || null,
        needs_tool_use: tool,
        weights: { capability: wCap / 100, cost: wCost / 100, latency: wLat / 100, eval: wEval / 100 },
      });
      setResult(r);
    } finally {
      setBusy(false);
    }
  }

  const max = result?.considered?.[0]?.score ?? 1;

  return (
    <div className="grid2">
      <div className="panel">
        <div className="panel-head"><span>Constraints</span><span className="tag">/api/route</span></div>
        <div className="panel-body">
          <label className="field">
            <span className="lab">Min capability <span className="val">{cap} / 5</span></span>
            <input type="range" min={1} max={5} value={cap} onChange={(e) => setCap(+e.target.value)} />
          </label>
          <label className="field">
            <span className="lab">Max blended cost $/Mtok <span className="val">{cost >= 20 ? "none" : `$${cost}`}</span></span>
            <input type="range" min={0.5} max={20} step={0.5} value={cost} onChange={(e) => setCost(+e.target.value)} />
          </label>
          <label className="field">
            <span className="lab">Max p50 latency <span className="val">{lat >= 1500 ? "none" : `${lat}ms`}</span></span>
            <input type="range" min={400} max={1500} step={50} value={lat} onChange={(e) => setLat(+e.target.value)} />
          </label>
          <label className="field">
            <span className="lab">Data residency</span>
            <select value={res} onChange={(e) => setRes(e.target.value)}>
              {RESIDENCY.map((r) => <option key={r} value={r}>{r === "" ? "any" : r}</option>)}
            </select>
          </label>
          <label className="check"><input type="checkbox" checked={tool} onChange={(e) => setTool(e.target.checked)} /> Requires tool use</label>

          <div className="subhead" style={{ marginTop: 6 }}>Ranking weights</div>
          <label className="field">
            <span className="lab">Capability <span className="val">{wCap}%</span></span>
            <input type="range" min={0} max={100} value={wCap} onChange={(e) => setWCap(+e.target.value)} />
          </label>
          <label className="field">
            <span className="lab">Cost <span className="val">{wCost}%</span></span>
            <input type="range" min={0} max={100} value={wCost} onChange={(e) => setWCost(+e.target.value)} />
          </label>
          <label className="field">
            <span className="lab">Latency <span className="val">{wLat}%</span> · eval gets remainder</span>
            <input type="range" min={0} max={100} value={wLat} onChange={(e) => setWLat(+e.target.value)} />
          </label>

          <button className="btn" onClick={run} disabled={busy}>{busy ? <span className="spin" /> : "Route"}</button>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head"><span>Decision</span>{result?.score != null && <span className="tag">score {result.score}</span>}</div>
        <div className="panel-body">
          {!result && <div className="empty">Set constraints and route to pick a model.</div>}
          {result && !result.ok && (
            <div className="answer-box blocked-box">
              <div className="bl-title">No model satisfies the hard constraints</div>
              <span className="mono" style={{ fontSize: 12, color: "var(--faint)" }}>{result.error}</span>
            </div>
          )}
          {result?.chosen && (
            <>
              <div className="chosen">
                <div className="top">
                  <span className="name">{result.chosen.key}</span>
                  <span className="prov">{result.chosen.provider} · {result.chosen.model}</span>
                </div>
                <div className="specs">
                  <span className="spec">cap <b>{result.chosen.capability}</b></span>
                  <span className="spec">eval <b>{result.chosen.eval_score}</b></span>
                  <span className="spec">p50 <b>{result.chosen.p50_latency_ms}ms</b></span>
                  <span className="spec">in <b>${result.chosen.cost_in}</b>/M</span>
                  <span className="spec">out <b>${result.chosen.cost_out}</b>/M</span>
                  <span className="spec">regions <b>{result.chosen.regions.join(", ")}</b></span>
                </div>
              </div>
              <div className="subhead">Ranked survivors</div>
              {result.considered.map((c) => (
                <div className="bar-row" key={c.key}>
                  <div className="bl"><span className="nm">{c.key}</span><span className="sc">{c.score}</span></div>
                  <div className="bar-track"><div className="bar-fill" style={{ width: `${(c.score / max) * 100}%` }} /></div>
                </div>
              ))}
              {result.rejected.length > 0 && (
                <>
                  <div className="subhead">Rejected (hard constraints)</div>
                  {result.rejected.map((r, i) => (
                    <div className="rej" key={i}><span className="x">✕</span><span className="nm">{r.key}</span><span className="why">{r.reason}</span></div>
                  ))}
                </>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
