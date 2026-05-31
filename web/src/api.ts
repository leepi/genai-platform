export interface ModelChosen {
  key: string; provider: string; model: string; capability: number;
  p50_latency_ms: number; cost_in: number; cost_out: number;
  eval_score: number; regions: string[];
}
export interface RouteResult {
  ok: boolean; error?: string;
  chosen?: ModelChosen; score?: number;
  considered: { key: string; score: number }[];
  rejected: { key: string; reason: string }[];
}
export interface Hit {
  doc_id: string; text: string; score: number;
  lexical_rank: number | null; dense_rank: number | null;
}
export interface Span {
  name: string; span_id: string; parent_id: string | null;
  duration_ms: number; attributes: Record<string, any>;
}
export interface Trace {
  trace_id: string; tenant: string; total_cost_usd: number;
  total_latency_ms: number; total_tokens: number; spans: Span[];
}
export interface AgentResult {
  answer: string; steps: number; blocked: boolean; block_reason: string | null;
  tool_calls: { name: string; args: Record<string, any> }[]; trace: Trace;
}
export interface Finding { rule: string; action: string; detail: string; }
export interface GuardResult {
  input: { blocked: boolean; findings: Finding[] };
  context: { blocked: boolean; findings: Finding[] };
  output: { text: string; findings: Finding[] };
  pii_redacted: string;
}
export interface EvalRow {
  q: string; retrieved: string[]; relevant: string[];
  recall: number; precision: number; rr: number; coverage: number;
}
export interface EvalResult {
  recall_at_k: number; precision_at_k: number; mrr: number;
  answer_coverage: number; passed: boolean; per_question: EvalRow[];
}
export interface Citation { marker: string; doc_id: string; snippet: string; score: number; }
export interface SentenceVerdict { sentence: string; supported: boolean; }
export interface Faithfulness { score: number; all_supported: boolean; verdicts: SentenceVerdict[]; }
export interface GroundedResult {
  query: string; grounded: boolean; confidence: number; answer: string;
  citations: Citation[]; division: string; disclaimer: string;
  faithfulness: Faithfulness | null; cached?: boolean;
}
export interface Division { id: string; label: string; residency: string; blurb: string; }
export interface Scenario { disclaimer: string; divisions: Division[]; }

export interface ModelBreakdown {
  key: string; provider: string; model: string; capability: number;
  eval_score: number; p50_latency_ms: number; blended_cost: number;
  cost_in: number; cost_out: number; regions: string[]; context_window: number;
  contributions: { capability: number; cost: number; latency: number; eval: number };
  total: number; passes: boolean; reason: string | null;
}
export interface CompareResult {
  models: ModelBreakdown[];
  weights: Record<string, number>;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${path} -> ${res.status}`);
  return res.json();
}

/** Stream SSE events from a POST endpoint, invoking onEvent per parsed event. */
export async function streamAgent(
  body: unknown,
  onEvent: (ev: any) => void
): Promise<void> {
  const res = await fetch("/api/agent/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.body) throw new Error("no stream body");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

export const api = {
  scenario: () => fetch("/api/scenario").then((r) => r.json() as Promise<Scenario>),
  route: (b: unknown) => post<RouteResult>("/api/route", b),
  compare: (b: unknown) => post<CompareResult>("/api/route/compare", b),
  search: (b: unknown) => post<{ hits: Hit[] }>("/api/search", b),
  grounded: (b: unknown) => post<GroundedResult>("/api/rag/answer", b),
  agent: (b: unknown) => post<AgentResult>("/api/agent/run", b),
  guard: (b: unknown) => post<GuardResult>("/api/guardrails/check", b),
  evals: (b: unknown) => post<EvalResult>("/api/evals/run", b),
};
