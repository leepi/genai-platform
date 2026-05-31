"""HTTP API over the genai_platform package.

Every endpoint drives the real platform code - the React UI is a thin client,
not a reimplementation. Run with:

    uvicorn api.main:app --reload --port 8000

If web/dist exists (after `npm run build`), the built UI is served at / so the
whole thing runs from a single process.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from genai_platform.agent import Agent, ToolRegistry, calculator, make_search_tool
from genai_platform.cache import cache_key, get_cache
from genai_platform.config import get_embed_provider, get_provider, get_store, store_backend
from genai_platform.evals import evaluate_rag, load_dataset
from genai_platform.grounded import answer_with_citations
from genai_platform.guardrails import check_input, check_output, redact_pii, scan_context
from genai_platform.ingestion import ingest
from genai_platform.observability import Tracer
from genai_platform.providers.router import REGISTRY, RoutingRequest, route, score_breakdown
from genai_platform.retrieval import HybridStore, chunk_document

app = FastAPI(title="GenAI Platform Console", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "Synthetic demonstration content for a platform architecture demo. "
    "Not medical, legal, tax, or financial advice. Not real Wolters Kluwer "
    "data or products."
)

# Clearly synthetic, general-reference snippets used only to demonstrate the
# grounding + citation + abstain mechanics. Not clinical guidance.
KNOWLEDGE_BASE: dict[str, list[dict]] = {
    "health": [
        {"doc_id": "hydration", "text": "General adult fluid intake guidance commonly cited in patient education materials suggests roughly 2 to 3 liters of total water per day, varying with activity, climate, and individual medical conditions."},
        {"doc_id": "handwashing", "text": "Hand hygiene guidance recommends washing hands with soap and water for at least 20 seconds, and using alcohol-based sanitizer when soap is unavailable, to reduce transmission of common pathogens."},
        {"doc_id": "bp_categories", "text": "Blood pressure reference categories often describe normal as below 120 over 80 millimeters of mercury, with elevated and higher stages defined above that range in general educational references."},
        {"doc_id": "sleep", "text": "Sleep guidance for healthy adults commonly references 7 to 9 hours per night, noting that sustained insufficient sleep is associated with poorer general health outcomes."},
        {"doc_id": "vaccination_records", "text": "Maintaining accurate immunization records supports continuity of care; reference systems track vaccine type, date administered, and administering provider."},
    ],
    "tax": [
        {"doc_id": "filing_status", "text": "Filing status determines standard deduction amounts and bracket thresholds; common categories include single, married filing jointly, married filing separately, and head of household."},
        {"doc_id": "depreciation", "text": "Capital assets are generally depreciated over a defined useful life rather than expensed immediately, with method and period varying by asset class and jurisdiction."},
        {"doc_id": "accrual_vs_cash", "text": "Accrual accounting recognizes revenue when earned and expenses when incurred, while cash accounting records them only when money actually changes hands; the choice affects the timing of reported income."},
        {"doc_id": "estimated_payments", "text": "Taxpayers with income not subject to withholding may be required to make periodic estimated tax payments during the year to avoid underpayment penalties."},
        {"doc_id": "vat_basics", "text": "Value added tax is charged at each stage of the supply chain on the value added, with registered businesses generally able to reclaim input tax against the output tax they collect."},
        {"doc_id": "audit_trail", "text": "A complete audit trail of source documents, ledgers, and reconciliations supports the accuracy and defensibility of financial statements during review."},
    ],
    "legal": [
        {"doc_id": "consideration", "text": "A binding contract generally requires offer, acceptance, and consideration, meaning something of value exchanged between the parties."},
        {"doc_id": "limitation", "text": "Statutes of limitation set the maximum time after an event within which legal proceedings may be initiated; periods vary by claim type and jurisdiction."},
        {"doc_id": "breach_remedies", "text": "Remedies for breach of contract commonly include damages intended to put the injured party in the position they would have occupied had the contract been performed, and sometimes specific performance."},
        {"doc_id": "nda_purpose", "text": "A non-disclosure agreement creates a confidentiality obligation, defining what information is protected, the permitted uses, and how long the obligation lasts."},
        {"doc_id": "jurisdiction_clause", "text": "A governing law and jurisdiction clause specifies which jurisdiction's law applies and where disputes will be heard, reducing uncertainty in cross-border agreements."},
        {"doc_id": "ip_assignment", "text": "An intellectual property assignment transfers ownership of created works from one party to another and is commonly included in contractor and employment agreements."},
    ],
    "compliance": [
        {"doc_id": "kyc", "text": "Know Your Customer processes require verifying customer identity and assessing risk before onboarding, as part of anti-money-laundering controls."},
        {"doc_id": "retention", "text": "Records retention schedules define how long categories of records must be kept before secure disposal, driven by regulatory and contractual obligations."},
        {"doc_id": "aml_monitoring", "text": "Anti-money-laundering programs include ongoing transaction monitoring to detect unusual patterns and to file suspicious activity reports where defined thresholds are met."},
        {"doc_id": "sanctions_screening", "text": "Sanctions screening checks customers and transactions against government watchlists to prevent dealings with sanctioned individuals or entities."},
        {"doc_id": "data_subject_rights", "text": "Data protection regimes grant individuals rights over their personal data, including access, correction, and in some cases erasure, which organizations must be able to fulfill."},
        {"doc_id": "conflict_of_interest", "text": "Conflict of interest policies require employees to disclose relationships or interests that could improperly influence their professional judgement."},
    ],
}

DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "genai_platform" / "evals" / "datasets" / "rag_golden.json"
)


# ----------------------------- meta -------------------------------------
@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/scenario")
def scenario() -> dict:
    return {
        "disclaimer": DISCLAIMER,
        "divisions": [
            {"id": "health", "label": "Health", "residency": "eu",
             "blurb": "Clinical decision support grounded in evidence-based content."},
            {"id": "tax", "label": "Tax & Accounting", "residency": "eu",
             "blurb": "Tax and accounting research over curated reference content."},
            {"id": "legal", "label": "Legal & Regulatory", "residency": "eu",
             "blurb": "Legal research and drafting over trusted sources."},
            {"id": "compliance", "label": "Financial Compliance", "residency": "eu",
             "blurb": "AML/KYC and records governance workflows."},
        ],
    }


def _kb_store(division: str):
    """In memory mode, seed a per-division store on the fly. In pgvector mode,
    return a division-scoped view over the already-ingested Postgres store."""
    if store_backend() == "pgvector":
        return _DivScoped(get_store(), division)
    store = HybridStore(get_embed_provider())
    for doc in KNOWLEDGE_BASE.get(division, KNOWLEDGE_BASE["health"]):
        store.add(chunk_document(doc["doc_id"], doc["text"], target_tokens=90))
    return store


class _DivScoped:
    """Wrap a backend store so search() is automatically scoped to one division."""
    def __init__(self, store, division: str) -> None:
        self._store = store
        self._division = division

    def search(self, query: str, k: int = 5, rerank: bool = False):
        return self._store.search(query, k=k, rerank=rerank, division=self._division)


class GroundedIn(BaseModel):
    query: str
    division: str = "health"
    min_confidence: float = 0.3


@app.post("/api/rag/answer")
def grounded_answer(body: GroundedIn) -> dict:
    cache = get_cache()
    key = cache_key("rag", body.division, str(body.min_confidence), body.query.strip().lower())
    if cache.enabled:
        hit = cache.get(key)
        if hit:
            out = json.loads(hit)
            out["cached"] = True
            return out

    store = _kb_store(body.division)
    result = answer_with_citations(
        get_provider(), store, body.query, k=4, min_confidence=body.min_confidence
    )
    out = result.to_dict()
    out["division"] = body.division
    out["disclaimer"] = DISCLAIMER
    out["cached"] = False
    if cache.enabled and result.grounded:
        cache.set(key, json.dumps(out), ttl=3600)
    return out


class IngestIn(BaseModel):
    divisions: list[str] | None = None


@app.post("/api/ingest")
def ingest_kb(body: IngestIn) -> dict:
    """Ingest the division knowledge bases into the configured store. With
    GENAI_STORE=pgvector this populates Postgres; in memory mode it is a no-op
    demonstration (the in-memory store is seeded per request)."""
    if store_backend() != "pgvector":
        return {"ok": False, "detail": "Ingestion targets pgvector. Set GENAI_STORE=pgvector."}
    store = get_store()
    divisions = body.divisions or list(KNOWLEDGE_BASE.keys())
    runs = []
    for div in divisions:
        docs = [
            {"doc_id": f"{div}:{d['doc_id']}", "text": d["text"], "metadata": {"division": div}}
            for d in KNOWLEDGE_BASE.get(div, [])
        ]
        manifest = ingest(store, docs, source=f"kb:{div}")
        runs.append(manifest.to_dict())
    return {"ok": True, "runs": runs}


@app.get("/api/registry")
def registry() -> dict:
    return {
        "models": [
            {
                "key": c.key, "provider": c.provider, "model": c.model,
                "capability": c.capability, "cost_in": c.cost_in, "cost_out": c.cost_out,
                "p50_latency_ms": c.p50_latency_ms, "context_window": c.context_window,
                "regions": sorted(c.regions), "eval_score": c.eval_score,
            }
            for c in REGISTRY
        ]
    }


# ----------------------------- router -----------------------------------
class RouteIn(BaseModel):
    min_capability: int = 1
    max_cost_per_mtok: float | None = None
    max_latency_ms: int | None = None
    residency: str | None = None
    needs_tool_use: bool = False
    min_context: int = 0
    weights: dict[str, float] | None = None


@app.post("/api/route")
def do_route(body: RouteIn) -> dict:
    req = RoutingRequest(
        min_capability=body.min_capability,
        max_cost_per_mtok=body.max_cost_per_mtok,
        max_latency_ms=body.max_latency_ms,
        residency=body.residency or None,
        needs_tool_use=body.needs_tool_use,
        min_context=body.min_context,
        weights=body.weights or {"capability": 0.4, "cost": 0.3, "latency": 0.2, "eval": 0.1},
    )
    try:
        d = route(req)
    except ValueError as e:
        return {"ok": False, "error": str(e), "rejected": _rejections(req)}
    return {
        "ok": True,
        "chosen": {
            "key": d.chosen.key, "provider": d.chosen.provider, "model": d.chosen.model,
            "capability": d.chosen.capability, "p50_latency_ms": d.chosen.p50_latency_ms,
            "cost_in": d.chosen.cost_in, "cost_out": d.chosen.cost_out,
            "eval_score": d.chosen.eval_score, "regions": sorted(d.chosen.regions),
        },
        "score": d.score,
        "considered": [{"key": k, "score": s} for k, s in d.considered],
        "rejected": [{"key": k, "reason": why} for k, why in d.rejected],
    }


@app.post("/api/route/compare")
def route_compare(body: RouteIn) -> dict:
    req = RoutingRequest(
        min_capability=body.min_capability,
        max_cost_per_mtok=body.max_cost_per_mtok,
        max_latency_ms=body.max_latency_ms,
        residency=body.residency or None,
        needs_tool_use=body.needs_tool_use,
        min_context=body.min_context,
        weights=body.weights or {"capability": 0.4, "cost": 0.3, "latency": 0.2, "eval": 0.1},
    )
    return {"models": score_breakdown(req), "weights": req.weights}


def _rejections(req: RoutingRequest):
    out = []
    for c in REGISTRY:
        if c.capability < req.min_capability:
            out.append({"key": c.key, "reason": f"capability {c.capability} < {req.min_capability}"})
        elif req.residency and req.residency not in c.regions:
            out.append({"key": c.key, "reason": f"not in residency '{req.residency}'"})
    return out


# --------------------------- retrieval ----------------------------------
DEFAULT_CORPUS = [
    {"doc_id": "bm25", "text": "BM25 is a lexical ranking function strong on rare tokens, exact identifiers and acronyms like HNSW."},
    {"doc_id": "dense", "text": "Dense vector retrieval captures semantic similarity and paraphrase between texts even without shared words."},
    {"doc_id": "rrf", "text": "Reciprocal Rank Fusion merges multiple ranked lists without needing comparable score scales."},
    {"doc_id": "rerank", "text": "Cross-encoder rerankers score query and document together and improve precision at the top of the list."},
    {"doc_id": "chunking", "text": "Chunk size is a key RAG knob: too large dilutes relevance, too small fragments meaning. Sentence-aware splitting with overlap preserves context."},
]


class SearchIn(BaseModel):
    query: str
    corpus: list[dict] | None = None
    k: int = 4
    rerank: bool = True


@app.post("/api/search")
def do_search(body: SearchIn) -> dict:
    provider = get_embed_provider()
    store = HybridStore(provider)
    corpus = body.corpus or DEFAULT_CORPUS
    for doc in corpus:
        store.add(chunk_document(doc["doc_id"], doc["text"], target_tokens=80))
    hits = store.search(body.query, k=body.k, rerank=body.rerank)
    return {
        "hits": [
            {
                "doc_id": h.chunk.doc_id, "text": h.chunk.text, "score": h.score,
                "lexical_rank": h.lexical_rank, "dense_rank": h.dense_rank,
            }
            for h in hits
        ]
    }


# ----------------------------- agent ------------------------------------
AGENT_CORPUS = {
    "refund": "Our refund policy allows returns within 30 days of purchase with a receipt. Digital goods are non-refundable once downloaded.",
    "shipping": "Standard shipping takes 3 to 5 business days. Express shipping is overnight for orders placed before 2pm.",
    "warranty": "Hardware carries a 1 year limited warranty covering manufacturing defects but not accidental damage.",
}


class AgentIn(BaseModel):
    task: str
    reflect: bool = True


@app.post("/api/agent/run")
def run_agent(body: AgentIn) -> dict:
    embed = get_embed_provider()
    store = HybridStore(embed)
    for doc_id, text in AGENT_CORPUS.items():
        store.add(chunk_document(doc_id, text, target_tokens=80))

    tools = ToolRegistry()
    tools.add("calculator", "Evaluate an arithmetic expression.",
              {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
              calculator)
    tools.add("search_docs", "Search the policy knowledge base.",
              {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
              make_search_tool(store))

    tracer = Tracer(tenant="console")
    agent = Agent(get_provider(), tools, tracer, reflect=body.reflect)
    result = agent.run(body.task)
    return {
        "answer": result.answer,
        "steps": result.steps,
        "blocked": result.blocked,
        "block_reason": result.block_reason,
        "tool_calls": [{"name": n, "args": a} for n, a in result.tool_calls],
        "trace": tracer.trace.to_dict(),
    }


def _agent_with_tools():
    embed = get_embed_provider()
    store = HybridStore(embed)
    for doc_id, text in AGENT_CORPUS.items():
        store.add(chunk_document(doc_id, text, target_tokens=80))
    tools = ToolRegistry()
    tools.add("calculator", "Evaluate an arithmetic expression.",
              {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
              calculator)
    tools.add("search_docs", "Search the policy knowledge base.",
              {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
              make_search_tool(store))
    return Agent(get_provider(), tools, Tracer(tenant="console"))


@app.post("/api/agent/stream")
def stream_agent(body: AgentIn) -> StreamingResponse:
    agent = _agent_with_tools()

    def gen():
        for event in agent.stream(body.task):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# --------------------------- guardrails ---------------------------------
class GuardIn(BaseModel):
    text: str


@app.post("/api/guardrails/check")
def guard(body: GuardIn) -> dict:
    inp = check_input(body.text)
    ctx = scan_context(body.text)
    out = check_output(body.text)
    pii = redact_pii(body.text)

    def ser(r):
        return [{"rule": f.rule, "action": f.action.value, "detail": f.detail} for f in r.findings]

    return {
        "input": {"blocked": inp.blocked, "findings": ser(inp)},
        "context": {"blocked": ctx.blocked, "findings": ser(ctx)},
        "output": {"text": out.text, "findings": ser(out)},
        "pii_redacted": pii.text,
    }


# ----------------------------- evals ------------------------------------
class EvalIn(BaseModel):
    k: int = 3
    rerank: bool = True


@app.post("/api/evals/run")
def run_evals(body: EvalIn) -> dict:
    dataset = load_dataset(DATASET_PATH)
    report = evaluate_rag(get_embed_provider(), dataset, k=body.k, rerank=body.rerank)
    return {
        "recall_at_k": report.recall_at_k,
        "precision_at_k": report.precision_at_k,
        "mrr": report.mrr,
        "answer_coverage": report.answer_coverage,
        "passed": report.passed(),
        "per_question": report.per_question,
    }


# --------------- serve built frontend if present ------------------------
_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="web")
