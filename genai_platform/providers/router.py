"""Model registry + routing policy.

This encodes the model-selection framework as code rather than tribal knowledge:
every candidate model carries the attributes the business actually decides on
(capability tier, price, latency, data-residency regions, an internal eval
score), and a request carries hard constraints plus soft weights. The router
filters on the hard constraints, then ranks survivors with a transparent score
so a decision can always be explained to a product team or an auditor.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelCard:
    key: str
    provider: str            # "openai" | "anthropic" | "google" | "open-weights"
    model: str               # provider-specific id
    capability: int          # 1..5 internal tier
    cost_in: float           # USD per 1M input tokens
    cost_out: float          # USD per 1M output tokens
    p50_latency_ms: int
    context_window: int
    regions: frozenset[str]  # data-residency regions where it may run
    eval_score: float        # 0..1 on internal golden suite
    tool_use: bool = True


# A small illustrative registry. Numbers are placeholders you would keep current
# from your own benchmarks and the providers' pricing pages - the point is the
# decision *shape*, not these exact figures.
REGISTRY: list[ModelCard] = [
    ModelCard("claude-sonnet", "anthropic", "claude-3-5-sonnet-latest",
              capability=5, cost_in=3.0, cost_out=15.0, p50_latency_ms=1300,
              context_window=200_000, regions=frozenset({"us", "eu"}), eval_score=0.89),
    ModelCard("claude-haiku", "anthropic", "claude-3-5-haiku-latest",
              capability=3, cost_in=0.80, cost_out=4.0, p50_latency_ms=600,
              context_window=200_000, regions=frozenset({"us", "eu"}), eval_score=0.79),
    ModelCard("gpt-4o", "openai", "gpt-4o",
              capability=5, cost_in=2.50, cost_out=10.0, p50_latency_ms=1100,
              context_window=128_000, regions=frozenset({"us", "eu"}), eval_score=0.88),
    ModelCard("gpt-4o-mini", "openai", "gpt-4o-mini",
              capability=3, cost_in=0.15, cost_out=0.60, p50_latency_ms=500,
              context_window=128_000, regions=frozenset({"us", "eu"}), eval_score=0.76),
    ModelCard("llama-70b", "open-weights", "meta-llama-3.1-70b-instruct",
              capability=4, cost_in=0.60, cost_out=0.60, p50_latency_ms=900,
              context_window=128_000, regions=frozenset({"us", "eu", "in", "on-prem"}),
              eval_score=0.81),
]


@dataclass
class RoutingRequest:
    task: str = "general"
    min_capability: int = 1
    max_cost_per_mtok: float | None = None   # rough blended ceiling
    max_latency_ms: int | None = None
    residency: str | None = None             # hard constraint, e.g. "eu", "in"
    needs_tool_use: bool = False
    min_context: int = 0
    # Soft preference weights used to rank the survivors.
    weights: dict[str, float] = field(
        default_factory=lambda: {"capability": 0.4, "cost": 0.3, "latency": 0.2, "eval": 0.1}
    )


@dataclass
class RoutingDecision:
    chosen: ModelCard
    score: float
    considered: list[tuple[str, float]]
    rejected: list[tuple[str, str]]


def _blended_cost(c: ModelCard) -> float:
    # Assume a 3:1 input:output mix for ranking purposes.
    return (c.cost_in * 3 + c.cost_out) / 4


def route(req: RoutingRequest, registry: list[ModelCard] | None = None) -> RoutingDecision:
    registry = registry or REGISTRY
    survivors: list[ModelCard] = []
    rejected: list[tuple[str, str]] = []

    for c in registry:
        if c.capability < req.min_capability:
            rejected.append((c.key, f"capability {c.capability} < {req.min_capability}"))
            continue
        if req.residency and req.residency not in c.regions:
            rejected.append((c.key, f"not available in residency '{req.residency}'"))
            continue
        if req.needs_tool_use and not c.tool_use:
            rejected.append((c.key, "no tool-use support"))
            continue
        if req.min_context and c.context_window < req.min_context:
            rejected.append((c.key, f"context {c.context_window} < {req.min_context}"))
            continue
        if req.max_latency_ms and c.p50_latency_ms > req.max_latency_ms:
            rejected.append((c.key, f"p50 {c.p50_latency_ms}ms > {req.max_latency_ms}ms"))
            continue
        if req.max_cost_per_mtok and _blended_cost(c) > req.max_cost_per_mtok:
            rejected.append((c.key, f"blended ${_blended_cost(c):.2f} > ${req.max_cost_per_mtok}"))
            continue
        survivors.append(c)

    if not survivors:
        raise ValueError(
            "No model satisfies the hard constraints. Rejections: "
            + "; ".join(f"{k}: {why}" for k, why in rejected)
        )

    # Normalize each axis across survivors, higher = better, then weight.
    max_cost = max(_blended_cost(c) for c in survivors)
    max_lat = max(c.p50_latency_ms for c in survivors)
    w = req.weights
    scored: list[tuple[ModelCard, float]] = []
    for c in survivors:
        cap = c.capability / 5
        cost = 1 - (_blended_cost(c) / max_cost) if max_cost else 1
        lat = 1 - (c.p50_latency_ms / max_lat) if max_lat else 1
        score = (
            w["capability"] * cap
            + w["cost"] * cost
            + w["latency"] * lat
            + w["eval"] * c.eval_score
        )
        scored.append((c, round(score, 4)))

    scored.sort(key=lambda x: x[1], reverse=True)
    best, best_score = scored[0]
    return RoutingDecision(
        chosen=best,
        score=best_score,
        considered=[(c.key, s) for c, s in scored],
        rejected=rejected,
    )


def score_breakdown(
    req: RoutingRequest, registry: list[ModelCard] | None = None
) -> list[dict]:
    """Return the weighted per-axis contributions for every model, including
    those that fail hard constraints. Powers a side-by-side comparison view:
    you can see *why* one model outscores another, axis by axis.
    """
    registry = registry or REGISTRY
    max_cost = max(_blended_cost(c) for c in registry)
    max_lat = max(c.p50_latency_ms for c in registry)
    w = req.weights
    rows: list[dict] = []
    for c in registry:
        cap = c.capability / 5
        cost = 1 - (_blended_cost(c) / max_cost) if max_cost else 1
        lat = 1 - (c.p50_latency_ms / max_lat) if max_lat else 1
        contrib = {
            "capability": round(w["capability"] * cap, 4),
            "cost": round(w["cost"] * cost, 4),
            "latency": round(w["latency"] * lat, 4),
            "eval": round(w["eval"] * c.eval_score, 4),
        }
        passes, reason = True, None
        if c.capability < req.min_capability:
            passes, reason = False, f"capability {c.capability} < {req.min_capability}"
        elif req.residency and req.residency not in c.regions:
            passes, reason = False, f"not in residency '{req.residency}'"
        elif req.needs_tool_use and not c.tool_use:
            passes, reason = False, "no tool-use support"
        elif req.max_latency_ms and c.p50_latency_ms > req.max_latency_ms:
            passes, reason = False, f"p50 {c.p50_latency_ms}ms > {req.max_latency_ms}ms"
        elif req.max_cost_per_mtok and _blended_cost(c) > req.max_cost_per_mtok:
            passes, reason = False, f"blended ${_blended_cost(c):.2f} > ${req.max_cost_per_mtok}"
        rows.append(
            {
                "key": c.key, "provider": c.provider, "model": c.model,
                "capability": c.capability, "eval_score": c.eval_score,
                "p50_latency_ms": c.p50_latency_ms, "blended_cost": round(_blended_cost(c), 3),
                "cost_in": c.cost_in, "cost_out": c.cost_out, "regions": sorted(c.regions),
                "context_window": c.context_window,
                "contributions": contrib, "total": round(sum(contrib.values()), 4),
                "passes": passes, "reason": reason,
            }
        )
    rows.sort(key=lambda r: r["total"], reverse=True)
    return rows


def build_provider(card: ModelCard):
    """Instantiate the right concrete provider for a chosen model card."""
    if card.provider == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(card.model)
    if card.provider == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(card.model)
    # open-weights / google would slot in here (vLLM client, Vertex, Bedrock...).
    from .mock import MockProvider
    return MockProvider(card.model)
