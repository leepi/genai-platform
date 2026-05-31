"""Model routing demo: show how the same framework picks different models as
constraints change (cost ceiling, residency, latency SLA, capability floor).

    python -m examples.run_router
"""
from genai_platform.providers.router import RoutingRequest, route

SCENARIOS = {
    "cheap high-volume classification": RoutingRequest(
        min_capability=3, max_cost_per_mtok=1.0, max_latency_ms=700, needs_tool_use=False
    ),
    "complex agent, EU data residency": RoutingRequest(
        min_capability=5, residency="eu", needs_tool_use=True
    ),
    "on-prem only (regulated)": RoutingRequest(
        min_capability=4, residency="on-prem"
    ),
    "latency-critical, quality matters": RoutingRequest(
        min_capability=3, max_latency_ms=650,
        weights={"capability": 0.25, "cost": 0.15, "latency": 0.5, "eval": 0.1},
    ),
}


def main() -> None:
    for name, req in SCENARIOS.items():
        print(f"\n=== {name}")
        try:
            d = route(req)
            print(f"CHOSEN : {d.chosen.key} ({d.chosen.provider}/{d.chosen.model})  "
                  f"score={d.score}")
            print(f"RANKED : {d.considered}")
            if d.rejected:
                print(f"REJECTED: {d.rejected}")
        except ValueError as e:
            print(f"NO MATCH: {e}")


if __name__ == "__main__":
    main()
