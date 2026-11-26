"""Price tables and spend guards. Update these constants if the providers change their prices."""
from __future__ import annotations

# DeepInfra, USD per 1M tokens (input, output). Checked Nov 2026.
VLM_PRICES_USD_PER_M: dict[str, tuple[float, float]] = {
    "Qwen/Qwen3-VL-30B-A3B-Instruct": (0.15, 0.60),
    "inclusionAI/Ling-3.0-flash-VL": (0.06, 0.18),
    "Qwen/Qwen3-VL-235B-A22B-Instruct": (0.20, 0.88),
}

# silentflow/carousell-scraper, Free-plan price per 1,000 listings. Confirm on the actor's pricing tab.
ACTOR_PRICE_PER_1000_USD = 6.90


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """None if the model isn't in the table (so callers never print a made-up number)."""
    price = VLM_PRICES_USD_PER_M.get(model)
    if price is None:
        return None
    return (prompt_tokens * price[0] + completion_tokens * price[1]) / 1_000_000


def apify_run_cap_usd(max_items: int, ceiling: float) -> float:
    """Per-run spend cap: expected cost + 25% + a small start-fee allowance, never above `ceiling`."""
    expected = max_items * ACTOR_PRICE_PER_1000_USD / 1000
    return round(min(expected * 1.25 + 0.05, ceiling), 2)
