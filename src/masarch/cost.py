"""Concrete token and USD cost estimator for multi-agent blueprints.

Uses a curated 2026 per-1M-token pricing table (input / output USD) and models
task-level context, handoff fan-out, and review-loop iterations so teams see
both relative token overhead and realistic dollar ranges per milestone.
"""
from __future__ import annotations

import re
from typing import Any

from .models import Agent, Assignment, Level, NormalizedSpec

# Curated 2026 reference pricing (USD per 1M input / output tokens).
# Order matters: more specific substrings match before generic vendor families.
MODEL_PRICING_USD_PER_1M: list[tuple[str, tuple[float, float]]] = [
    (r"ollama|vllm|lm ?studio|local", (0.0, 0.0)),
    (r"opus|mythos", (15.0, 75.0)),
    (r"haiku", (0.80, 4.00)),
    (r"sonnet|claude", (3.00, 15.00)),
    (r"o1-pro|o3-pro|gpt-?5-pro", (15.0, 60.0)),
    (r"gpt-?\d[\w.]*-?nano", (0.10, 0.40)),
    (r"gpt-?\d[\w.]*-?mini|o3-mini|o4-mini", (0.40, 1.60)),
    (r"\bo[134]\b|gpt-?5|codex", (2.50, 10.00)),
    (r"gpt-?4", (2.00, 8.00)),
    (r"gemini[\w.\- ]*flash[- ]?lite", (0.08, 0.30)),
    (r"gemini[\w.\- ]*flash", (0.15, 0.60)),
    (r"gemini[\w.\- ]*(pro|ultra|carbon)", (1.25, 10.00)),
    (r"gemini", (0.50, 2.50)),
    (r"deepseek|qwen|kimi|glm|mistral|llama|gemma|phi", (0.25, 0.90)),
]

TIER_FALLBACK_USD_PER_1M: dict[Level, tuple[float, float]] = {
    Level.LOW: (0.20, 0.80),
    Level.MEDIUM: (2.00, 8.00),
    Level.HIGH: (10.00, 45.00),
}


def price_per_1m(agent: Agent | None) -> tuple[float, float]:
    """Return ``(input_usd_per_1m, output_usd_per_1m)`` for ``agent``."""
    if agent is None:
        return TIER_FALLBACK_USD_PER_1M[Level.MEDIUM]
    if agent.kind == "human":
        return (0.0, 0.0)
    if agent.provider == "local":
        return (0.0, 0.0)
    probe = f"{agent.name} {agent.model}".lower()
    for pat, rates in MODEL_PRICING_USD_PER_1M:
        if re.search(pat, probe):
            return rates
    return TIER_FALLBACK_USD_PER_1M.get(agent.cost_tier, (2.00, 8.00))


def _role_tokens_per_task(
    assignment: Assignment,
    arch: str,
    overlays: list[str],
    n_tasks: int,
) -> tuple[int, int]:
    """Estimate ``(input_tokens, output_tokens)`` consumed by a role across a milestone."""
    role = assignment.role
    has_review = "generator_verifier" in overlays
    review_mult = 1.6 if has_review else 1.0  # ~1.6 average rounds when capped at 2
    ensemble_mult = 2.0 if ("ensemble" in overlays and role.writes) else 1.0

    if role.key in ("orchestrator", "pm_architect", "synthesizer"):
        # Runs per milestone decomposition + synthesis checkpoints across tasks
        in_tok = 6_000 + n_tasks * 3_500
        out_tok = 2_000 + n_tasks * 900
    elif "review" in role.key or "qa" in role.key:
        # Clean-context reviewer sees only diff + SPEC per task (bounded context!)
        in_tok = int(n_tasks * 5_500 * review_mult)
        out_tok = int(n_tasks * 1_100 * review_mult)
    elif "security" in role.key:
        in_tok = n_tasks * 6_000
        out_tok = n_tasks * 1_200
    elif role.writes:
        # Writer agents carry file context, tool loops, and revision passes
        arch_ctx = 1.25 if arch == "hierarchical" else 1.0
        in_tok = int(n_tasks * 18_000 * review_mult * ensemble_mult * arch_ctx)
        out_tok = int(n_tasks * 4_200 * review_mult * ensemble_mult)
    elif "test" in role.key:
        in_tok = n_tasks * 4_500
        out_tok = n_tasks * 900
    else:
        # Read-only researchers / scouts
        in_tok = n_tasks * 7_500 * max(1, role.count)
        out_tok = n_tasks * 1_400 * max(1, role.count)

    return in_tok, out_tok


def estimate_cost_details(
    arch: str,
    overlays: list[str],
    assignments: list[Assignment],
    spec: NormalizedSpec | None = None,
) -> dict[str, Any]:
    """Compute relative multiplier, concrete token budget, and USD milestone range."""
    base_mult = {
        "single_agent": 1.5,
        "sequential_pipeline": 4.0,
        "orchestrator_worker": 7.0,
        "hierarchical": 12.0,
        "swarm": 15.0,
    }.get(arch, 5.0)
    if "generator_verifier" in overlays:
        base_mult += 1.5
    if "ensemble" in overlays:
        base_mult *= 2.0

    n_tasks = max(2, min(12, len(spec.features) if (spec and spec.features) else 5))

    role_breakdown: list[dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_usd = 0.0

    for a in assignments:
        in_tok, out_tok = _role_tokens_per_task(a, arch, overlays, n_tasks)
        in_rate, out_rate = price_per_1m(a.agent)
        usd = (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate
        total_in += in_tok
        total_out += out_tok
        total_usd += usd
        role_breakdown.append({
            "role": a.role.key,
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "Unassigned",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "estimated_usd": round(usd, 4),
        })

    low_usd = round(total_usd * 0.7, 2)
    high_usd = round(total_usd * 1.45, 2)
    if total_usd == 0.0:
        usd_range = "$0.00 (local/human roster)"
    elif high_usd < 0.05:
        usd_range = "<$0.05"
    else:
        usd_range = f"${low_usd:.2f}–${high_usd:.2f}"

    high_cost_roles = [a.role.title for a in assignments if a.agent and a.agent.cost_tier == Level.HIGH]
    low_cost_roles = [a.role.title for a in assignments if a.agent and a.agent.cost_tier == Level.LOW]
    tips: list[str] = []
    if high_cost_roles and low_cost_roles:
        tips.append(f"Use expensive frontier models only for: {', '.join(high_cost_roles[:3])}.")
        tips.append(f"Offload high-volume steps to low-cost models: {', '.join(low_cost_roles[:3])}.")
    elif high_cost_roles:
        tips.append("All roles currently use mid/high-cost models; add a low-cost model (e.g. Flash/Mini/Haiku) for research & test runs.")
    if "generator_verifier" in overlays:
        tips.append("Cap review loops at 2 iterations to prevent unbounded token burn.")
    if "router" in overlays:
        tips.append("Enable prompt caching on SPEC.md and PLAN.md (~60–80% input token discount across worker turns).")

    return {
        "relative_token_multiplier": f"~{base_mult:.1f}x single-agent chat",
        "assumed_tasks_per_milestone": n_tasks,
        "estimated_input_tokens": total_in,
        "estimated_output_tokens": total_out,
        "estimated_total_tokens": total_in + total_out,
        "estimated_milestone_usd_range": usd_range,
        "estimated_milestone_usd_mid": round(total_usd, 3),
        "role_breakdown": role_breakdown,
        "high_cost_roles": high_cost_roles,
        "low_cost_roles": low_cost_roles,
        "routing_tips": tips,
    }


__all__ = ["MODEL_PRICING_USD_PER_1M", "estimate_cost_details", "price_per_1m"]
