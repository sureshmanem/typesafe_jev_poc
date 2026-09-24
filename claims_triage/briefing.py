"""System Two: Claude drafts an adjuster briefing for the few claims that need one.

Jev (System One) makes a fast, cheap, typed decision on *every* claim. Only the
claims routed to SIU or a senior adjuster, where a person will spend real time,
get a written briefing from Claude. That keeps the expensive, slow model off
the hot path and gives it Jev's signals plus the policy's reasons as context.

Backends: ANTHROPIC_API_KEY (direct, `claude-opus-5`) wins; otherwise
OPENROUTER_API_KEY through OpenRouter's Anthropic-compatible endpoint
(`anthropic/claude-opus-5`). CLAUDE_MODEL overrides the model id.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass

import anthropic

from .pipeline import OPENROUTER_BASE_URL, Result
from .policy import Route, rule_signals
from .questions import FRAUD_SIGNALS

BRIEF_ROUTES = {Route.SIU_REVIEW, Route.SENIOR_ADJUSTER}
PRICE_IN, PRICE_OUT = 5.0, 25.0  # USD per million tokens, Claude Opus 5

SYSTEM = """You write briefings for insurance claims adjusters. An automated triage \
system has already routed the claim; your briefing is what the adjuster reads \
before picking up the file.

You receive the claim record, the triage model's signals (probabilities from a \
fast classifier, not findings), and the routing reasons. Write a briefing in \
Markdown with these sections:

**Summary**: two sentences: what happened and why this claim was routed here.
**Key facts**: the facts from the claim record that matter for this route.
**Signals to verify**: each triage signal that drove the routing, stated as \
something to check, with its probability.
**First steps**: three to five concrete actions, in order.
**Questions for the claimant**: two to four questions.

Only use facts present in the input. If something important is missing, say it \
is missing rather than assuming it. For fraud (SIU) routes, stay neutral: \
describe indicators, never accuse the claimant. Keep the whole briefing under \
250 words."""


@dataclass
class Briefing:
    claim_id: str
    text: str
    input_tokens: int
    output_tokens: int

    @property
    def cost(self) -> float:
        return (self.input_tokens * PRICE_IN + self.output_tokens * PRICE_OUT) / 1e6


def claude_backend() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return "anthropic"
    if os.environ.get("OPENROUTER_API_KEY", "").strip():
        return "openrouter"
    return None


def claude_model() -> str:
    default = "claude-opus-5" if claude_backend() == "anthropic" else "anthropic/claude-opus-5"
    return os.environ.get("CLAUDE_MODEL", "").strip() or default


def make_claude_client() -> anthropic.AsyncAnthropic:
    if claude_backend() == "anthropic":
        return anthropic.AsyncAnthropic()
    # OpenRouter accepts the Anthropic Messages API; its key goes in the
    # Authorization: Bearer header, which the SDK sends for auth_token.
    return anthropic.AsyncAnthropic(
        api_key=None,
        auth_token=os.environ["OPENROUTER_API_KEY"].strip(),
        base_url=OPENROUTER_BASE_URL,
    )


def brief_input(result: Result) -> str:
    """The user message: claim record, Jev's signals, and the routing decision."""
    c, r, d = result.claim, result.response, result.decision
    signals = {
        "claim_type": {"choice": r.claim_type.choice, "confidence": round(r.claim_type.confidence, 2)},
        "severity": {"score_0_to_3": round(r.severity.score, 2), "level": r.severity.legend[round(r.severity.score)]},
        "claimant_distress": {"score_0_to_2": round(r.claimant_distress.score, 2)},
        "injury_reported": round(r.injury_reported.noul, 2),
        "coverage_match": round(r.coverage_match.noul, 2),
        **{key: {"question": text, "p": round(getattr(r, key).noul, 2)} for key, (text, _w) in FRAUD_SIGNALS.items()},
    }
    payload = {
        "claim": {k: c[k] for k in ("id", "narrative", "claimed_amount", "incident_date", "reported_date", "policy")},
        "rule_based_flags": list(rule_signals(c)),
        "triage_signals": signals,
        "decision": {"route": d.route.value, "priority": d.priority, "fraud_score": d.fraud_score, "reasons": d.reasons},
    }
    return json.dumps(payload, indent=2)


async def write_briefing(client: anthropic.AsyncAnthropic, result: Result) -> Briefing:
    response = await client.messages.create(
        model=claude_model(),
        max_tokens=4000,  # deliberately short output (<250 words asked)
        output_config={"effort": "medium"},
        system=SYSTEM,
        messages=[{"role": "user", "content": brief_input(result)}],
    )
    if response.stop_reason == "refusal":
        text = "_Briefing unavailable: the model declined this request. Review the claim manually._"
    else:
        text = "".join(block.text for block in response.content if block.type == "text").strip()
    return Briefing(result.claim["id"], text, response.usage.input_tokens, response.usage.output_tokens)


def needs_briefing(results: list[Result]) -> list[Result]:
    return [r for r in results if r.decision.route in BRIEF_ROUTES]


async def write_briefings(results: list[Result]) -> list[Briefing]:
    flagged = needs_briefing(results)
    if not flagged:
        return []
    async with make_claude_client() as client:
        return await asyncio.gather(*(write_briefing(client, r) for r in flagged))

