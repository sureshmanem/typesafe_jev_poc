"""System Two briefing step, with a stub Claude client (no network)."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from claims_triage import briefing, pipeline
from claims_triage.policy import Route

CLAIMS = json.loads((Path(__file__).parent.parent / "data" / "claims.json").read_text())


class StubMessages:
    def __init__(self, stop_reason="end_turn"):
        self.calls = []
        self.stop_reason = stop_reason

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="text", text="**Summary** stub")],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=400),
        )


@pytest.fixture(scope="module")
def results():
    mp = pytest.MonkeyPatch()
    for name in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY"):
        mp.delenv(name, raising=False)
    try:
        return asyncio.run(pipeline.triage_all(CLAIMS))
    finally:
        mp.undo()


def test_only_siu_and_senior_claims_are_briefed(results):
    flagged = briefing.needs_briefing(results)
    assert flagged
    assert {r.decision.route for r in flagged} <= {Route.SIU_REVIEW, Route.SENIOR_ADJUSTER}
    assert len(flagged) < len(results)


def test_briefing_input_carries_signals_and_reasons(results):
    r = briefing.needs_briefing(results)[0]
    payload = json.loads(briefing.brief_input(r))
    assert payload["claim"]["narrative"] == r.claim["narrative"]
    assert payload["decision"]["route"] == r.decision.route.value
    assert payload["decision"]["reasons"] == r.decision.reasons
    assert "fraud_payment_pressure" in payload["triage_signals"]


def test_write_briefing_request_and_cost(results):
    stub = StubMessages()
    b = asyncio.run(briefing.write_briefing(SimpleNamespace(messages=stub), briefing.needs_briefing(results)[0]))
    call = stub.calls[0]
    assert call["system"] == briefing.SYSTEM
    assert call["output_config"] == {"effort": "medium"}
    assert b.text == "**Summary** stub"
    assert b.cost == pytest.approx((1000 * 5 + 400 * 25) / 1e6)


def test_refusal_is_surfaced_not_hidden(results):
    stub = StubMessages(stop_reason="refusal")
    b = asyncio.run(briefing.write_briefing(SimpleNamespace(messages=stub), briefing.needs_briefing(results)[0]))
    assert "declined" in b.text


def test_backend_selection(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert (briefing.claude_backend(), briefing.claude_model()) == ("openrouter", "anthropic/claude-opus-5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert (briefing.claude_backend(), briefing.claude_model()) == ("anthropic", "claude-opus-5")
