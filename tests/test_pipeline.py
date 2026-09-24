"""End to end through the real SDK, with the offline simulator as its transport."""

import asyncio
import json
from pathlib import Path

import pytest

from claims_triage import pipeline
from claims_triage.policy import Route

CLAIMS = json.loads((Path(__file__).parent.parent / "data" / "claims.json").read_text())


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in ("TYPESAFE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_sdk_sends_all_questions_in_one_request():
    results = asyncio.run(pipeline.triage_all(CLAIMS[:1]))
    sent = json.loads(results[0].response.raw_http_response.request.content)
    assert sent["model"] == "jev-latest"
    assert set(sent["state"]) == {"narrative", "policy"}
    assert "claimed_amount" not in json.dumps(sent["state"])  # numbers stay in code
    assert {q["type"] for q in sent["questions"].values()} == {"choice", "score", "noul"}


def test_every_claim_gets_a_typed_decision():
    results = asyncio.run(pipeline.triage_all(CLAIMS))
    assert [r.decision.claim_id for r in results] == [c["id"] for c in CLAIMS]
    for r in results:
        probs = r.response.claim_type.probabilities
        assert abs(sum(probs.values()) - 1) < 1e-3
        assert r.response.claim_type.choice in probs
        assert 0 <= r.response.severity.score <= 3


def test_sample_set_exercises_the_main_routes():
    routes = {r.decision.route for r in asyncio.run(pipeline.triage_all(CLAIMS))}
    assert {Route.FAST_TRACK, Route.SIU_REVIEW, Route.SENIOR_ADJUSTER, Route.HUMAN_TRIAGE} <= routes


def test_openrouter_key_selects_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    assert pipeline.backend() == "openrouter"
    monkeypatch.setenv("TYPESAFE_API_KEY", "sk-test")
    assert pipeline.backend() == "typesafe"


def test_second_level_call_only_for_other():
    results = asyncio.run(pipeline.triage_all(CLAIMS))
    for r in results:
        assert (r.subtype is not None) == (r.response.claim_type.choice == "other")
    c1009 = next(r for r in results if r.claim["id"] == "C-1009")
    assert c1009.subtype.choices["other_subtype"].choice == "not_enough_information"
    assert c1009.decision.queue == "call claimant for details"
