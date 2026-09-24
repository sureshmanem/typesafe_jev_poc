"""Deterministic business policy over Jev's typed answers.

Jev tells us *what* it sees and *how sure* it is. This module decides what to
do about it. Everything here is ordinary, testable code: thresholds scale with
the cost of a wrong decision (see docs.typesafe.ai/confidence), and the facts
Jev is weak at (dates, money, arithmetic) are handled here, not by the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any

from .questions import FRAUD_SIGNALS
from .response import ClaimTriageResponse

# Thresholds. Tune these against labelled historical claims before production.
MIN_TYPE_CONFIDENCE = 0.4        # below this Jev doesn't know what the claim is
FAST_TRACK_TYPE_CONFIDENCE = 0.7  # auto-paying money needs a much clearer read
FAST_TRACK_SEVERITY_CONFIDENCE = 0.6
FAST_TRACK_MAX_SEVERITY = 0.8     # score is 0..3; below ~1 means "minor"
FAST_TRACK_MAX_AMOUNT = 2_500
FAST_TRACK_MAX_FRAUD = 0.2
SIU_FRAUD_THRESHOLD = 0.5
MIN_COVERAGE = 0.3
SENIOR_SEVERITY = 2.0             # "major" or worse
INJURY_THRESHOLD = 0.5
PRIORITY_DISTRESS = 1.5           # between "anxious" and "highly distressed"

NEW_POLICY_DAYS = 30
LATE_REPORT_DAYS = 30
NEW_POLICY_WEIGHT = 0.3
LATE_REPORT_WEIGHT = 0.15


class Route(str, Enum):
    FAST_TRACK = "fast_track"                 # auto-approve, pay without an adjuster
    BELOW_DEDUCTIBLE = "below_deductible"     # tell the claimant, no payout expected
    STANDARD_ADJUSTER = "standard_adjuster"
    SENIOR_ADJUSTER = "senior_adjuster"       # injuries, liability, big losses
    COVERAGE_REVIEW = "coverage_review"       # loss may not be covered by the policy
    SIU_REVIEW = "siu_review"                 # special investigations unit
    HUMAN_TRIAGE = "human_triage"             # model unsure; a person classifies it


@dataclass
class Decision:
    claim_id: str
    route: Route
    claim_type: str
    type_confidence: float
    severity: float
    fraud_score: float
    priority: bool
    reasons: list[str] = field(default_factory=list)


def jev_state(claim: dict[str, Any]) -> dict[str, Any]:
    """What we send to Jev: only the text it needs to read.

    Amounts and dates are left out on purpose; the model cannot compare them
    reliably and they would only add noise.
    """
    return {
        "narrative": claim["narrative"],
        "policy": {"coverages": claim["policy"]["coverages"]},
    }


def rule_signals(claim: dict[str, Any]) -> dict[str, float]:
    """Fraud signals that are facts, computed exactly in code."""
    policy = claim["policy"]
    incident = date.fromisoformat(claim["incident_date"])
    reported = date.fromisoformat(claim["reported_date"])
    started = date.fromisoformat(policy["start_date"])
    signals: dict[str, float] = {}
    if (incident - started).days < NEW_POLICY_DAYS:
        signals["new_policy"] = NEW_POLICY_WEIGHT
    if (reported - incident).days > LATE_REPORT_DAYS:
        signals["late_report"] = LATE_REPORT_WEIGHT
    return signals


def fraud_score(r: ClaimTriageResponse, rules: dict[str, float]) -> float:
    """Noisy-OR over weighted signals: any strong signal alone can raise the
    score, and several weak ones compound, but it never exceeds 1."""
    keep = 1.0
    for key, (_text, weight) in FRAUD_SIGNALS.items():
        keep *= 1 - weight * getattr(r, key).noul
    for weight in rules.values():
        keep *= 1 - weight
    return round(1 - keep, 3)


def decide(claim: dict[str, Any], r: ClaimTriageResponse) -> Decision:
    ctype = r.claim_type
    severity = r.severity
    injury = r.injury_reported.noul
    coverage = r.coverage_match.noul
    rules = rule_signals(claim)
    fraud = fraud_score(r, rules)
    amount = claim["claimed_amount"]
    deductible = claim["policy"]["deductible"]

    def done(route: Route, *reasons: str) -> Decision:
        return Decision(
            claim_id=claim["id"],
            route=route,
            claim_type=ctype.choice,
            type_confidence=round(ctype.confidence, 3),
            severity=round(severity.score, 2),
            fraud_score=fraud,
            priority=r.claimant_distress.score >= PRIORITY_DISTRESS,
            reasons=list(reasons),
        )

    # Checked in order of how costly a wrong decision would be.
    if ctype.confidence < MIN_TYPE_CONFIDENCE:
        top = sorted(ctype.probabilities.items(), key=lambda kv: -kv[1])[:2]
        return done(
            Route.HUMAN_TRIAGE,
            f"claim type unclear (confidence {ctype.confidence:.2f}): "
            + " vs ".join(f"{k} {v:.0%}" for k, v in top),
        )

    if fraud >= SIU_FRAUD_THRESHOLD:
        flags = [k.removeprefix("fraud_") for k in FRAUD_SIGNALS if getattr(r, k).noul >= 0.5]
        return done(Route.SIU_REVIEW, f"fraud score {fraud:.2f}", *flags, *rules)

    # Confidence says how sure Jev is of its label, not how clear the claim is:
    # a confident "other" means "I'm sure this fits none of the types".
    if ctype.choice == "other":
        return done(Route.HUMAN_TRIAGE, f"claim fits no known type (other, confidence {ctype.confidence:.2f})")

    if coverage < MIN_COVERAGE:
        return done(
            Route.COVERAGE_REVIEW,
            f"loss may not match policy coverages (p={coverage:.2f})",
        )

    if amount <= deductible:
        return done(Route.BELOW_DEDUCTIBLE, f"claimed ${amount:,} <= deductible ${deductible:,}")

    senior = []
    if injury >= INJURY_THRESHOLD:
        senior.append(f"injury reported (p={injury:.2f})")
    if severity.score >= SENIOR_SEVERITY:
        senior.append(f"severity {severity.score:.2f} ({severity.legend[round(severity.score)].split(':')[0]})")
    if ctype.choice == "liability":
        senior.append("third-party liability")
    if senior:
        return done(Route.SENIOR_ADJUSTER, *senior)

    blockers = []
    if ctype.confidence < FAST_TRACK_TYPE_CONFIDENCE:
        blockers.append(f"type confidence {ctype.confidence:.2f} < {FAST_TRACK_TYPE_CONFIDENCE}")
    if severity.score > FAST_TRACK_MAX_SEVERITY:
        blockers.append(f"severity {severity.score:.2f} > {FAST_TRACK_MAX_SEVERITY}")
    if severity.confidence < FAST_TRACK_SEVERITY_CONFIDENCE:
        blockers.append(f"severity confidence {severity.confidence:.2f}")
    if injury >= 0.2:
        blockers.append(f"possible injury (p={injury:.2f})")
    if coverage < 0.8:
        blockers.append(f"coverage not certain (p={coverage:.2f})")
    if fraud >= FAST_TRACK_MAX_FRAUD:
        blockers.append(f"fraud score {fraud:.2f}")
    if amount > FAST_TRACK_MAX_AMOUNT:
        blockers.append(f"amount ${amount:,} > ${FAST_TRACK_MAX_AMOUNT:,}")

    if not blockers:
        return done(Route.FAST_TRACK, "minor, covered, low risk, clear read")
    return done(Route.STANDARD_ADJUSTER, *blockers)

