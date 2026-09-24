"""CLI: python -m claims_triage [--explain CLAIM_ID] [--text "narrative"] [--json]"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
from collections import Counter
from datetime import date
from pathlib import Path

import anthropic
from typesafe_sdk import TypeSafeAPIError

from .briefing import Briefing, claude_backend, claude_model, needs_briefing, write_briefings
from .pipeline import PRICE_PER_MTOK, Result, backend, triage_all
from .questions import build_questions

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLAIMS = ROOT / "data" / "claims.json"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal KEY=value loader so API keys can live in a gitignored .env file.
    Variables already set in the environment win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.removeprefix("export ").split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

ROUTE_LABEL = {
    "fast_track": "FAST TRACK",
    "below_deductible": "BELOW DEDUCT.",
    "standard_adjuster": "ADJUSTER",
    "senior_adjuster": "SENIOR ADJ.",
    "coverage_review": "COVERAGE REV.",
    "siu_review": "SIU (FRAUD)",
    "human_triage": "HUMAN TRIAGE",
}


def ad_hoc_claim(text: str) -> dict:
    today = date.today().isoformat()
    return {
        "id": "ad-hoc",
        "narrative": text,
        "claimed_amount": 1_500,
        "incident_date": today,
        "reported_date": today,
        "policy": {
            "start_date": "2024-01-01",
            "deductible": 500,
            "coverages": ["collision", "comprehensive (theft, vandalism, glass)", "water damage", "fire", "personal liability"],
        },
    }


def print_explain(result: Result) -> None:
    http = result.response.raw_http_response
    body = json.loads(http.request.content)  # exactly what the SDK sent
    print("── Request sent to POST /v1/systemone ─────────────────────────────")
    print(json.dumps(body, indent=2))
    print("\n── Typed answers ──────────────────────────────────────────────────")
    print(json.dumps(result.response.raw_http_response.json()["answers"], indent=2))
    print("\n── Decision (deterministic code in policy.py) ─────────────────────")
    d = result.decision
    print(f"route={d.route.value} priority={d.priority} fraud_score={d.fraud_score}"
          + (f" queue={d.queue!r}" if d.queue else ""))
    for reason in d.reasons:
        print(f"  - {reason}")
    if result.subtype is not None:
        print("\n── Second-level call (only because claim_type == other) ──────────")
        print(json.dumps(result.subtype.raw_http_response.json()["answers"], indent=2))


def print_table(results: list[Result]) -> None:
    print(f"{'CLAIM':<8} {'ROUTE':<14} {'TYPE (conf)':<26} {'SEV':>4} {'FRAUD':>5} {'PRI':<3}  REASONS")
    for r in results:
        d = r.decision
        ctype = f"{d.claim_type} ({d.type_confidence:.2f})"
        print(
            f"{d.claim_id:<8} {ROUTE_LABEL[d.route.value]:<14} {ctype:<26} "
            f"{d.severity:>4.1f} {d.fraud_score:>5.2f} {'!' if d.priority else '':<3}  {'; '.join(d.reasons)}{f' -> {d.queue}' if d.queue else ''}"
        )


def print_summary(results: list[Result]) -> None:
    latencies = sorted(r.latency_ms for r in results)
    tokens = sum(r.response.usage.input_tokens or 0 for r in results)
    n_questions = len(build_questions())
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
    print()
    print(f"claims: {len(results)}  questions/claim: {n_questions}  calls: {len(results)} (all questions in one pass)")
    print(f"latency ms: p50 {statistics.median(latencies):.0f}  p95 {p95:.0f}")
    print(f"input tokens: {tokens:,}  est. cost: ${tokens / 1e6 * PRICE_PER_MTOK:.6f} (output tokens are free)")
    print("routes: " + ", ".join(f"{ROUTE_LABEL[k]}={v}" for k, v in Counter(r.decision.route.value for r in results).most_common()))


def print_briefings(results: list[Result], briefings: dict[str, Briefing]) -> None:
    flagged = needs_briefing(results)
    print(f"\n── System Two: {claude_model()} briefings for {len(flagged)} of {len(results)} claims ──")
    if not flagged:
        print("no SIU or senior-adjuster claims; nothing to brief")
        return
    for r in flagged:
        b = briefings[r.claim["id"]]
        print(f"\n### {b.claim_id} → {ROUTE_LABEL[r.decision.route.value]}\n")
        print(b.text)
    jev_tokens = sum(r.response.usage.input_tokens or 0 for r in results)
    claude_cost = sum(b.cost for b in briefings.values())
    print(f"\ncost: Jev ${jev_tokens / 1e6 * PRICE_PER_MTOK:.6f} for {len(results)} decisions; "
          f"Claude ~${claude_cost:.4f} for {len(briefings)} briefings "
          f"({sum(b.output_tokens for b in briefings.values()):,} output tokens)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage insurance claims with Jev (TypeSafe System One)")
    parser.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS)
    parser.add_argument("--explain", metavar="CLAIM_ID", help="show the raw request, answers and decision for one claim")
    parser.add_argument("--text", help="triage a single ad-hoc claim narrative")
    parser.add_argument("--json", action="store_true", help="print decisions as JSON")
    parser.add_argument("--briefings", action="store_true",
                        help="have Claude draft adjuster briefings for SIU and senior-adjuster claims")
    args = parser.parse_args()
    load_dotenv()

    claims = [ad_hoc_claim(args.text)] if args.text else json.loads(args.claims.read_text())
    if args.explain:
        claims = [c for c in claims if c["id"] == args.explain]
        if not claims:
            parser.error(f"no claim with id {args.explain!r}")

    mode = {
        "typesafe": "LIVE via api.typesafe.ai",
        "openrouter": "LIVE via OpenRouter (~typesafe/jev-latest)",
        "offline": "OFFLINE SIMULATOR (set TYPESAFE_API_KEY or OPENROUTER_API_KEY for real Jev)",
    }[backend()]
    print(f"mode: {mode}\n")
    try:
        results = asyncio.run(triage_all(claims))
    except TypeSafeAPIError as error:
        raise SystemExit(f"TypeSafe API error {error.status} (request {error.request_id}): {error}")

    briefings: dict[str, Briefing] = {}
    if args.briefings:
        if claude_backend() is None:
            raise SystemExit("--briefings needs ANTHROPIC_API_KEY or OPENROUTER_API_KEY")
        try:
            briefings = {b.claim_id: b for b in asyncio.run(write_briefings(results))}
        except anthropic.APIError as error:
            raise SystemExit(f"Claude API error: {error}")

    if args.json:
        rows = [{**r.decision.__dict__, "route": r.decision.route.value} for r in results]
        for row in rows:
            if row["claim_id"] in briefings:
                row["briefing"] = briefings[row["claim_id"]].text
        print(json.dumps(rows, indent=2))
        return
    if args.explain or args.text:
        print_explain(results[0])
    else:
        print_table(results)
        print_summary(results)
    if args.briefings:
        print_briefings(results, briefings)


if __name__ == "__main__":
    main()
