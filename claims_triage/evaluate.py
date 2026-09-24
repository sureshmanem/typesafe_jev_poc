"""Evaluate Jev + routing policy against labelled claims, and tune thresholds.

    python -m claims_triage.evaluate                # score current thresholds
    python -m claims_triage.evaluate --sweep        # also sweep each threshold
    python -m claims_triage.evaluate --refresh      # re-query Jev instead of using the cache

Jev is called once per claim and the raw answers are cached under data/cache/.
Because every routing decision is plain code over those answers, thresholds can
then be swept offline, instantly and for free.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from typesafe_sdk import ChoiceAnswer, SystemOneResponse

from .__main__ import ROOT, load_dotenv
from .pipeline import backend, classify_other, make_client, model_id, triage_all
from .policy import DEFAULT_THRESHOLDS, Route, Thresholds, decide, fraud_score, rule_signals
from .response import ClaimTriageResponse, response_from_json

DEFAULT_DATA = ROOT / "data" / "labelled_claims.json"
CACHE_DIR = ROOT / "data" / "cache"

# Mistakes that cost real money or harm, weighted above ordinary misroutes.
# (label, predicted) -> why it matters. Anything else wrong costs 1.
COSTLY = {
    "paid_wrongly": "fast-tracked a claim that needed a person",
    "missed_fraud": "fraud case not sent to SIU",
    "missed_senior": "injury/major/liability claim sent to a junior or auto path",
}
COSTLY_WEIGHT = 5

# One-at-a-time sweep grid: threshold field -> candidate values.
SWEEP: dict[str, list[float]] = {
    "min_type_confidence": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    "fast_track_type_confidence": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
    "fast_track_max_severity": [0.4, 0.6, 0.8, 1.0, 1.2],
    "siu_fraud": [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6],
    "min_coverage": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    "senior_severity": [1.5, 1.75, 2.0, 2.25, 2.5],
    "injury": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
}


def cache_path(model: str) -> Path:
    return CACHE_DIR / f"{backend()}-{re.sub(r'[^A-Za-z0-9.-]+', '_', model)}.json"


OTHER_SUFFIX = "#other"  # cache key suffix for the second-level "other" call


async def fetch_answers(claims: list[dict[str, Any]]) -> dict[str, dict]:
    cached = {}
    for r in await triage_all(claims):
        cached[r.claim["id"]] = r.response.raw_http_response.json()
        if r.subtype is not None:
            cached[r.claim["id"] + OTHER_SUFFIX] = r.subtype.raw_http_response.json()
    return cached


async def fetch_others(claims: list[dict[str, Any]]) -> dict[str, dict]:
    async with make_client() as client:
        responses = await asyncio.gather(*(classify_other(client, c) for c in claims))
    return {c["id"] + OTHER_SUFFIX: r.raw_http_response.json() for c, r in zip(claims, responses)}


def load_answers(
    claims: list[dict[str, Any]], refresh: bool
) -> tuple[dict[str, ClaimTriageResponse], dict[str, ChoiceAnswer], str]:
    """First-level answers per claim, plus second-level sub-type answers for
    the claims Jev called "other". Both are cached; only gaps are queried."""
    path = cache_path(model_id())
    cached: dict[str, dict] = {} if refresh or not path.exists() else json.loads(path.read_text())
    dirty = False
    missing = [c for c in claims if c["id"] not in cached]
    if missing:
        print(f"querying Jev for {len(missing)} claims ({backend()}) ...")
        cached.update(asyncio.run(fetch_answers(missing)))
        dirty = True
    answers = {c["id"]: response_from_json(cached[c["id"]]) for c in claims}
    no_sub = [c for c in claims if answers[c["id"]].claim_type.choice == "other" and c["id"] + OTHER_SUFFIX not in cached]
    if no_sub:
        print(f"querying Jev sub-types for {len(no_sub)} 'other' claims ...")
        cached.update(asyncio.run(fetch_others(no_sub)))
        dirty = True
    if dirty:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cached, indent=1))
    others = {
        c["id"]: SystemOneResponse.model_validate(cached[c["id"] + OTHER_SUFFIX]).choices["other_subtype"]
        for c in claims if c["id"] + OTHER_SUFFIX in cached
    }
    return answers, others, str(path.relative_to(ROOT))


def classify_error(label: str, pred: str) -> str | None:
    if label == pred:
        return None
    if pred == Route.FAST_TRACK.value:
        return "paid_wrongly"
    if label == Route.SIU_REVIEW.value:
        return "missed_fraud"
    if label == Route.SENIOR_ADJUSTER.value and pred in {
        Route.FAST_TRACK.value, Route.STANDARD_ADJUSTER.value, Route.BELOW_DEDUCTIBLE.value,
    }:
        return "missed_senior"
    return "misroute"


def score_routes(claims, answers, others, t: Thresholds) -> dict[str, Any]:
    rows = []
    for c in claims:
        pred = decide(c, answers[c["id"]], t, other=others.get(c["id"])).route.value
        rows.append((c, pred, classify_error(c["labels"]["route"], pred)))
    errors = Counter(kind for _, _, kind in rows if kind)
    cost = sum(COSTLY_WEIGHT if k in COSTLY else 1 for _, _, k in rows if k)
    return {
        "accuracy": sum(1 for _, _, k in rows if not k) / len(rows),
        "costly": sum(v for k, v in errors.items() if k in COSTLY),
        "cost": cost,
        "errors": errors,
        "rows": rows,
    }


def binary_report(name: str, pairs: list[tuple[float, bool]], threshold: float) -> str:
    tp = sum(1 for p, y in pairs if p >= threshold and y)
    fp = sum(1 for p, y in pairs if p >= threshold and not y)
    fn = sum(1 for p, y in pairs if p < threshold and y)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    # Separation: how cleanly the probabilities split positives from negatives
    # (fraction of positive/negative pairs ranked correctly, i.e. ROC AUC).
    pos = [p for p, y in pairs if y]
    neg = [p for p, y in pairs if not y]
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)) if pos and neg else float("nan")
    return f"{name:<14} @{threshold:<5} precision {precision:.2f}  recall {recall:.2f}  AUC {auc:.2f}  (positives {len(pos)}/{len(pairs)})"


def print_report(claims, answers, others, t: Thresholds) -> None:
    n = len(claims)
    type_hits = sum(1 for c in claims if answers[c["id"]].claim_type.choice == c["labels"]["claim_type"])
    print(f"claim_type accuracy: {type_hits}/{n} = {type_hits / n:.0%}")
    for c in claims:
        got = answers[c["id"]].claim_type
        if got.choice != c["labels"]["claim_type"]:
            print(f"  {c['id']}: expected {c['labels']['claim_type']}, got {got.choice} ({got.confidence:.2f})")

    print()
    print(binary_report("injury", [(answers[c["id"]].injury_reported.noul, c["labels"]["injury"]) for c in claims], t.injury))
    fraud_pairs = [(fraud_score(answers[c["id"]], rule_signals(c)), c["labels"]["fraud"]) for c in claims]
    print(binary_report("fraud score", fraud_pairs, t.siu_fraud))

    sub_labelled = [c for c in claims if "other_subtype" in c["labels"]]
    if sub_labelled:
        hits = sum(1 for c in sub_labelled if c["id"] in others and others[c["id"]].choice == c["labels"]["other_subtype"])
        print(f"other_subtype accuracy (second-level call): {hits}/{len(sub_labelled)}")
        for c in sub_labelled:
            got = others.get(c["id"])
            if got is None or got.choice != c["labels"]["other_subtype"]:
                shown = f"{got.choice} ({got.confidence:.2f})" if got else "not asked (first pass was not 'other')"
                print(f"  {c['id']}: expected {c['labels']['other_subtype']}, got {shown}")

    s = score_routes(claims, answers, others, t)
    print(f"\nroute accuracy: {s['accuracy']:.0%}   costly errors: {s['costly']}   weighted cost: {s['cost']}")
    labels = [r.value for r in Route]
    print("\nconfusion (rows = label, cols = predicted)")
    short = {r: r.split("_")[0][:6] for r in labels}
    print(f"{'':<18}" + "".join(f"{short[p]:>7}" for p in labels))
    for lab in labels:
        counts = Counter(pred for c, pred, _ in s["rows"] if c["labels"]["route"] == lab)
        print(f"{lab:<18}" + "".join(f"{counts.get(p, 0) or '.':>7}" for p in labels))

    wrong = [(c, pred, k) for c, pred, k in s["rows"] if k]
    if wrong:
        print("\nmisroutes")
        for c, pred, kind in wrong:
            d = decide(c, answers[c["id"]], t, other=others.get(c["id"]))
            tag = f"[{kind.upper()}]" if kind in COSTLY else ""
            print(f"  {c['id']} {c['labels']['route']} -> {pred} {tag}  {'; '.join(d.reasons)}")
            print(f"      \"{c['narrative'][:90]}\"")


def sweep(claims, answers, others, base: Thresholds) -> Thresholds:
    """Vary one threshold at a time. Prefer zero costly errors, then lowest
    weighted cost, then the value closest to the current default."""
    best = base
    print("\nthreshold sweep (one at a time; * = current, > = best)")
    for name, values in SWEEP.items():
        current = getattr(base, name)
        results = [(v, score_routes(claims, answers, others, replace(base, **{name: v}))) for v in values]
        chosen = min(results, key=lambda vr: (vr[1]["costly"], vr[1]["cost"], abs(vr[0] - current)))[0]
        cells = []
        for v, s in results:
            mark = ">" if v == chosen else "*" if v == current else " "
            cells.append(f"{mark}{v:g}: {s['accuracy']:.0%}/{s['costly']}")
        print(f"  {name:<28} " + "  ".join(cells))
        best = replace(best, **{name: chosen})
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and re-query Jev")
    parser.add_argument("--sweep", action="store_true", help="sweep thresholds and suggest better values")
    args = parser.parse_args()
    load_dotenv()

    claims = json.loads(args.data.read_text())
    answers, others, cache = load_answers(claims, args.refresh)
    print(f"backend: {backend()}   answers: {cache}   claims: {len(claims)}\n")
    print_report(claims, answers, others, DEFAULT_THRESHOLDS)

    if args.sweep:
        tuned = sweep(claims, answers, others, DEFAULT_THRESHOLDS)
        before = score_routes(claims, answers, others, DEFAULT_THRESHOLDS)
        after = score_routes(claims, answers, others, tuned)
        changed = {f.name: getattr(tuned, f.name) for f in fields(Thresholds) if getattr(tuned, f.name) != getattr(DEFAULT_THRESHOLDS, f.name)}
        print(f"\ncombined: accuracy {before['accuracy']:.0%} -> {after['accuracy']:.0%}, "
              f"costly {before['costly']} -> {after['costly']}, cost {before['cost']} -> {after['cost']}")
        print(f"suggested changes: {changed or 'none'}")
        print("(tuned on the same claims it is scored on: expect optimism; confirm on held-out data)")


if __name__ == "__main__":
    main()
