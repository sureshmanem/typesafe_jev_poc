# Jev POC: insurance claim triage with a System One model

A proof of concept for learning how TypeSafe AI's **Jev** works by building
something real with it: triaging insurance claims when they are first reported
(first notice of loss, FNOL).

## What Jev is (in one paragraph)

Jev is a non-autoregressive "System One" model. You don't prompt it for text.
You send it a `state` (text or JSON) and a map of **typed questions**. It answers
all of them in **one parallel pass** (70–500 ms). Each answer is a typed value
with a probability distribution, so it can't come back malformed. There are three
primitives:

| Primitive | Asks                           | Returns                                     |
| --------- | ------------------------------ | ------------------------------------------- |
| `Choice`  | pick one of N options          | `choice`, `probabilities`, `confidence`      |
| `Score`   | where on an ordered rubric?    | `score` (can fall between levels), `probabilities`, `confidence` |
| `Noul`    | is this statement true?        | `noul`, a probability from 0 to 1            |

Price: $0.042 per million input tokens, and output is free. Jev is weak at
arithmetic, ordering dates and writing prose, so those stay in your code or go to an LLM.

## The use case

Each claim is sent to Jev once with 9 questions:

```
state = { narrative, policy.coverages }            <- text only, no numbers/dates
  ├─ claim_type          Choice  (6 claim types)
  ├─ severity            Score   (minor → catastrophic)
  ├─ claimant_distress   Score   (calm → panicking)
  ├─ injury_reported     Noul
  ├─ coverage_match      Noul    (structured instructions reference `policy.coverages`)
  └─ fraud_* x4          Noul    (fan-out of narrow red-flag questions)
          │
          ▼  typed answers + confidence
policy.py (plain, testable code)
  • fraud score = noisy-OR of the weighted Jev fraud answers + code facts (new policy, late report)
  • thresholds scale with the cost of a wrong decision (confidence-gated routing)
          │
          ▼
FAST_TRACK | BELOW_DEDUCTIBLE | STANDARD_ADJUSTER | SENIOR_ADJUSTER
COVERAGE_REVIEW | SIU_REVIEW | HUMAN_TRIAGE   (+ priority flag, + reasons)
          │                               │
          │                               └─ if claim_type == other: 2nd Jev call,
          │                                  Choice other_subtype -> which human desk
          │
          ▼  only SIU_REVIEW and SENIOR_ADJUSTER (--briefings)
briefing.py: System Two, Claude Opus 5 drafts the adjuster briefing
```

The main pattern: **Jev reports what it sees and how sure it is; your code
decides what to do.** Auto-paying a claim (FAST_TRACK) needs type confidence of
at least 0.7. Anything under 0.4 goes to a human, whatever the other answers say.

## Setup

Requires Python 3.10+.

```bash
cd jev_poc
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env        # then add your key (see below)
```

### API key

The POC picks a backend from the environment, or from `.env` at the repo root.
`.env` is gitignored, and variables already set in your shell take precedence.

| Set in `.env`         | Backend used                                       | Model                  |
| --------------------- | -------------------------------------------------- | ---------------------- |
| `TYPESAFE_API_KEY`    | `api.typesafe.ai` (direct, used if both keys are set) | `jev-latest`         |
| `OPENROUTER_API_KEY`  | `https://openrouter.ai/api`                        | `~typesafe/jev-latest` |
| neither               | offline simulator (no network)                     | `jev-simulated`        |

Optionally, set `TYPESAFE_DEFAULT_MODEL` to pin a specific model version.

For **Claude briefings** (`--briefings`), the POC uses the official Anthropic SDK:

| Set in `.env`        | Claude backend                                         | Model                     |
| -------------------- | ------------------------------------------------------ | ------------------------- |
| `ANTHROPIC_API_KEY`  | Anthropic API (direct, used if both keys are set)      | `claude-opus-5`           |
| `OPENROUTER_API_KEY` | OpenRouter's Anthropic-compatible `/v1/messages`        | `anthropic/claude-opus-5` |

A single OpenRouter key covers both Jev and Claude. Set `CLAUDE_MODEL` to use a different model.

The OpenRouter backend only changes `base_url`, the key and the model id. The
SDK, the request and the response are the same, because OpenRouter serves the
TypeSafe API shape.

**Offline simulator.** With no key set, a local simulator (`simulator.py`) is
plugged into the **real SDK** as its HTTP transport. The request is built the
same way, and the response goes through the same parsing and `response_model`
validation. Only the "model" is swapped for a keyword heuristic. Use it to learn
the API and test the routing code, not to judge accuracy.

## Run it

```bash
.venv/bin/python -m claims_triage                        # triage all claims in data/claims.json
.venv/bin/python -m claims_triage --explain C-1003       # exact request sent, Jev's answers, decision
.venv/bin/python -m claims_triage --text "A tree fell on my parked car"   # your own narrative
.venv/bin/python -m claims_triage --json                 # decisions as JSON
.venv/bin/python -m claims_triage --briefings            # + Claude briefings for SIU/senior claims
.venv/bin/python -m claims_triage --claims my_claims.json  # your own claims file (same shape)
.venv/bin/python -m pytest                               # tests (always offline, no key needed)
```

The first line of the output shows which backend was used, for example
`mode: LIVE via OpenRouter (~typesafe/jev-latest)`.

## Results from real Jev

A live run through OpenRouter on 2026-09-24 against `data/claims.json`:

| Claim  | Route           | Type (confidence)         | Severity | Fraud | Why                                                  |
| ------ | --------------- | ------------------------- | -------: | ----: | ---------------------------------------------------- |
| C-1001 | FAST TRACK      | auto_collision (1.00)     | 0.0 | 0.04 | minor, covered, low risk, clear read                    |
| C-1002 | SENIOR ADJ.     | auto_collision (0.98)     | 2.0 | 0.08 | injury p=0.99; severity Major                           |
| C-1003 | SIU (FRAUD)     | auto_comprehensive (1.00) | 1.0 | 0.57 | payment pressure, vague details, new policy             |
| C-1004 | ADJUSTER        | property_water (1.00)     | 1.1 | 0.09 | severity > 0.8; amount > $2,500                         |
| C-1005 | SENIOR ADJ. (!) | property_fire (1.00)      | 3.0 | 0.13 | Catastrophic; distressed claimant marked as priority    |
| C-1006 | SENIOR ADJ.     | liability (1.00)          | 0.9 | 0.28 | injury p=0.99; third-party liability                    |
| C-1007 | COVERAGE REV.   | property_water (0.99)     | 1.6 | 0.12 | water loss on an auto-only policy (p=0.07)              |
| C-1008 | BELOW DEDUCT.   | auto_comprehensive (1.00) | 0.0 | 0.09 | $180 ≤ $250 deductible                                  |
| C-1009 | HUMAN TRIAGE    | other (1.00)              | 0.3 | 0.21 | sub-type not_enough_information -> call claimant        |
| C-1010 | SIU (FRAUD)     | auto_collision (1.00)     | 0.3 | 0.52 | inconsistent story, vague details, pre-existing damage  |

The batch made 10 calls, one per claim with all 9 questions. Latency was
p50 342 ms and p95 360 ms. It used 8,800 input tokens, at an estimated cost of **$0.00037**.

What stood out compared with the offline simulator:

- Jev was very sure of the claim type on every claim (0.98–1.00). The simulator
  was unsure on C-1008 and C-1009.
- C-1010 (changing story plus earlier damage) went to fraud review with real Jev.
  The simulator missed it by a hair.
- **Confident "other":** C-1009 ("something happened with my stuff") was
  labelled `other` with confidence 1.00. Confidence measures how sure the model
  is of its answer, not how clear the claim is. So the first version let it
  through to coverage review. `policy.py` now sends any `other` claim to
  `HUMAN_TRIAGE`. Fraud review still takes priority.

## Hierarchical classification for "other"

The first pass has one catch-all option, `other`. Adding every rare claim kind to
the main Choice would weaken it for the common cases. Instead, when Jev answers
`other`, `pipeline.py` makes a **second Jev call** with a finer Choice
(`questions.OTHER_SUBTYPES`). The claim still goes to `HUMAN_TRIAGE`, but the
sub-type picks the desk (`policy.OTHER_QUEUES`):

| Sub-type                 | Desk                                            |
| ------------------------ | ----------------------------------------------- |
| `personal_property`      | personal-property desk                          |
| `identity_theft`         | identity-theft desk                             |
| `workmanship_dispute`    | coverage team (workmanship is usually excluded) |
| `tenant_damage`          | landlord/rental desk                            |
| `not_enough_information` | call claimant for details                       |

If the sub-type answer's confidence is below `min_type_confidence`, the claim
goes to "general triage". Only `other` claims pay for the extra call, which
adds roughly 100–300 ms. On the labelled set, the second-level call picked the
right sub-type **6/6** times. For example, C-1009 is now routed to
`HUMAN TRIAGE -> call claimant for details`.

## System Two: adjuster briefings

Jev is a System One model: fast and cheap, with a typed decision on every claim.
It can't write prose. With `--briefings`, claims routed to **SIU** or a **senior
adjuster** get a short Markdown briefing from Claude Opus 5, written from the
claim record, Jev's signals and the routing reasons. The sections are Summary,
Key facts, Signals to verify, First steps and Questions for the claimant. The
system prompt tells Claude to present Jev's outputs as signals to verify, not
findings, to say when information is missing, and to stay neutral on fraud cases.

On the 10 sample claims (live, via OpenRouter):

|                  | Jev (System One)       | Claude Opus 5 (System Two) |
| ---------------- | ---------------------- | -------------------------- |
| Claims handled   | 10 (all)               | 5 (SIU + senior only)      |
| Latency          | ~340 ms per claim      | ~11 s for 5, run in parallel |
| Cost             | $0.00037 total         | ~$0.11 total (~$0.02 each) |
| Output           | typed answers          | Markdown briefing          |

An excerpt from the C-1010 briefing:

> **Signals to verify**
> - Narrative hints part of the damage pre-dates this incident (p 0.97).
> - Account of events contradicts itself or changes partway through (p 0.90).
>
> **Questions for the claimant**
> 1. Were you struck by another vehicle, or did you back into it?

Briefings are drafts for a person to read. Claude sometimes infers beyond the
record (for example, it called C-1002's passenger "third-party"), so adjusters
should check them against the file.

## Evaluation and threshold tuning

`data/labelled_claims.json` holds 50 claims, each labelled with its correct
route, claim type, injury and fraud. **They were written by hand for this POC,
not taken from real claims history**, so treat the numbers as a demo of the
method, not a benchmark.

```bash
.venv/bin/python -m claims_triage.evaluate            # score the current thresholds
.venv/bin/python -m claims_triage.evaluate --sweep    # sweep each threshold, suggest values
.venv/bin/python -m claims_triage.evaluate --refresh  # re-query Jev instead of using the cache
```

Jev is called once per claim, and the raw answers are cached in `data/cache/`
(the cache is committed). All routing is plain code over those answers, so the
sweep re-runs the policy offline, instantly and for free. Errors are weighted:
fast-tracking a claim that needed a person, missing fraud, or sending a serious
claim down a junior path counts 5×.

Results on `~typesafe/jev-latest` via OpenRouter:

| Measure            | Before tuning | After tuning |
| ------------------ | ------------: | -----------: |
| claim_type         | 100% (50/50)  | 100%         |
| injury Noul        | precision 1.00, recall 1.00 | same |
| other_subtype (2nd call) | –       | 6/6          |
| fraud score        | recall 0.71 @0.5 (AUC 1.00) | recall 1.00 @0.4 |
| route accuracy     | 90%           | **98%**      |
| costly errors      | 2 (missed fraud) | **0**     |

Two thresholds were changed based on the sweep:

- `siu_fraud` 0.5 → 0.4. The fraud score ranked every fraud case above every
  clean one (AUC 1.00), but the cut-off was too high. Two fraud claims that also
  had injury or major damage went to a senior adjuster instead of SIU.
- `fast_track_max_severity` 0.8 → 1.0. Jev scores genuinely minor losses (a
  broken side window, a small leak under the sink) at about 0.9, which blocked
  fast-track.

The one remaining miss (L-004, cracked windshield, severity confidence 0.54)
goes to a standard adjuster. That's a safe mistake. The thresholds were tuned on
the same 50 claims they are scored on, so confirm on held-out data before
trusting them.

## Troubleshooting

| Symptom                                      | Likely cause / fix                                                              |
| -------------------------------------------- | ------------------------------------------------------------------------------- |
| `mode: OFFLINE SIMULATOR` when you expect live | Key missing or empty in `.env`, or `.env` isn't in the repo root              |
| `TypeSafe API error 401/403`                 | Invalid key, or your OpenRouter account has no access or credit for Jev          |
| `TypeSafe API error 422`                     | A question is malformed (e.g. over 10 Score levels or over 255 Choice options)   |
| `TypeSafe API error 429/529`                 | Rate-limited or overloaded; the SDK retries with backoff. Lower `MAX_IN_FLIGHT`  |
| Response validation error                    | An answer is missing or has an unexpected type; run `--explain <id>` to see the raw answers |

## Files

| File | Role |
| ---- | ---- |
| `claims_triage/questions.py` | The question set, which is this app's "prompt" |
| `claims_triage/response.py`  | Typed response model (`response_model=`), validated by pydantic |
| `claims_triage/policy.py`    | Deterministic routing, fraud scoring and date checks |
| `claims_triage/pipeline.py`  | Picks the backend (TypeSafe, OpenRouter or offline), runs claims concurrently, measures latency |
| `claims_triage/__main__.py`  | Command-line tool and `.env` loading |
| `claims_triage/briefing.py`  | System Two: Claude adjuster briefings for SIU and senior claims |
| `claims_triage/evaluate.py`  | Accuracy report, confusion matrix, threshold sweep over cached answers |
| `claims_triage/simulator.py` | Offline copy of `POST /v1/systemone` |
| `data/claims.json`           | 10 sample claims chosen to cover every route |
| `data/labelled_claims.json`  | 50 hand-labelled claims for evaluation |
| `data/cache/`                | Cached Jev answers per backend and model |
| `tests/`                     | Policy, evaluation and end-to-end tests (always offline) |
| `.env.example`               | Template for `.env` (API keys, optional model version) |

## Next steps

1. ~~Send `other` claims to a person.~~ Done.
2. ~~Build an evaluation harness and tune thresholds.~~ Done on 50 synthetic
   labelled claims. Before production, swap in real labelled claims and keep a held-out split.
3. ~~Add a System Two step (Claude briefings for SIU and senior routes).~~ Done.
4. ~~Split `other` into sub-types with a second, hierarchical classification question.~~ Done.

Further ideas:

- Replace the 50 synthetic claims with real labelled history, and keep a held-out split for threshold tuning.
- Tune the Claude briefing prompt against adjuster feedback. Try `effort: "low"` and measure whether quality holds.
- Run Jev on every incoming claim in a queue worker. At ~$0.00004 per decision, cost is negligible next to adjuster time.

Docs: https://docs.typesafe.ai (API: `/api`, patterns: `/patterns/confidence-routing`).
