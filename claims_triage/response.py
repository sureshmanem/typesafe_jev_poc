"""A typed response model: one attribute per question, checked by pydantic.

Passing this as `response_model=` to `system_one` means a missing or wrongly
typed answer fails loudly at the boundary instead of deep inside routing code.
"""

from typesafe_sdk import ChoiceAnswer, NoulAnswer, ScoreAnswer, SystemOneResponse


class ClaimTriageResponse(SystemOneResponse):
    claim_type: ChoiceAnswer
    severity: ScoreAnswer
    claimant_distress: ScoreAnswer
    injury_reported: NoulAnswer
    coverage_match: NoulAnswer
    fraud_inconsistent_story: NoulAnswer
    fraud_payment_pressure: NoulAnswer
    fraud_vague_details: NoulAnswer
    fraud_preexisting_damage: NoulAnswer
