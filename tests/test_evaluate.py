"""Scoring rules for the evaluation harness."""

from claims_triage.evaluate import binary_report, classify_error


def test_correct_route_is_not_an_error():
    assert classify_error("fast_track", "fast_track") is None


def test_costly_error_kinds():
    assert classify_error("standard_adjuster", "fast_track") == "paid_wrongly"
    assert classify_error("siu_review", "senior_adjuster") == "missed_fraud"
    assert classify_error("senior_adjuster", "standard_adjuster") == "missed_senior"


def test_safe_direction_misroute_is_ordinary():
    assert classify_error("fast_track", "standard_adjuster") == "misroute"
    assert classify_error("senior_adjuster", "human_triage") == "misroute"


def test_binary_report_perfect_separation():
    line = binary_report("x", [(0.9, True), (0.8, True), (0.1, False)], 0.5)
    assert "precision 1.00" in line and "recall 1.00" in line and "AUC 1.00" in line
