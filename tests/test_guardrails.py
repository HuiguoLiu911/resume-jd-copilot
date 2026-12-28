from src.guardrails import (
    check_evidence_coverage,
    check_no_fabrication_keywords,
    check_score_bounds,
    evidence_quality,
)


def test_score_is_kept_between_0_and_100():
    assert check_score_bounds(140) == 100
    assert check_score_bounds(-5) == 0
    assert check_score_bounds("not a number") == 0


def test_citation_outside_the_evidence_is_flagged():
    evidence = [{"text": "SQL"}, {"text": "Python"}]
    assert check_evidence_coverage("Uses SQL [1] and Python [2]", evidence) == []
    assert len(check_evidence_coverage("Uses dbt [7]", evidence)) == 1


def test_tool_missing_from_the_resume_is_flagged():
    suggestion = [{"section": "Skills", "example_rewrite": "Built Snowflake models"}]
    assert check_no_fabrication_keywords(suggestion, [], [{"text": "SQL and Python"}])
    assert not check_no_fabrication_keywords(suggestion, [], [{"text": "Snowflake, SQL"}])


def test_no_evidence_is_weak():
    assert evidence_quality([]) == "weak"
