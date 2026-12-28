"""Rule-based post-processing checks."""

from __future__ import annotations

import re


def check_score_bounds(match_score) -> int:
    try:
        value = int(float(match_score))
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, value))


def check_evidence_coverage(output_text: str, retrieved: list[dict]) -> list[str]:
    warnings: list[str] = []
    max_rank = len(retrieved)
    for match in re.findall(r"\[(\d+)\]", output_text or ""):
        rank = int(match)
        if rank < 1 or rank > max_rank:
            warnings.append(f"Citation [{rank}] is out of range (1-{max_rank}).")
    return warnings


def _corpus_text(retrieved: list[dict], all_chunks: list[dict]) -> str:
    parts = [c.get("text", "") for c in retrieved] + [c.get("text", "") for c in all_chunks]
    return " ".join(parts).lower()


def check_no_fabrication_keywords(
    suggestions: list[dict],
    retrieved: list[dict],
    all_chunks: list[dict],
) -> list[str]:
    warnings: list[str] = []
    corpus = _corpus_text(retrieved, all_chunks)
    probe_terms = [
        "snowflake",
        "looker",
        "dbt",
        "a/b testing",
        "ab testing",
        "retail",
        "healthcare",
        "merchandising",
    ]
    for suggestion in suggestions or []:
        rewrite = (suggestion.get("example_rewrite") or "").lower()
        for term in probe_terms:
            if term in rewrite and term not in corpus:
                warnings.append(
                    f"Possible unsupported term '{term}' in rewrite for section "
                    f"{suggestion.get('section', '?')}."
                )
    return warnings


def evidence_quality(retrieved: list[dict]) -> str:
    if not retrieved:
        return "weak"
    scores = [float(r.get("score", 1.0)) for r in retrieved]
    avg = sum(scores) / len(scores)
    if len(retrieved) >= 4 and avg < 1.0:
        return "strong"
    if len(retrieved) >= 3:
        return "medium"
    return "weak"


def add_confidence_warning(result: dict, quality: str) -> dict:
    if quality == "weak" and not result.get("confidence_warning"):
        result["confidence_warning"] = (
            "Retrieved evidence is limited — review match and suggestions manually."
        )
    return result
