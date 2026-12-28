"""Orchestrate 3 sequential Azure OpenAI calls."""

from __future__ import annotations

import json
import os
import re

from dotenv import load_dotenv
from openai import AzureOpenAI

from src.guardrails import (
    add_confidence_warning,
    check_evidence_coverage,
    check_no_fabrication_keywords,
    check_score_bounds,
    evidence_quality,
)
from src.prompts import (
    CALL1_SYSTEM,
    CALL1_USER,
    CALL2_SYSTEM,
    CALL2_USER,
    CALL3_SYSTEM,
    CALL3_USER,
    FIT_JSON_SCHEMA_HINT,
    TAILORING_JSON_SCHEMA_HINT,
    format_prompt,
)

load_dotenv()

API_VERSION = "2024-12-01-preview"


def get_client() -> AzureOpenAI:
    return AzureOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        azure_endpoint=os.getenv("OPENAI_BASE_URL"),
        api_version=API_VERSION,
    )


def _chat(system: str, user: str, json_mode: bool = False) -> str:
    client = get_client()
    kwargs: dict = {
        "model": os.getenv("OPENAI_DEPLOYMENT"),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _extract_json_text(raw: str) -> str:
    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1)
    if text.startswith("{"):
        return text
    block = re.search(r"\{.*\}", text, re.DOTALL)
    return block.group(0) if block else text


def parse_fit_json(raw: str) -> dict:
    default = {
        "match_score": 0,
        "match_rationale": "Parsing failed — review manually.",
        "strong_matches": [],
        "skill_gaps": [],
        "best_experiences_to_emphasize": [],
        "risk_level": "High",
        "risk_explanation": "Could not parse model output.",
        "confidence_warning": "Automated parse failed; treat results with caution.",
    }
    if not raw:
        return default
    text = _extract_json_text(raw)
    data = None
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return default

    data.setdefault("strong_matches", [])
    data.setdefault("skill_gaps", [])
    data.setdefault("best_experiences_to_emphasize", [])
    data.setdefault("risk_level", "Medium")
    data.setdefault("risk_explanation", "")
    data.setdefault("match_rationale", "")
    data.setdefault("confidence_warning", "")
    data["match_score"] = check_score_bounds(data.get("match_score", 0))
    if not isinstance(data["strong_matches"], list):
        data["strong_matches"] = []
    if not isinstance(data["skill_gaps"], list):
        data["skill_gaps"] = []
    return data


def parse_tailoring_json(raw: str) -> dict:
    default = {
        "overall_strategy": "Parsing failed — review manually.",
        "suggestions": [],
        "ats_keywords_to_add": [],
        "sections_to_deemphasize": [],
        "development_plan": [],
        "do_not_add": "Automated parse failed.",
    }
    if not raw:
        return default
    text = _extract_json_text(raw)
    data = None
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return default

    data.setdefault("overall_strategy", "")
    data.setdefault("suggestions", [])
    data.setdefault("ats_keywords_to_add", [])
    data.setdefault("sections_to_deemphasize", [])
    data.setdefault("development_plan", [])
    data.setdefault("do_not_add", "")
    if not isinstance(data["suggestions"], list):
        data["suggestions"] = []
    if not isinstance(data["development_plan"], list):
        data["development_plan"] = []
    return data


def call_1_summarize(jd_text: str) -> str:
    user = format_prompt(CALL1_USER, job_description=jd_text)
    return _chat(CALL1_SYSTEM, user, json_mode=False)


def call_2_fit(jd_summary: str, evidence_block: str, retrieved: list[dict]) -> dict:
    user = format_prompt(
        CALL2_USER,
        jd_summary=jd_summary,
        retrieved_chunks=evidence_block,
        json_schema_hint=FIT_JSON_SCHEMA_HINT,
    )
    raw = _chat(CALL2_SYSTEM, user, json_mode=True)
    fit = parse_fit_json(raw)
    quality = evidence_quality(retrieved)
    fit = add_confidence_warning(fit, quality)
    return fit


def call_3_tailor(
    jd_summary: str,
    fit: dict,
    evidence_block: str,
    all_chunks_summary: str,
    retrieved: list[dict],
) -> dict:
    skill_gaps_json = json.dumps(fit.get("skill_gaps", []), ensure_ascii=False)
    user = format_prompt(
        CALL3_USER,
        jd_summary=jd_summary,
        match_score=fit.get("match_score", 0),
        skill_gaps_json=skill_gaps_json,
        retrieved_chunks=evidence_block,
        all_chunks_summary=all_chunks_summary,
        tailoring_json_schema_hint=TAILORING_JSON_SCHEMA_HINT,
    )
    raw = _chat(CALL3_SYSTEM, user, json_mode=True)
    return parse_tailoring_json(raw)


def run_analysis(jd_text: str, retrieved: list[dict], all_chunks: list[dict]) -> dict:
    from src.embedding_indexer import format_all_chunks_summary, format_evidence_block

    evidence_block = format_evidence_block(retrieved)
    all_chunks_summary = format_all_chunks_summary(all_chunks)
    warnings: list[str] = []

    jd_summary = call_1_summarize(jd_text)
    fit = call_2_fit(jd_summary, evidence_block, retrieved)
    tailoring = call_3_tailor(
        jd_summary, fit, evidence_block, all_chunks_summary, retrieved
    )

    serialized = json.dumps({"fit": fit, "tailoring": tailoring}, ensure_ascii=False)
    warnings.extend(check_evidence_coverage(serialized, retrieved))
    warnings.extend(
        check_no_fabrication_keywords(
            tailoring.get("suggestions", []), retrieved, all_chunks
        )
    )

    return {
        "jd_summary": jd_summary,
        "fit": fit,
        "tailoring": tailoring,
        "evidence_block": evidence_block,
        "retrieved": retrieved,
        "warnings": warnings,
    }
