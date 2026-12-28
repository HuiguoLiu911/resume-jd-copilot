"""Prompt templates for the 3-call RAG chain."""

from __future__ import annotations

from collections import defaultdict

CALL1_SYSTEM = """You are a career analyst assistant. Extract job requirements accurately from JD text.
GUARDRAIL: Do not add requirements not found in the JD. Do not speculate about company culture or unstated needs."""

CALL1_USER = """Summarize this job description for resume-matching purposes.

JOB DESCRIPTION:
{job_description}

OUTPUT FORMAT (use exactly these headers):
## Role Overview
[2-3 sentence summary]

## Main Responsibilities
[bullet list, max 6 items]

## Required Technical Skills
[comma-separated list]

## Required Business Skills
[comma-separated list]

## Preferred Qualifications
[bullet list, max 4 items]

## ATS Keywords to Mirror in Resume
[comma-separated list, max 12 keywords/phrases from the JD]"""

CALL2_SYSTEM = """You are a resume-to-job-fit analyst. Evaluate fit based ONLY on the provided resume evidence chunks.
Never invent skills, projects, or experiences. If evidence is absent, say "Not found in resume evidence."

GUARDRAIL: Match score must reflect evidence strength. Do not score above 75 unless strong evidence exists for 4+ required skills.
Do not suggest the candidate has experience they do not have.

OUTPUT: Return ONLY valid JSON. No markdown, no prose outside the JSON object."""

CALL2_USER = """Analyze how well this base resume matches the job requirements.
Cite chunk numbers [1]-[5] inside evidence strings.

JOB REQUIREMENTS SUMMARY:
{jd_summary}

RETRIEVED RESUME EVIDENCE (top 5 chunks):
{retrieved_chunks}

Return ONLY this JSON schema:
{json_schema_hint}"""

CALL3_SYSTEM = """You are a resume tailoring coach. Suggest specific edits to help a base resume better match a job description.

RULES:
1. Base every suggestion on retrieved resume evidence — cite chunk [1]-[5] where relevant.
2. You may suggest: rewording bullets, reordering emphasis, surfacing buried skills, adding ATS keywords ALREADY supported by evidence.
3. You may NOT suggest: adding fake projects, inflating metrics, claiming tools/skills with no evidence, inventing employers.
4. If a JD requirement has no resume evidence, suggest "address in cover letter" or "develop skill separately" — do NOT fabricate resume content.
5. Prioritize high-impact edits (Skills line, top project bullets) over minor wording tweaks.
6. Provide at least 3 suggestions when possible.
7. Also create a practical development plan for important missing hard skills and soft skills. The plan should recommend what the user should learn, practice, or build next. Do NOT imply the skill is already on the resume.

OUTPUT: Return ONLY valid JSON. No markdown outside JSON."""

CALL3_USER = """Generate resume modification suggestions to improve match with this job.

JOB REQUIREMENTS SUMMARY:
{jd_summary}

FIT ANALYSIS:
Match Score: {match_score}
Skill Gaps: {skill_gaps_json}

RETRIEVED RESUME EVIDENCE:
{retrieved_chunks}

FULL RESUME CHUNKS (for section targeting — do not invent content beyond evidence):
{all_chunks_summary}

Return ONLY this JSON schema:
{tailoring_json_schema_hint}"""

FIT_JSON_SCHEMA_HINT = """{
  "match_score": 0,
  "match_rationale": "one sentence",
  "strong_matches": [
    {"requirement": "skill or requirement", "evidence": "quote with [1]-[5]", "strength": "High"}
  ],
  "skill_gaps": [
    {"skill": "missing skill", "risk_level": "Medium", "mitigation": "honest mitigation"}
  ],
  "best_experiences_to_emphasize": ["experience name"],
  "risk_level": "Low",
  "risk_explanation": "two sentences",
  "confidence_warning": ""
}"""

TAILORING_JSON_SCHEMA_HINT = """{
  "overall_strategy": "one paragraph strategy",
  "suggestions": [
    {
      "section": "e.g. Project: Member Retention",
      "priority": "High",
      "current_text_or_summary": "current wording summary",
      "suggested_change": "what to change",
      "rationale": "why, tied to JD",
      "example_rewrite": "concrete rewrite based on existing experience only",
      "evidence_refs": ["[1]"]
    }
  ],
  "ats_keywords_to_add": ["keyword"],
  "sections_to_deemphasize": ["section name"],
  "development_plan": [
    {
      "skill": "missing skill or capability",
      "skill_type": "Hard",
      "why_it_matters": "why this matters for the target job",
      "30_day_plan": ["week 1 action", "week 2 action", "week 3 action"],
      "portfolio_proof": "small project, artifact, or practice proof to create",
      "resume_after_completion": "honest resume wording only after the user actually builds the skill"
    }
  ],
  "do_not_add": "explicit warnings about what not to fabricate"
}"""


class _DefaultDict(defaultdict):
    def __missing__(self, key):
        return "{" + key + "}"


def format_prompt(template: str, **kwargs) -> str:
    return template.format_map(_DefaultDict(str, kwargs))
