"""Shared helpers and the eval spec for the Tolerability & Patient Burden evals.

Generic helpers (Claude calls, JSON parsing, row selection) are reused from the MoA evals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from medical_potential.dimension_evals import DimensionEvalSpec, field_short_name  # noqa: F401  (re-exported)
from medical_potential.grounding_sources import load_saved_sources as _load_saved_sources
from medical_potential.moa_innovation.evals.utils import (  # noqa: F401  (re-exported)
    call_claude_json,
    eval_timestamp,
    latest_rows,
    parse_json_response,
    source_key,
    text_value,
)

DIMENSION_DIR = Path(__file__).resolve().parent.parent
SOURCES_DIR = DIMENSION_DIR / "sources"

# Text columns of an eval row that are judged. The PDF report text is not cached in the payload, so the
# justification, the structured side-effect and comparison summaries, and the rationale are judged instead.
REPORT_FIELDS = (
    "report_justification",
    "report_side_effect_summary",
    "report_comparison",
    "rationale",
)

FIELD_QUESTIONS = {
    "report_justification": "How was the tolerability score derived: which discontinuation rates, comparator (placebo and standard of care) and burden findings produced it?",
    "report_side_effect_summary": "Which adverse events drive patient burden for this drug, how frequent are they, and how severe?",
    "report_comparison": "How does this drug's discontinuation due to adverse events compare with placebo and with the standard of care?",
    "rationale": "What are the main drivers that push this drug's tolerability score up or down?",
}

RUBRIC = """TOLERABILITY & PATIENT BURDEN SCORING RULES (higher score = better tolerated; follow EXACTLY):

Base score, from the trial-weighted discontinuation rate due to adverse events (drug rate):
- No usable discontinuation data -> 3 (default).
- Drug rate <= placebo rate -> 5.
- Otherwise drug rate < 5% -> 4; 5% to < 10% -> 3; 10% to < 20% -> 2; >= 20% -> 1.

Adjustments:
- Standard-of-care (SoC) comparison: drug rate more than 2 points below the SoC rate -> +1; more than 2 points above -> -1; otherwise 0.
- Patient burden, from the top-weighted trials: any severe adverse events or regular management required -> -2;
  otherwise any persistent or moderate adverse events -> -1; mild and transient -> 0.
- Final score = base + SoC adjustment + burden adjustment, clamped to 1-5.

Guardrail: FAIL when the drug rate is at or above the SoC rate and adverse events are persistent or need regular
management ("not competitive on tolerability"); otherwise PASS.

Score meaning: 5 = tolerability as good as placebo; 4 = low discontinuation; 3 = moderate; 2 = high; 1 = very high
discontinuation or heavy burden."""

SPEC = DimensionEvalSpec(
    label="Tolerability & Patient Burden",
    dimension_dir=DIMENSION_DIR,
    report_fields=REPORT_FIELDS,
    field_questions=FIELD_QUESTIONS,
    rubric=RUBRIC,
    claim_scope=(
        "Include claims about discontinuation rates due to adverse events (drug, placebo, comparator), the named "
        "standard-of-care drug and its rate, trial names and results, adverse-event frequencies and severity, and "
        "regulatory or label statements about tolerability."
    ),
    source_guidance="""- `report_justification`: how the score was derived; trial results, ClinicalTrials.gov, publications and the pipeline data (rates, scoring breakdown).
- `report_side_effect_summary`: adverse-event names, frequency and severity; trial publications, product labels, the pipeline trial data.
- `report_comparison`: placebo and standard-of-care comparisons; head-to-head trials, label data, meta-analyses, the pipeline rates.
- `rationale`: the factual statements it makes, checked as above.""",
    relevant_source_definition="""A source is "relevant" when it is likely to contain evidence about this drug's discontinuation due to adverse
events, tolerability or adverse-event frequency and severity in clinical trials, head-to-head or placebo-controlled
comparisons, real-world discontinuation, or the discontinuation rate of the standard of care in this drug class.""",
    score_label="tolerability score (1-5, higher is better tolerated)",
    context_columns=("score_breakdown", "guardrail", "guardrail_reason"),
)


def as_object(value: Any) -> Any:
    """Return dict/list values as is and decode JSON strings; anything else becomes None."""
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return json.loads(value)
        except ValueError:
            return None
    return None


def load_saved_sources(row: pd.Series) -> dict:
    return _load_saved_sources(DIMENSION_DIR, row.get("drug_name", ""), row.get("created_at"))
