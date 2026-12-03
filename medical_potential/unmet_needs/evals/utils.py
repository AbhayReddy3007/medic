"""Shared helpers and the eval spec for the Unmet Needs evals.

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

# Text columns of an eval row that are judged: the two report sections and the score rationale.
REPORT_FIELDS = (
    "report_executive_summary",
    "report_unmet_needs_addressed",
    "rationale",
)

FIELD_QUESTIONS = {
    "report_executive_summary": "What unmet needs exist in the current treatment landscape, and to what extent does the clinical evidence for this drug address them?",
    "report_unmet_needs_addressed": "Which specific unmet needs does this drug address, with what clinical trial evidence, and where are the gaps or data limitations?",
    "rationale": "What are the main drivers that push this drug's unmet-need score up or down?",
}

RUBRIC = """UNMET NEEDS SCORING RULES (higher score = the drug addresses more of the important unmet needs, backed by stronger evidence):

Per unmet need (per country):
- unmet_need_score (1-5): how well the clinical-trial evidence helps solve that unmet need.
- evidence_impact_score (1-5): maturity of the evidence (trial phase, size, status). evidence_impact_weight = evidence_impact_score / 5.
- weighted_unmet_need_score = unmet_need_score x evidence_impact_weight.
- Each unmet need belongs to a dimension: C, S or R. Dimension X is excluded from the roll-up (zero weight).

Aggregation: country-level averages within each dimension; the US and EU countries are combined with fixed weights
(US 0.6 / EU 0.4 when both are present); the final score is 0.40 x C + 0.35 x S + 0.25 x R, rounded to 2 decimals.
A drug only gets credit for an unmet need when a trial in the evidence actually addresses it."""

SPEC = DimensionEvalSpec(
    label="Unmet Needs Targeted",
    dimension_dir=DIMENSION_DIR,
    report_fields=REPORT_FIELDS,
    field_questions=FIELD_QUESTIONS,
    rubric=RUBRIC,
    claim_scope=(
        "Include claims about the unmet needs of the treatment landscape (diabetes / obesity care gaps), trial "
        "results, endpoints and effect sizes cited as addressing an unmet need, trial phase, size and status, and "
        "country or guideline context."
    ),
    source_guidance="""- `report_executive_summary`: the treatment landscape and gaps (guidelines, reviews, regulatory context) and the headline trial evidence.
- `report_unmet_needs_addressed`: specific trial results and endpoints (ClinicalTrials.gov, publications, press releases) and the pipeline mapping rows (trial, unmet need, endpoint, explanation).
- `rationale`: the factual statements it makes, checked as above.""",
    relevant_source_definition="""A source is "relevant" when it is likely to contain evidence about this drug's clinical-trial results or
endpoints that bear on an unmet need, or about the unmet needs themselves (care gaps in current standard of care,
guidelines, burden of disease, access or cost barriers) in the countries assessed.""",
    score_label="unmet-need score (0-5, higher means more unmet needs addressed)",
    context_columns=("score_summary", "weights_used"),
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
