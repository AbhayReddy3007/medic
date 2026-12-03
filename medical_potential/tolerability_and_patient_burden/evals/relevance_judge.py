"""Relevance evals for Tolerability & Patient Burden outputs: field relevance (does each text answer its own question) and
claim relevance (do the extracted claims bear on the score). Source relevance is in `context_precision.py`."""

from __future__ import annotations

import pandas as pd

from medical_potential import dimension_evals as core
from medical_potential.config import CLAUDE_SONNET_MODEL
from medical_potential.moa_innovation.evals.relevance_judge import summarize_claim_relevance  # noqa: F401

from .utils import SPEC


def judge_field_relevance(row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> dict:
    return core.judge_field_relevance(SPEC, row, model)


def run_field_relevance(rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    return core.run_field_relevance(SPEC, rows, model)


def run_claim_relevance(
    claim_rows: pd.DataFrame, rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL
) -> pd.DataFrame:
    return core.run_claim_relevance(SPEC, claim_rows, rows, model)
