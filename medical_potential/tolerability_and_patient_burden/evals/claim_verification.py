"""Claim precision: are the factual claims in the Tolerability & Patient Burden output supported by evidence?

Claims are extracted from the judged text fields, then verified by Claude against the run's saved web sources
(web_fetch) and its `pipeline_data`. Unverifiable and errored claims count against the score, as in the MoA evals.
"""

from __future__ import annotations

import pandas as pd

from medical_potential import dimension_evals as core
from medical_potential.config import CLAUDE_SONNET_MODEL
from medical_potential.moa_innovation.evals.claim_verification import summarize_claims  # noqa: F401

from .utils import SPEC


def extract_claims(row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> list[dict]:
    return core.extract_claims(SPEC, row, model)


def verify_claims(claims: list[dict], row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> list[dict]:
    return core.verify_claims(SPEC, claims, row, model)


def run_claim_verification(rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    return core.run_claim_verification(SPEC, rows, model)
