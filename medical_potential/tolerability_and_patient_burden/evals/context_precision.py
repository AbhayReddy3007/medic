"""Context precision: how much of the web context the Tolerability & Patient Burden run retrieved is actually relevant.

Reads `sources/<molecule>/sources_<timestamp>.json` (written by the pipeline) and has Claude judge each source.
"""

from __future__ import annotations

import pandas as pd

from medical_potential import dimension_evals as core
from medical_potential.config import CLAUDE_SONNET_MODEL

from .utils import SPEC


def judge_context_precision(row: pd.Series, model: str = CLAUDE_SONNET_MODEL, fetch_pages: bool = False) -> dict:
    return core.judge_context_precision(SPEC, row, model, fetch_pages)


def run_context_precision(
    rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL, fetch_pages: bool = False
) -> pd.DataFrame:
    """Context precision per run. `fetch_pages=True` lets Claude open each source (slower, costlier)."""
    return core.run_context_precision(SPEC, rows, model, fetch_pages)
