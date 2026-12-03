"""Judge faithfulness: is the assigned Tolerability & Patient Burden score supported by the output text and recorded scoring evidence?"""

from __future__ import annotations

import pandas as pd

from medical_potential import dimension_evals as core
from medical_potential.config import CLAUDE_SONNET_MODEL

from .utils import SPEC


def judge_row(row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> dict:
    return core.judge_row(SPEC, row, model)


def run_llm_judge(rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    return core.run_llm_judge(SPEC, rows, model)
