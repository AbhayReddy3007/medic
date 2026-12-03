"""Deterministic score checks (the unmet-needs analogue of the MoA classification check).

The unmet-need score is computed by rules, so the stored score can be checked without an LLM:
every scored row must have integer 1-5 scores, a known dimension and a weighted score equal to
unmet_need_score x evidence_impact_score / 5, and the aggregate must equal the pipeline's own roll-up
(`aggregate_single_score`) recomputed from those rows.
"""

from __future__ import annotations

import pandas as pd

from .utils import as_object, source_key

DIMENSIONS = {"C", "S", "R", "X"}
SCORE_TOLERANCE = 0.011  # stored scores are rounded to 2 decimals


def _is_int_score(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 5


def _check_scored_rows(rows: list[dict]) -> list[str]:
    problems: list[str] = []
    for index, row in enumerate(rows):
        label = f"row {index + 1} ({row.get('unmet_need')!r}, {row.get('country')})"
        unmet, evidence = row.get("unmet_need_score"), row.get("evidence_impact_score")
        if unmet is None and evidence is None:
            continue  # a failed scoring call; it is excluded from the roll-up by the pipeline
        if not _is_int_score(unmet) or not _is_int_score(evidence):
            problems.append(f"{label}: scores {unmet!r}/{evidence!r} are not integers from 1 to 5")
            continue
        if row.get("score_dimension") not in DIMENSIONS:
            problems.append(f"{label}: unknown dimension {row.get('score_dimension')!r}")
        expected = unmet * evidence / 5.0
        weighted = row.get("weighted_unmet_need_score")
        if not isinstance(weighted, (int, float)) or abs(weighted - expected) > 0.001:
            problems.append(f"{label}: weighted score {weighted!r} != {unmet} x {evidence}/5 = {expected}")
    return problems


def _check_row(row: pd.Series) -> tuple[bool, str, float | None]:
    score = row.get("score")
    if score is None or pd.isna(score) or not 0 <= float(score) <= 5:
        return False, f"score {score!r} is not a number from 0 to 5", None

    rows = as_object(row.get("scored_rows")) or []
    if not rows:
        return False, "no molecule-level scoring rows to recompute the score from", None

    problems = _check_scored_rows(rows)

    from medical_potential.unmet_needs.compute_unmet_need_score_from_trial_data.unmet_need_scorer import (
        aggregate_single_score,
    )

    recomputed = aggregate_single_score(rows)
    if recomputed is None:
        problems.append("no usable scored rows, but a score was stored")
    elif abs(float(score) - recomputed) > SCORE_TOLERANCE:
        problems.append(f"stored score {float(score)} differs from the score recomputed from its rows ({recomputed})")

    count = row.get("scored_unmet_needs_count")
    if count is not None and not pd.isna(count) and int(count) != len(rows):
        problems.append(f"scored_unmet_needs_count {int(count)} != {len(rows)} scoring rows")

    return not problems, "pass" if not problems else "; ".join(problems), recomputed


def check_unmet_needs_score(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for index, row in df.iterrows():
        passed, reason, recomputed = _check_row(row)
        results.append({
            "source_row_index": index,
            "drug_name": row.get("drug_name"),
            "source_created_at": row.get("created_at"),
            "source_key": source_key(row),
            "source_score": row.get("score"),
            "recomputed_score": recomputed,
            "score_check_pass": passed,
            "score_check_reason": reason,
        })
    return pd.DataFrame(results)


def summarize_score_check(results: pd.DataFrame) -> dict:
    if results.empty:
        return {"total_rows": 0, "passed_rows": 0, "failed_rows": 0, "pass_rate": None}
    return {
        "total_rows": len(results),
        "passed_rows": int(results["score_check_pass"].sum()),
        "failed_rows": int((~results["score_check_pass"]).sum()),
        "pass_rate": float(results["score_check_pass"].mean()),
        "failure_reasons": results.loc[~results["score_check_pass"], "score_check_reason"].tolist(),
        "score_stats": results["source_score"].describe().to_dict(),
    }
