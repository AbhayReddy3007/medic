"""Deterministic score checks (the tolerability analogue of the MoA classification check).

The tolerability score is computed by rules, so the stored score can be checked without an LLM:
it must be an integer 1-5, match its "N/5" label, equal base + SoC + burden adjustments (clamped), use
adjustments from the allowed sets, and have a base score consistent with the recorded discontinuation rates.
"""

from __future__ import annotations

import math
import re

import pandas as pd

from .utils import as_object, source_key

SOC_ADJUSTMENTS = {-1, 0, 1}
BURDEN_ADJUSTMENTS = {0, -1, -2}
_NUMBER = r"(-?\d+(?:\.\d+)?|nan)"


def _int_or_none(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _rate(text) -> float | None:
    """First percentage in a string such as '12.5% (semaglutide)'; 'nan%' and 'N/A' are missing."""
    match = re.search(_NUMBER + r"\s*%", str(text or ""), re.IGNORECASE)
    if not match or match.group(1).lower() == "nan":
        return None
    value = float(match.group(1))
    return None if math.isnan(value) else value


def _placebo_rate(comparison: dict) -> float | None:
    match = re.search(r"Placebo\s+" + _NUMBER + r"\s*%", str((comparison or {}).get("vs_placebo") or ""), re.IGNORECASE)
    if not match or match.group(1).lower() == "nan":
        return None
    return float(match.group(1))


def expected_base_score(drug_rate: float | None, placebo_rate: float | None) -> int:
    if drug_rate is None:
        return 3
    if placebo_rate is not None and drug_rate <= placebo_rate:
        return 5
    if drug_rate < 5:
        return 4
    if drug_rate < 10:
        return 3
    if drug_rate < 20:
        return 2
    return 1


def expected_soc_adjustment(drug_rate: float | None, soc_rate: float | None) -> int | None:
    if drug_rate is None or soc_rate is None:
        return None
    if drug_rate < soc_rate - 2:
        return 1
    if drug_rate > soc_rate + 2:
        return -1
    return 0


def _check_row(row: pd.Series) -> tuple[bool, str, int | None]:
    raw_score = row.get("score")
    score = _int_or_none(raw_score)
    if score is None or not 1 <= score <= 5:
        return False, f"score {raw_score!r} is not an integer from 1 to 5", None

    problems: list[str] = []
    label = row.get("tolerability_score")
    if isinstance(label, str) and label.strip() and label.strip() != f"{score}/5":
        problems.append(f"score label {label!r} does not match score {score}")

    breakdown = as_object(row.get("score_breakdown")) or {}
    base, soc_adj, burden_adj = (_int_or_none(breakdown.get(key)) for key in ("base_score", "soc_adjustment", "burden_adjustment"))
    reconstructed = None
    if None in (base, soc_adj, burden_adj):
        problems.append("score breakdown is missing base, SoC or burden values")
    else:
        reconstructed = max(1, min(5, base + soc_adj + burden_adj))
        if reconstructed != score:
            problems.append(f"score {score} differs from base {base} + SoC {soc_adj} + burden {burden_adj} = {reconstructed}")
        if not 1 <= base <= 5:
            problems.append(f"base score {base} is outside 1-5")
        if soc_adj not in SOC_ADJUSTMENTS:
            problems.append(f"SoC adjustment {soc_adj} is not one of {sorted(SOC_ADJUSTMENTS)}")
        if burden_adj not in BURDEN_ADJUSTMENTS:
            problems.append(f"burden adjustment {burden_adj} is not one of {sorted(BURDEN_ADJUSTMENTS, reverse=True)}")

        supporting = as_object(row.get("supporting_data")) or {}
        drug_rate = _rate(supporting.get("discontinuation_rate_drug"))
        placebo_rate = _placebo_rate(as_object(row.get("comparison")) or {})
        expected = expected_base_score(drug_rate, placebo_rate)
        if base != expected:
            shown = "no usable rate" if drug_rate is None else f"{drug_rate}%"
            problems.append(f"base score {base} but the recorded drug discontinuation rate ({shown}) gives {expected}")
        expected_soc = expected_soc_adjustment(drug_rate, _rate(supporting.get("discontinuation_rate_soc")))
        if expected_soc is not None and soc_adj != expected_soc:
            problems.append(f"SoC adjustment {soc_adj} but the recorded drug and SoC rates give {expected_soc}")

    guardrail = row.get("guardrail")
    if guardrail not in (None, "PASS", "FAIL") and not pd.isna(guardrail):
        problems.append(f"guardrail {guardrail!r} is not PASS or FAIL")

    return not problems, "pass" if not problems else "; ".join(problems), reconstructed


def check_tolerability_score(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for index, row in df.iterrows():
        passed, reason, reconstructed = _check_row(row)
        results.append({
            "source_row_index": index,
            "drug_name": row.get("drug_name"),
            "source_created_at": row.get("created_at"),
            "source_key": source_key(row),
            "source_score": row.get("score"),
            "reconstructed_score": reconstructed,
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
        "score_counts": results["source_score"].value_counts().sort_index().to_dict(),
    }
