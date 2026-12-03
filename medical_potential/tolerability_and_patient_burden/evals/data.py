"""Load Tolerability & Patient Burden runs for evaluation.

A run is the `output_payload.json` that `tolerability_and_patient_burden_assessment` caches in GCS (the last
step). It is flattened to one row per molecule with the judged text columns, the score, the scoring breakdown and
a compact `pipeline_data` summary of the evidence behind the score. Grounding sources are read separately from
`sources/<molecule>/*.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from medical_potential.config import TOLERABILITY_AND_PATIENT_BURDEN_DIMENSION_NAME
from medical_potential.dimension_evals import (
    clean_nan,
    load_payload_rows,
    load_rows_from_payload_files as _load_files,
    payload_gcs_path as _payload_gcs_path,
)


def _lines(mapping: Any) -> str:
    """Render a small dict as `key: value` lines for the judged text columns."""
    if not isinstance(mapping, dict):
        return "" if mapping is None else str(mapping)
    return "\n".join(f"{key}: {value}" for key, value in mapping.items() if value not in (None, ""))


def build_pipeline_data(payload: dict) -> dict:
    """Compact evidence summary: what the pipeline itself knew when it wrote the output."""
    breakdown = payload.get("_scoring_breakdown") or {}
    return clean_nan({
        "score": payload.get("score_numeric"),
        "supporting_data": payload.get("supporting_data"),
        "comparison": payload.get("comparison"),
        "side_effect_summary": payload.get("side_effect_summary"),
        "scoring_breakdown": breakdown,
        "guardrail": payload.get("guardrail"),
        "guardrail_reason": payload.get("guardrail_reason"),
        "trials_used": breakdown.get("trials_used"),
        "total_trials_extracted": breakdown.get("total_trials_extracted"),
        "rationale_inputs": payload.get("rationale_prompt_payload"),
    })


def payload_to_row(payload: dict, created_at: Any = None) -> dict:
    """Flatten one cached output payload into an eval row."""
    breakdown = payload.get("_scoring_breakdown") or {}
    return {
        "drug_name": payload.get("molecule") or payload.get("molecule_name"),
        "created_at": created_at,
        "score": payload.get("score_numeric"),
        "tolerability_score": payload.get("tolerability_score"),
        "guardrail": payload.get("guardrail"),
        "guardrail_reason": payload.get("guardrail_reason"),
        "rationale": payload.get("rationale") or payload.get("_generated_rationale"),
        "report_justification": payload.get("justification"),
        "report_side_effect_summary": _lines(payload.get("side_effect_summary")),
        "report_comparison": _lines(payload.get("comparison")),
        "supporting_data": json.dumps(clean_nan(payload.get("supporting_data")), default=str),
        "comparison": json.dumps(clean_nan(payload.get("comparison")), default=str),
        "score_breakdown": json.dumps(clean_nan(breakdown), default=str),
        "trials_used": breakdown.get("trials_used"),
        "pipeline_data": json.dumps(build_pipeline_data(payload), default=str),
        "cache_gcs_uri": payload.get("cache_gcs_uri"),
        "report_gcs_uri": (payload.get("report_metadata") or {}).get("base_report_gcs_uri"),
    }


def payload_gcs_path(molecule_name: str) -> str:
    return _payload_gcs_path(molecule_name, TOLERABILITY_AND_PATIENT_BURDEN_DIMENSION_NAME)


def _is_scored(payload: dict) -> bool:
    return payload.get("score_numeric") is not None


def load_tolerability_rows(molecules: list[str]) -> pd.DataFrame:
    """Latest cached payload per molecule from GCS, one eval row each."""
    return load_payload_rows(
        molecules, TOLERABILITY_AND_PATIENT_BURDEN_DIMENSION_NAME, payload_to_row, is_scored=_is_scored
    )


def load_rows_from_payload_files(paths: list[str | Path]) -> pd.DataFrame:
    """Offline alternative: build eval rows from payload JSON files on disk."""
    return _load_files(paths, payload_to_row)
