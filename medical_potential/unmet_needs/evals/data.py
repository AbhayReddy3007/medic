"""Load Unmet Needs runs for evaluation.

A run is the `output_payload.json` that `unmet_needs_assesment` caches in GCS (the last step). It is flattened to
one row per molecule with the judged text columns, the aggregate score, the molecule-level scoring rows (as JSON
for the deterministic score check) and a compact `pipeline_data` summary of the evidence behind the score.
Grounding sources are read separately from `sources/<molecule>/*.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from medical_potential.config import UNMET_NEEDS_DIMENSION_NAME
from medical_potential.dimension_evals import (
    clean_nan,
    load_payload_rows,
    load_rows_from_payload_files as _load_files,
    payload_gcs_path as _payload_gcs_path,
)

MAX_SCORED_NEEDS = 15
MAX_MAPPING_ROWS = 20
_TEXT_LIMIT = 250


def _short(value: Any, limit: int = _TEXT_LIMIT) -> Any:
    return value[:limit] + "..." if isinstance(value, str) and len(value) > limit else value


def build_pipeline_data(payload: dict) -> dict:
    """Compact evidence summary: what the pipeline itself knew when it wrote the report."""
    scoring = payload.get("scoring") or {}
    report_input = payload.get("report_input_data") or {}
    scored = scoring.get("molecule_level_unmet_needs_rows") or []
    top_scored = sorted(
        scored, key=lambda r: r.get("weighted_unmet_need_score") if isinstance(r.get("weighted_unmet_need_score"), (int, float)) else -1,
        reverse=True,
    )[:MAX_SCORED_NEEDS]
    mapping = [
        r for r in (scoring.get("clinical_trial_evidence_to_unmet_needs_mapping_rows") or [])
        if str(r.get("addresses_unmet_need")).strip().lower() in ("true", "1")
    ][:MAX_MAPPING_ROWS]
    return clean_nan({
        "aggregate_score": payload.get("unmet_need_score"),
        "summary_table": report_input.get("summary_table"),
        "weights_used": scoring.get("weights_used"),
        "mapping_row_count": scoring.get("clinical_trial_evidence_to_unmet_needs_mapping_row_count"),
        "scored_unmet_needs_count": scoring.get("molecule_level_unmet_needs_count"),
        "top_scored_unmet_needs": [
            {
                "unmet_need": r.get("unmet_need"), "category": r.get("category"), "country": r.get("country"),
                "dimension": r.get("score_dimension"), "unmet_need_score": r.get("unmet_need_score"),
                "evidence_impact_score": r.get("evidence_impact_score"),
                "weighted_score": r.get("weighted_unmet_need_score"),
                "score_rationale": _short(r.get("unmet_need_score_rationale")),
                "evidence_rationale": _short(r.get("evidence_score_rationale")),
            }
            for r in top_scored
        ],
        "trial_evidence_addressing_needs": [
            {
                "trial_id": r.get("trial_id"), "unmet_need": r.get("unmet_need"), "country": r.get("country"),
                "evidence_strength": r.get("evidence_strength"), "endpoint": _short(r.get("relevant_endpoint")),
                "explanation": _short(r.get("explanation")), "phase": r.get("phase"),
                "trial_size": r.get("trial_size"), "sources": _short(r.get("search_sources_used")),
            }
            for r in mapping
        ],
    })


def payload_to_row(payload: dict, created_at: Any = None) -> dict:
    """Flatten one cached output payload into an eval row."""
    scoring = payload.get("scoring") or {}
    content = (payload.get("report") or {}).get("content") or {}
    summary = (payload.get("report_input_data") or {}).get("summary_table") or {}
    return {
        "drug_name": payload.get("molecule_name"),
        "created_at": created_at,
        "score": payload.get("unmet_need_score"),
        "rationale": payload.get("rationale"),
        "report_executive_summary": content.get("Executive Summary"),
        "report_unmet_needs_addressed": content.get("Unmet Needs Addressed with Clinical Evidence"),
        "total_trials": summary.get("total_trials"),
        "total_relevant_unmet_needs": summary.get("total_relevant_unmet_needs"),
        "scored_unmet_needs_count": scoring.get("molecule_level_unmet_needs_count"),
        "scored_rows": json.dumps(clean_nan(scoring.get("molecule_level_unmet_needs_rows") or []), default=str),
        "score_summary": json.dumps(clean_nan({
            "aggregate_score": payload.get("unmet_need_score"),
            "scored_unmet_needs_count": scoring.get("molecule_level_unmet_needs_count"),
            "summary_table": summary,
        }), default=str),
        "weights_used": json.dumps(clean_nan(scoring.get("weights_used")), default=str),
        "pipeline_data": json.dumps(build_pipeline_data(payload), default=str),
        "cache_gcs_uri": payload.get("cache_gcs_uri"),
        "report_gcs_uri": (payload.get("report") or {}).get("base_report_gcs_uri"),
    }


def payload_gcs_path(molecule_name: str) -> str:
    return _payload_gcs_path(molecule_name, UNMET_NEEDS_DIMENSION_NAME)


def _is_scored(payload: dict) -> bool:
    return payload.get("unmet_need_score") is not None and payload.get("status") != "skipped_no_incremental_trials"


def load_unmet_needs_rows(molecules: list[str]) -> pd.DataFrame:
    """Latest cached payload per molecule from GCS, one eval row each (skipped runs are left out)."""
    return load_payload_rows(molecules, UNMET_NEEDS_DIMENSION_NAME, payload_to_row, is_scored=_is_scored)


def load_rows_from_payload_files(paths: list[str | Path]) -> pd.DataFrame:
    """Offline alternative: build eval rows from payload JSON files on disk."""
    return _load_files(paths, payload_to_row)
