"""Spec-driven LLM evals shared by dimensions whose evals mirror the MoA / serious-safety evals.

A `DimensionEvalSpec` describes one dimension (judged text fields, scoring rubric, what a relevant source is, where
its saved sources live). The functions here then implement the same metrics as moa_innovation/evals:

* claim verification (claim precision), against saved web sources (web_fetch) and the run's `pipeline_data`
* context precision, the share of retrieved web sources that are relevant
* field relevance and claim relevance
* an LLM faithfulness judge

Each `<dimension>/evals/*.py` module is a thin wrapper that binds its own spec.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from medical_potential.config import CLAUDE_SONNET_MODEL
from medical_potential.grounding_sources import load_saved_sources
from medical_potential.moa_innovation.evals.utils import call_claude_json, source_key, text_value

logger = logging.getLogger(__name__)

CLAIMS_PER_CALL = 6
MAX_SOURCES_IN_PROMPT = 60
SOURCES_PER_CALL = 40
CLAIM_BATCH = 40
CLAIM_LABELS = ("direct", "contextual", "irrelevant")
VERDICTS = ("relevant", "irrelevant", "cannot_tell")


@dataclass(frozen=True)
class DimensionEvalSpec:
    label: str                       # e.g. "Tolerability & Patient Burden"
    dimension_dir: Path              # dimension directory; saved sources live in <it>/sources/
    report_fields: tuple[str, ...]   # judged text columns of an eval row
    field_questions: dict[str, str]  # per-field question used for field relevance
    rubric: str                      # scoring rules shown to the faithfulness judge
    claim_scope: str                 # what kinds of claims to extract
    source_guidance: str             # per-field guidance for claim verification
    relevant_source_definition: str  # what makes a retrieved source relevant
    score_label: str                 # e.g. "tolerability score (1-5, higher is better)"
    context_columns: tuple[str, ...] = ()  # extra row columns shown to the faithfulness judge


def field_short_name(field: str) -> str:
    return field.removeprefix("report_")


def _saved(spec: DimensionEvalSpec, row: pd.Series) -> dict:
    return load_saved_sources(spec.dimension_dir, row.get("drug_name", ""), row.get("created_at"))


def _norm_url(url: str | None) -> str:
    return (url or "").strip().rstrip("/").lower()


def _header(spec: DimensionEvalSpec, row: pd.Series) -> str:
    return f"Drug: {row.get('drug_name')}\nAssigned {spec.score_label}: {row.get('score')}"


# --- claim verification -------------------------------------------------------------


def _claim_prompt(spec: DimensionEvalSpec, row: pd.Series) -> str:
    sections = "\n\n".join(
        f"{field}: {text_value(row, field)}" for field in spec.report_fields if text_value(row, field)
    )
    return f"""Extract atomic, independently checkable factual claims from this {spec.label} assessment of a drug.
{_header(spec, row)}

{sections}

{spec.claim_scope}
Exclude opinions, recommendations, score judgements, statements about how the score was derived, and claims that cannot be checked externally.
Return JSON only as {{"claims": [{{"claim_id": "c1", "field": "source field", "claim": "one factual claim"}}]}}."""


def extract_claims(spec: DimensionEvalSpec, row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> list[dict]:
    result, _ = call_claude_json(_claim_prompt(spec, row), model=model)
    claims = result.get("claims", []) if isinstance(result, dict) else []
    return [dict(claim, source_key=source_key(row), drug_name=row.get("drug_name")) for claim in claims]


def _sources_block(sources: list[dict]) -> str:
    lines = [
        f"- {s['url']} | {s.get('title') or 'untitled'} | used in: {', '.join(s['steps'])}"
        for s in sources[:MAX_SOURCES_IN_PROMPT]
    ]
    return "\n".join(lines) if lines else "(no saved web sources for this run; use the pipeline data only)"


def _verify_prompt(spec: DimensionEvalSpec, claims: list[dict], row: pd.Series, sources: list[dict]) -> str:
    fetch_note = (
        "Verify each claim by fetching the web sources listed below with the web_fetch tool and by checking the pipeline data."
        if sources
        else "No web sources are available; check each claim against the pipeline data only."
    )
    return f"""You are an evidence reviewer for a {spec.label} assessment of a drug. {fetch_note} Do not accept the generated report as evidence.

{_header(spec, row)}

Pipeline data (structured evidence the assessment was built from):
{text_value(row, 'pipeline_data')}

Web sources the assessment drew on (the only URLs web_fetch can open):
{_sources_block(sources)}

You cannot search. A claim that neither the pipeline data nor a fetched page addresses is "unverifiable".

Claims:
{json.dumps(claims, indent=2, default=str)}

Source-type guidance by field:
{spec.source_guidance}

Rules:
1. Check that the evidence concerns this drug, its dose and indication, and the right time period. Evidence about a related molecule is not direct evidence.
2. Absence of evidence is "unverifiable", not "contradicted". Mark "contradicted" only when reliable evidence directly conflicts with the claim.
3. Separate what the evidence reports from your interpretation. Do not infer causality from an indirect association.
4. Cite only pages you actually fetched. Never construct, shorten or guess a URL.
5. For each claim write 2-4 sentences naming the specific finding and the authority of the evidence; for unverifiable claims say what was checked and what was missing.
6. Set evidence_basis to "web_source" when a fetched page supports or contradicts the claim, "pipeline_data" when only the pipeline data does, otherwise "none".

Return JSON only as {{"verifications": [{{"claim_id": "c1", "verdict": "supported|contradicted|unverifiable", "evidence_basis": "web_source|pipeline_data|none", "evidence": "2-4 sentences", "sources": [{{"title": "title or organisation", "url": "retrieved URL"}}]}}]}}.
Return one verification for every input claim, preserving each claim_id. Use an empty sources list when no page was fetched."""


def _verify_batch(spec, batch: list[dict], row: pd.Series, saved: dict, model: str) -> list[dict]:
    kwargs = {}
    if saved["sources"]:
        kwargs = {"fetch_urls": [s["url"] for s in saved["sources"]], "max_web_fetches": max(6, len(batch) * 2)}
    result, citations = call_claude_json(_verify_prompt(spec, batch, row, saved["sources"]), model=model, **kwargs)
    retrieved = {_norm_url(c["url"]) for c in citations}
    saved_urls = {_norm_url(s["url"]) for s in saved["sources"]}
    verifications = result.get("verifications", []) if isinstance(result, dict) else []
    by_id = {}
    for item in verifications:
        cited = [src for src in (item.get("sources") or []) if isinstance(src, dict)]
        by_id[item.get("claim_id")] = {
            **item,
            # Only URLs the fetch tool actually retrieved count as real web evidence.
            "verified_sources": [
                {**src, "in_saved_sources": _norm_url(src.get("url")) in saved_urls}
                for src in cited
                if _norm_url(src.get("url")) in retrieved
            ],
            "unretrieved_cited_urls": [s.get("url") for s in cited if _norm_url(s.get("url")) not in retrieved],
            "search_scope": "saved_sources_fetch_and_pipeline_data" if saved["sources"] else "pipeline_data",
        }
    missing = {"verdict": "error", "evidence": "Verifier returned no result for this claim", "verified_sources": []}
    return [{**claim, **by_id.get(claim.get("claim_id"), missing)} for claim in batch]


def verify_claims(spec, claims: list[dict], row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> list[dict]:
    if not claims:
        return []
    saved = _saved(spec, row)
    if not saved["sources"]:
        logger.warning("No saved sources found for %s; claims are checked against pipeline data only", row.get("drug_name"))
    verified: list[dict] = []
    for start in range(0, len(claims), CLAIMS_PER_CALL):
        batch = claims[start : start + CLAIMS_PER_CALL]
        try:
            verified.extend(_verify_batch(spec, batch, row, saved, model))
        except Exception as error:
            logger.exception("Claim verification batch failed for %s", row.get("drug_name"))
            verified.extend(
                {**c, "verdict": "error", "evidence": f"Verification failed: {error}", "verified_sources": []}
                for c in batch
            )
    return [{**claim, "sources_file": saved["file"]} for claim in verified]


def _safe_extract(spec, row: pd.Series, model: str) -> list[dict]:
    try:
        return extract_claims(spec, row, model)
    except Exception:
        logger.exception("Claim extraction failed for %s", row.get("drug_name"))
        return []


def run_claim_verification(spec, rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    records = []
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(rows)))) as executor:
        extracted = list(executor.map(lambda item: _safe_extract(spec, item[1], model), rows.iterrows()))
    for (_, row), claims in zip(rows.iterrows(), extracted):
        records.extend(verify_claims(spec, claims, row, model))
    return pd.DataFrame(records)


# --- context precision --------------------------------------------------------------


def _context_prompt(spec, row: pd.Series, batch: list[dict], fetch_pages: bool) -> str:
    listing = "\n".join(
        f"{i['id']}. title: {i.get('title') or 'untitled'} | domain: {i.get('domain') or 'unknown'} "
        f"| url: {i['url']} | used in: {', '.join(i.get('steps') or [])}"
        for i in batch
    )
    how = (
        "Fetch each page with the web_fetch tool when the title and URL are not enough to decide."
        if fetch_pages
        else "Judge from the title, domain, URL and the step it was used in. You cannot open the pages."
    )
    return f"""You are auditing the web sources retrieved for a {spec.label} assessment of a drug.
{_header(spec, row)}

{spec.relevant_source_definition}
A source is "irrelevant" when it concerns an unrelated drug or disease, is generic or promotional content with no
evidence value for this assessment, or is an unrelated website. Use "cannot_tell" only when the information given is not enough to decide.

{how}

Sources:
{listing}

Return JSON only as {{"sources": [{{"id": 1, "verdict": "relevant|irrelevant|cannot_tell", "reason": "one short sentence"}}]}}.
Return one entry for every source id."""


def _judge_context_batch(spec, row, batch, model, fetch_pages) -> list[dict]:
    kwargs = {}
    if fetch_pages:
        kwargs = {"fetch_urls": [i["url"] for i in batch], "max_web_fetches": min(20, max(6, len(batch)))}
    result, _ = call_claude_json(_context_prompt(spec, row, batch, fetch_pages), model=model, **kwargs)
    entries = result.get("sources", []) if isinstance(result, dict) else []
    by_id = {e.get("id"): e for e in entries if isinstance(e, dict)}
    judged = []
    for item in batch:
        entry = by_id.get(item["id"], {})
        verdict = str(entry.get("verdict", "")).strip().lower()
        judged.append({
            **item,
            "verdict": verdict if verdict in VERDICTS else "cannot_tell",
            "reason": entry.get("reason", "Judge returned no result for this source"),
        })
    return judged


def judge_context_precision(spec, row: pd.Series, model: str = CLAUDE_SONNET_MODEL, fetch_pages: bool = False) -> dict:
    saved = _saved(spec, row)
    base = {"source_key": source_key(row), "drug_name": row.get("drug_name"), "sources_file": saved["file"]}
    if not saved["sources"]:
        return {**base, "sources_total": 0, "context_error": "no saved sources found for this run"}

    sources = [{"id": i + 1, **s} for i, s in enumerate(saved["sources"])]
    judged: list[dict] = []
    for start in range(0, len(sources), SOURCES_PER_CALL):
        batch = sources[start : start + SOURCES_PER_CALL]
        try:
            judged.extend(_judge_context_batch(spec, row, batch, model, fetch_pages))
        except Exception as error:
            logger.exception("Context precision batch failed for %s", row.get("drug_name"))
            judged.extend({**i, "verdict": "error", "reason": f"Judging failed: {error}"} for i in batch)

    # Failed batches are excluded from the denominator so an API error does not read as irrelevance.
    scored = [i for i in judged if i["verdict"] != "error"]
    relevant = [i for i in scored if i["verdict"] == "relevant"]
    by_step: dict[str, dict] = {}
    for item in scored:
        for step in item.get("steps") or []:
            stats = by_step.setdefault(step, {"total": 0, "relevant": 0})
            stats["total"] += 1
            stats["relevant"] += item["verdict"] == "relevant"
    for stats in by_step.values():
        stats["precision"] = stats["relevant"] / stats["total"] if stats["total"] else None

    return {
        **base,
        "sources_total": len(judged),
        "sources_relevant": len(relevant),
        "sources_irrelevant": sum(i["verdict"] == "irrelevant" for i in scored),
        "sources_cannot_tell": sum(i["verdict"] == "cannot_tell" for i in scored),
        "sources_error": len(judged) - len(scored),
        "context_precision_score": len(relevant) / len(scored) if scored else None,
        "context_precision_by_step": by_step,
        "context_details": judged,
    }


def _safe_context(spec, row, model, fetch_pages) -> dict:
    try:
        return judge_context_precision(spec, row, model, fetch_pages)
    except Exception as error:
        logger.exception("Context precision failed for %s", row.get("drug_name"))
        return {"source_key": source_key(row), "drug_name": row.get("drug_name"), "context_error": str(error)}


def run_context_precision(spec, rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL, fetch_pages: bool = False) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    with ThreadPoolExecutor(max_workers=min(5, len(rows))) as executor:
        results = list(executor.map(lambda item: _safe_context(spec, item[1], model, fetch_pages), rows.iterrows()))
    return pd.DataFrame(results)


# --- relevance ----------------------------------------------------------------------


def _field_prompt(spec, row: pd.Series) -> str:
    sections = "\n\n".join(
        f"[{field}]\nQuestion this field must answer: {spec.field_questions[field]}\nText: {text_value(row, field) or '(empty)'}"
        for field in spec.report_fields
    )
    return f"""Judge the RELEVANCE of each field in a {spec.label} assessment.
Relevance means the text answers its own question for THIS drug. It does not mean the text is true.
{_header(spec, row)}

{sections}

Rate each field 1-5:
5 = directly and specifically answers the question for this drug, with no padding.
4 = answers the question, with minor generic or off-topic content.
3 = partly answers it; substantial generic class-level content or a missing sub-part.
2 = mostly off-topic, generic, or about a different drug or indication.
1 = does not answer the question, or is empty.
Also mark `drug_specific` true only when the text makes statements about this drug itself, not just the class.

Return JSON only as {{"fields": [{{"field": "{spec.report_fields[0]}", "score": 4, "drug_specific": true, "rationale": "one or two sentences"}}]}}.
Return one entry for every field listed above."""


def judge_field_relevance(spec, row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> dict:
    result, _ = call_claude_json(_field_prompt(spec, row), model=model)
    entries = result.get("fields", []) if isinstance(result, dict) else []
    by_field = {e.get("field"): e for e in entries if isinstance(e, dict)}

    record: dict = {"source_key": source_key(row), "drug_name": row.get("drug_name")}
    scores = []
    for field in spec.report_fields:
        entry = by_field.get(field, {})
        try:
            score = min(5, max(1, int(entry.get("score"))))
        except (TypeError, ValueError):
            score = None
        record[f"relevance_{field_short_name(field)}"] = score
        if score is not None:
            scores.append(score)
    record["field_relevance_mean"] = sum(scores) / len(scores) if scores else None
    record["field_relevance_score"] = (record["field_relevance_mean"] - 1) / 4 if scores else None
    record["fields_not_drug_specific"] = sum(
        1 for field in spec.report_fields if by_field.get(field, {}).get("drug_specific") is False
    )
    record["relevance_details"] = {"fields": entries}
    return record


def _safe_field_relevance(spec, row, model) -> dict:
    try:
        return judge_field_relevance(spec, row, model)
    except Exception as error:
        logger.exception("Field relevance failed for %s", row.get("drug_name"))
        return {"source_key": source_key(row), "drug_name": row.get("drug_name"), "relevance_error": str(error)}


def run_field_relevance(spec, rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    with ThreadPoolExecutor(max_workers=min(5, len(rows))) as executor:
        results = list(executor.map(lambda item: _safe_field_relevance(spec, item[1], model), rows.iterrows()))
    return pd.DataFrame(results)


def _claim_relevance_prompt(spec, row: pd.Series, batch: list[dict]) -> str:
    listing = "\n".join(f"{i['id']}. [{i.get('field')}] {i.get('claim')}" for i in batch)
    return f"""Judge whether each factual claim bears on the {spec.label} assessment of this drug.
{_header(spec, row)}

Labels:
- direct: the claim is specific to this drug and is evidence for or against the assigned score.
- contextual: the claim is about the drug class, indication, comparator or evidence base, and is needed to interpret the score, but is not specific to this drug's results.
- irrelevant: the claim is generic background, trivia, or does not affect the score.

Claims:
{listing}

Return JSON only as {{"claims": [{{"id": 1, "label": "direct|contextual|irrelevant"}}]}}. Return one entry for every claim id."""


def run_claim_relevance(spec, claim_rows: pd.DataFrame, rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    """Label every extracted claim as direct / contextual / irrelevant. Returns one row per claim."""
    if claim_rows.empty or "claim" not in claim_rows.columns:
        return pd.DataFrame()
    rows_by_key = {source_key(row): row for _, row in rows.iterrows()}
    labelled = []
    for key, group in claim_rows.groupby("source_key"):
        row = rows_by_key.get(key)
        claims = [
            {"id": i + 1, "field": c.get("field"), "claim": c.get("claim"), "_position": pos}
            for i, (pos, c) in enumerate(group.iterrows())
        ]
        for start in range(0, len(claims), CLAIM_BATCH):
            batch = claims[start : start + CLAIM_BATCH]
            labels: dict = {}
            error = None
            try:
                if row is None:
                    raise ValueError(f"no source row found for {key}")
                result, _ = call_claude_json(_claim_relevance_prompt(spec, row, batch), model=model)
                entries = result.get("claims", []) if isinstance(result, dict) else []
                labels = {e.get("id"): str(e.get("label", "")).strip().lower() for e in entries if isinstance(e, dict)}
            except Exception as exc:
                logger.exception("Claim relevance batch failed for %s", key)
                error = str(exc)
            for item in batch:
                label = labels.get(item["id"])
                labelled.append({
                    "source_key": key,
                    "drug_name": group.loc[item["_position"]].get("drug_name"),
                    "field": item["field"],
                    "claim": item["claim"],
                    "claim_relevance": label if label in CLAIM_LABELS else "error",
                    "claim_relevance_error": error,
                })
    return pd.DataFrame(labelled)


# --- faithfulness judge -------------------------------------------------------------


def _faithfulness_prompt(spec, row: pd.Series) -> str:
    output = "\n\n".join(f"{field}: {text_value(row, field)}" for field in spec.report_fields)
    extra = "\n".join(f"{column}: {text_value(row, column)}" for column in spec.context_columns)
    return f"""Judge whether this {spec.label} output is internally supported by its own text and scoring evidence.
{_header(spec, row)}

Text under review:
{output}

Scoring evidence recorded by the pipeline:
{extra}

Rubric:
{spec.rubric}

Return JSON only using this schema:
- score_supported: boolean; true when the text and recorded evidence provide sufficient support for the assigned score, otherwise false.
- score_supported_rationale: string; brief explanation.
- why_not_higher_valid: boolean; true when the output appropriately explains what keeps the score from being higher (or, for the top score, that nothing material lowers it); otherwise false.
- why_not_higher_valid_rationale: string; brief explanation.
- internal_consistency: boolean; true when the claims in the text and the recorded evidence do not materially contradict one another, otherwise false.
- internal_consistency_rationale: string; brief explanation of any contradiction or lack of contradiction.
- overall_rating: integer from 1 to 5; overall faithfulness of the assigned assessment (1 poorly supported, 5 strongly supported).
- overall_rating_rationale: string; 2-4 sentences explaining how the decisions and evidence support the rating."""


def judge_row(spec, row: pd.Series, model: str = CLAUDE_SONNET_MODEL) -> dict:
    faithfulness, _ = call_claude_json(_faithfulness_prompt(spec, row), model=model)
    return {
        "source_key": source_key(row),
        "drug_name": row.get("drug_name"),
        "score_supported": faithfulness.get("score_supported"),
        "score_supported_rationale": faithfulness.get("score_supported_rationale"),
        "why_not_higher_valid": faithfulness.get("why_not_higher_valid"),
        "why_not_higher_valid_rationale": faithfulness.get("why_not_higher_valid_rationale"),
        "internal_consistency": faithfulness.get("internal_consistency"),
        "internal_consistency_rationale": faithfulness.get("internal_consistency_rationale"),
        "faithfulness_score": faithfulness.get("overall_rating"),
        "faithfulness_score_rationale": faithfulness.get("overall_rating_rationale"),
        "judge_details": {"faithfulness": faithfulness},
    }


def _safe_judge_row(spec, row, model) -> dict:
    try:
        return judge_row(spec, row, model)
    except Exception as error:
        logger.exception("LLM judge failed for %s", row.get("drug_name"))
        return {"source_key": source_key(row), "drug_name": row.get("drug_name"), "judge_error": str(error)}


def run_llm_judge(spec, rows: pd.DataFrame, model: str = CLAUDE_SONNET_MODEL) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(rows)))) as executor:
        results = list(executor.map(lambda item: _safe_judge_row(spec, item[1], model), rows.iterrows()))
    return pd.DataFrame(results)


# --- loading cached payloads ----------------------------------------------------------


def clean_nan(value):
    """NaN is not valid JSON; keep the structure but turn NaN into None."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: clean_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_nan(item) for item in value]
    return value


def payload_gcs_path(molecule_name: str, dimension_name: str) -> str:
    from medical_potential.config import GCS_MEDICAL_POTENTIAL_SUBFOLDER, GCS_PIPELINE_CACHE_BASE_PATH

    return (
        f"{GCS_PIPELINE_CACHE_BASE_PATH}/{molecule_name.strip()}/{GCS_MEDICAL_POTENTIAL_SUBFOLDER}/"
        f"{dimension_name}/output_payload.json"
    )


def load_payload_rows(molecules: list[str], dimension_name: str, payload_to_row, is_scored=None) -> pd.DataFrame:
    """Latest cached `output_payload.json` per molecule from GCS, one eval row each.

    `payload_to_row(payload, created_at)` flattens a payload; `is_scored(payload)` (optional) filters out
    payloads that carry no score, e.g. runs skipped because no new trials were found.
    """
    from medical_potential.config import GCS_BUCKET, GCS_PIPELINE_CACHE_BASE_PATH
    from medical_potential.gcp_utils import get_gcs_client

    client = get_gcs_client()
    bucket = client.bucket(GCS_BUCKET)

    # Molecule folders under the cache root, so names can be matched case-insensitively.
    cache_prefix = f"{GCS_PIPELINE_CACHE_BASE_PATH.strip('/')}/"
    listing = client.list_blobs(GCS_BUCKET, prefix=cache_prefix, delimiter="/")
    list(listing)  # prefixes are only populated once the listing has been consumed
    folders = {
        prefix[len(cache_prefix):].strip("/").casefold(): prefix[len(cache_prefix):].strip("/")
        for prefix in listing.prefixes
    }

    rows, missing, unscored = [], [], []
    for molecule in molecules:
        folder = folders.get(molecule.strip().casefold(), molecule.strip())
        path = payload_gcs_path(folder, dimension_name)
        blob = bucket.get_blob(path)
        if blob is None:
            missing.append(f"{molecule!r} (tried gs://{GCS_BUCKET}/{path})")
            continue
        payload = json.loads(blob.download_as_bytes())
        if is_scored is not None and not is_scored(payload):
            unscored.append(f"{molecule!r} (status: {payload.get('status', 'no score in payload')})")
            continue
        payload.setdefault("molecule_name", folder)
        payload.setdefault("cache_gcs_uri", f"gs://{GCS_BUCKET}/{blob.name}")
        rows.append(payload_to_row(payload, created_at=blob.updated.isoformat() if blob.updated else None))

    if unscored:
        print("Cached payload has no score, skipped: " + "; ".join(unscored))
    if missing:
        available = ", ".join(sorted(folders.values())[:30]) or "none found"
        message = (
            f"No cached {dimension_name} payload for: " + "; ".join(missing)
            + f". Molecule folders under gs://{GCS_BUCKET}/{cache_prefix}: {available}. "
            "The molecule must have been run with the same GCS_BUCKET / GCS_PIPELINE_CACHE_BASE_PATH / "
            "GCS_MEDICAL_POTENTIAL_SUBFOLDER settings."
        )
        if not rows:
            raise FileNotFoundError(message)
        print(message)
    if not rows:
        raise FileNotFoundError("No scored payloads found for: " + ", ".join(molecules))
    return pd.DataFrame(rows)


def load_rows_from_payload_files(paths, payload_to_row) -> pd.DataFrame:
    """Offline alternative: build eval rows from payload JSON files on disk."""
    rows = []
    for path in paths:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        modified = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC").isoformat()
        rows.append(payload_to_row(payload, created_at=modified))
    return pd.DataFrame(rows)
