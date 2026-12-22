from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

import pandas as pd

from config import GEMINI_MODEL
from src.dataset_profiler import build_dataset_profile, infer_dataset_types, is_sensitive_column
from src.llm_service import (
    LLMServiceError,
    _create_gemini_client,
    _raise_provider_error,
    _validated_google_api_key,
)

logger = logging.getLogger(__name__)
MAX_INSIGHTS = 35
MAX_NUMERIC_INSIGHT_COLUMNS = 8
MAX_CATEGORICAL_INSIGHT_COLUMNS = 8


def _parse_insight_response(content: str) -> dict[str, Any]:
    text = content.strip().lstrip("\ufeff")
    candidates = [text]
    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(
            r"```(?:json)?\s*(.*?)```",
            text,
            re.DOTALL | re.IGNORECASE,
        )
    )
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            payload = None
        if isinstance(payload, dict) and "insights" in payload:
            return payload
        for match in re.finditer(r"\{", candidate):
            try:
                payload, _ = decoder.raw_decode(candidate[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "insights" in payload:
                return payload
    raise LLMServiceError("Gemini returned malformed business-insight JSON.")


def _insight(
    insight_id: str,
    title: str,
    category: str,
    evidence: list[str],
    explanation: str,
    significance: str,
    action: str | None = None,
) -> dict[str, Any]:
    return {
        "id": insight_id,
        "title": title,
        "category": category,
        "evidence": evidence,
        "explanation": explanation,
        "business_significance": significance,
        "suggested_action": action,
    }


def calculate_local_insights(frame: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("The uploaded dataset has no rows or columns to analyze.")

    data = infer_dataset_types(frame)
    profile = build_dataset_profile(data)
    dimensions = profile["dimensions"]
    missing_count = sum(int(column["missing_count"]) for column in profile["columns"])
    columns_with_missing = [
        column["name"] for column in profile["columns"] if column["missing_count"]
    ]
    insights = [
        _insight(
            "dataset_overview",
            "Dataset overview",
            "Dataset Overview",
            [
                f"{dimensions['rows']:,} rows and {dimensions['columns']:,} columns",
                f"{profile['duplicate_rows']:,} duplicate rows",
                f"{missing_count:,} missing cells",
            ],
            "Summarizes the uploaded dataset's size and overall completeness.",
            "Use the dataset dimensions and quality measures as context for the findings below.",
        )
    ]

    completeness_evidence = [f"{missing_count:,} missing cells"]
    if columns_with_missing:
        visible_columns = [
            column for column in columns_with_missing if not is_sensitive_column(column)
        ]
        if visible_columns:
            completeness_evidence.append(f"Columns with missing values: {', '.join(visible_columns[:8])}")
        elif missing_count:
            completeness_evidence.append("Missing values occur in sensitive-name columns")
    else:
        completeness_evidence.append("No missing cells")
    insights.append(
        _insight(
            "data_completeness",
            "Data completeness",
            "Data Quality Issues",
            completeness_evidence,
            "Checks how many dataset cells are missing.",
            "Missingness can affect comparisons and statistical summaries.",
            "Review whether missing values are expected before deciding how to handle them."
            if missing_count
            else None,
        )
    )
    duplicate_count = int(profile["duplicate_rows"])
    insights.append(
        _insight(
            "duplicate_records",
            "Exact duplicate-row check",
            "Data Quality Issues",
            [f"{duplicate_count:,} duplicate rows"],
            "Checks for rows that are identical across all columns.",
            "Duplicates can inflate counts; no exact duplicate rows were detected."
            if not duplicate_count
            else "Duplicate rows can inflate counts and affect downstream analyses.",
            "Confirm whether the repeated rows are valid events or duplicate imports."
            if duplicate_count
            else None,
        )
    )

    type_counts: dict[str, int] = {}
    for column_profile in profile["columns"]:
        detected_type = str(column_profile["type"])
        type_counts[detected_type] = type_counts.get(detected_type, 0) + 1
    type_evidence = [
        f"{detected_type}: {count:,}"
        for detected_type, count in sorted(type_counts.items())
    ]
    insights.append(
        _insight(
            "column_type_mix",
            "Detected column types",
            "Dataset Overview",
            type_evidence or ["No column types detected"],
            "Summarizes the inferred data types without including raw values.",
            "The available field types determine which statistical comparisons are appropriate.",
        )
    )

    visible_columns = [
        column for column in data.columns if not is_sensitive_column(str(column))
    ]
    distinct_counts = [int(data[column].nunique(dropna=True)) for column in visible_columns]
    diversity_evidence = [
        f"Fields inspected: {len(distinct_counts):,}",
        (
            f"Median distinct values per field: {float(pd.Series(distinct_counts).median()):,.1f}"
            if distinct_counts
            else "No non-sensitive-name fields were available for this aggregate"
        ),
    ]
    insights.append(
        _insight(
            "value_diversity",
            "Value diversity across fields",
            "Dataset Overview",
            diversity_evidence,
            "Summarizes the number of distinct values per field without exposing individual values.",
            "Fields with different levels of variation support different kinds of grouping and comparison.",
        )
    )

    numeric_columns = [
        str(column)
        for column in data.select_dtypes(include="number").columns
        if not pd.api.types.is_bool_dtype(data[column])
        and not is_sensitive_column(str(column))
    ][:MAX_NUMERIC_INSIGHT_COLUMNS]
    numeric_findings: list[tuple[str, pd.Series, dict[str, float | int | None]]] = []
    for column in numeric_columns:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        if values.empty:
            continue
        mean = float(values.mean())
        median = float(values.median())
        standard_deviation = float(values.std()) if len(values) > 1 else None
        statistics: dict[str, float | int | None] = {
            "observations": int(values.count()),
            "mean": mean,
            "median": median,
            "standard_deviation": standard_deviation,
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
        numeric_findings.append((column, values, statistics))
        dispersion = (
            f"standard deviation {standard_deviation:,.3g}"
            if standard_deviation is not None
            else "standard deviation unavailable for one observation"
        )
        insights.append(
            _insight(
                f"numeric_{len(numeric_findings)}",
                f"{column} statistical summary",
                "Key Statistical Findings",
                [
                    f"{int(values.count()):,} non-missing observations",
                    f"Mean {mean:,.3g}; median {median:,.3g}",
                    f"Range {float(values.min()):,.3g} to {float(values.max()):,.3g}",
                    dispersion,
                ],
                f"Summarizes the observed distribution of {column}.",
                "The mean and median together help show the typical value and potential skew.",
            )
        )

        q1, q3 = values.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        low_bound = float(q1 - 1.5 * iqr)
        high_bound = float(q3 + 1.5 * iqr)
        outlier_count = int(((values < low_bound) | (values > high_bound)).sum())
        if outlier_count:
            insights.append(
                _insight(
                    f"outliers_{len(numeric_findings)}",
                    f"Potential unusual values in {column}",
                    "Outlier Detection",
                    [
                        f"{outlier_count:,} observations outside the 1.5×IQR bounds",
                        f"Bounds: {low_bound:,.3g} to {high_bound:,.3g}",
                    ],
                    "The 1.5×IQR rule flags values outside the observed interquartile range.",
                    "These values may be valid extremes or data-quality issues; the rule alone does not determine which.",
                    "Review the flagged observations against the source and domain context.",
                )
            )

    categorical_columns = [
        str(column)
        for column in data.columns
        if not pd.api.types.is_numeric_dtype(data[column])
        and not pd.api.types.is_datetime64_any_dtype(data[column])
        and not is_sensitive_column(str(column))
        and 1 < data[column].nunique(dropna=True) <= 50
    ][:MAX_CATEGORICAL_INSIGHT_COLUMNS]
    for index, column in enumerate(categorical_columns, start=1):
        counts = data[column].dropna().astype(str).value_counts().head(5)
        if counts.empty:
            continue
        total = int(data[column].notna().sum())
        top = counts.index[0]
        top_count = int(counts.iloc[0])
        top_percent = top_count / total * 100 if total else 0
        top_values = (
            "; ".join(f"{value[:80]}: {int(count):,}" for value, count in counts.items())
            if len(data) >= 10
            else "Category labels omitted because the dataset has fewer than 10 rows"
        )
        top_category_evidence = (
            f"Most common: {top[:80]} ({top_count:,}, {top_percent:.1f}%)"
            if len(data) >= 10
            else f"Most common category count: {top_count:,} ({top_percent:.1f}%); label omitted"
        )
        insights.append(
            _insight(
                f"category_{index}",
                f"{column} category distribution",
                "Category Analysis",
                [
                    f"{int(data[column].nunique(dropna=True)):,} observed categories",
                    top_category_evidence,
                    f"Top counts: {top_values}",
                ],
                f"Shows the most frequent observed values in {column}.",
                "Category concentration can inform segmentation and comparisons, but does not explain why groups differ.",
            )
        )

    date_columns = [
        column
        for column in data.select_dtypes(include=["datetime", "datetimetz"]).columns
        if not is_sensitive_column(str(column))
    ][:3]
    for index, column in enumerate(date_columns, start=1):
        dates = data[column].dropna()
        if dates.empty:
            continue
        insights.append(
            _insight(
                f"date_range_{index}",
                f"{column} time coverage",
                "Important Trends",
                [
                    f"{len(dates):,} parseable dates",
                    f"From {dates.min().date().isoformat()} to {dates.max().date().isoformat()}",
                ],
                f"Describes the observed time span in {column}.",
                "The date range determines which periods are available for trend comparisons.",
            )
        )

    if len(numeric_findings) >= 2:
        numeric_frame = pd.DataFrame(
            {column: values for column, values, _ in numeric_findings}
        )
        correlations = numeric_frame.corr(min_periods=2)
        pairs = []
        for left_index, left in enumerate(correlations.columns):
            for right in correlations.columns[left_index + 1:]:
                coefficient = correlations.loc[left, right]
                if pd.notna(coefficient):
                    pairs.append((abs(float(coefficient)), left, right, float(coefficient)))
        pairs.sort(reverse=True)
        for index, (_, left, right, coefficient) in enumerate(pairs[:3], start=1):
            if not math.isfinite(coefficient):
                continue
            insights.append(
                _insight(
                    f"correlation_{index}",
                    f"Relationship between {left} and {right}",
                    "Correlation Findings",
                    [f"Pearson correlation: {coefficient:.3f}"],
                    f"The two numeric columns have an observed linear correlation of {coefficient:.3f}.",
                    "Correlation describes association in this dataset and does not establish causation.",
                )
            )

    return profile, insights[:MAX_INSIGHTS]


def _generate_narratives(
    findings: list[dict[str, Any]],
    api_key: str,
    model: str,
) -> dict[str, dict[str, str | None]]:
    api_key = _validated_google_api_key(api_key)
    system_message = (
        "You are explaining statistics already calculated by Python for a business user. "
        "Return exactly one JSON object with key 'insights'. For every supplied finding, "
        "return its unchanged id and concise strings for explanation and business_significance, "
        "plus suggested_action as a string or null. Do not add findings, column names, numbers, "
        "causal claims, or statistics that are not in the supplied evidence. State uncertainty "
        "when the evidence does not establish a cause. Do not return Markdown."
    )
    prompt = (
        "Explain these Python-verified findings. Preserve every id exactly, and do not invent "
        "or calculate any new facts:\n"
        f"{json.dumps(findings, ensure_ascii=True, separators=(',', ':'), allow_nan=False)}"
    )
    try:
        from google.genai import types
        from google.genai.errors import APIError
        import httpx

        with _create_gemini_client(api_key) as client:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_message,
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
    except (APIError, httpx.TransportError) as exc:
        _raise_provider_error(exc)

    content = getattr(response, "text", None)
    if not isinstance(content, str) or not content.strip():
        raise LLMServiceError("Gemini returned no business-insight explanations.")
    payload = _parse_insight_response(content)
    if not isinstance(payload, dict) or not isinstance(payload.get("insights"), list):
        raise LLMServiceError("Gemini did not return the expected business-insight structure.")

    expected_ids = {finding["id"] for finding in findings}
    narratives: dict[str, dict[str, str | None]] = {}
    for item in payload["insights"]:
        if not isinstance(item, dict):
            raise LLMServiceError("Gemini returned a malformed business insight.")
        insight_id = item.get("id")
        explanation = item.get("explanation")
        significance = item.get("business_significance")
        action = item.get("suggested_action")
        if (
            insight_id not in expected_ids
            or insight_id in narratives
            or not isinstance(explanation, str)
            or not explanation.strip()
            or not isinstance(significance, str)
            or not significance.strip()
            or (action is not None and not isinstance(action, str))
        ):
            raise LLMServiceError("Gemini returned an invalid business-insight explanation.")
        narratives[insight_id] = {
            "explanation": explanation[:800],
            "business_significance": significance[:800],
            "suggested_action": action[:500] if action else None,
        }
    if set(narratives) != expected_ids:
        raise LLMServiceError("Gemini omitted one or more verified business insights.")
    return narratives


def generate_automatic_insights(
    frame: pd.DataFrame,
    api_key: str | None,
    model: str = GEMINI_MODEL,
) -> dict[str, Any]:
    profile, findings = calculate_local_insights(frame)
    result = {
        "profile": profile,
        "statistics": {
            "dimensions": profile["dimensions"],
            "duplicate_rows": profile["duplicate_rows"],
            "missing_cells": sum(int(column["missing_count"]) for column in profile["columns"]),
            "numeric_summary": profile["numeric_summary"],
            "category_frequencies": profile["category_frequencies"],
            "date_ranges": profile["date_ranges"],
        },
        "insights": findings,
        "ai_status": "not_configured",
        "ai_warning": None,
    }
    if not api_key:
        return result

    narratives_input = [
        {
            "id": insight["id"],
            "title": insight["title"],
            "category": insight["category"],
            "evidence": insight["evidence"],
        }
        for insight in findings
    ]
    try:
        narratives = _generate_narratives(narratives_input, api_key, model)
    except LLMServiceError as exc:
        logger.warning("Gemini insight explanations were unavailable: %s", exc)
        result["ai_status"] = "unavailable"
        result["ai_warning"] = str(exc)
        return result

    for insight in findings:
        insight.update(narratives[insight["id"]])
    result["ai_status"] = "generated"
    return result
