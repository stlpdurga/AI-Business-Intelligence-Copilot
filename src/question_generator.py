from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import pandas as pd

from src.analysis_engine import analyze_dataset_question
from src.dataset_profiler import build_dataset_profile, infer_dataset_types, is_sensitive_column
from src.llm_service import LLMServiceError, generate_query_plan
from src.sql_validator import SQLValidationError, validate_sql

MAX_SUGGESTED_QUESTIONS: int = 20


@dataclass(frozen=True)
class SuggestedQuestions:
    questions: tuple[str, ...]
    limitation: str | None = None


def _column_schema(frame: pd.DataFrame) -> dict[str, str]:
    schema = {}
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            kind = "DATE"
        elif pd.api.types.is_bool_dtype(series) or pd.api.types.is_integer_dtype(series):
            kind = "INTEGER"
        elif pd.api.types.is_numeric_dtype(series):
            kind = "REAL"
        else:
            kind = "TEXT"
        schema[str(column)] = kind
    return schema


def _question_candidates(frame: pd.DataFrame, mode: str) -> list[str]:
    profile = build_dataset_profile(frame)
    type_by_name = {
        str(column["name"]): str(column["type"])
        for column in profile["columns"]
    }
    numeric = [
        column
        for column, kind in type_by_name.items()
        if kind == "numeric" and not is_sensitive_column(column)
    ]
    categories = [
        column
        for column, kind in type_by_name.items()
        if kind == "categorical"
        and not is_sensitive_column(column)
        and frame[column].nunique(dropna=True) > 1
    ]
    dates = [
        column
        for column, kind in type_by_name.items()
        if kind == "datetime" and not is_sensitive_column(column)
    ]

    candidates = [
        "How many rows are in the active dataset?",
        "Summarize the active dataset.",
    ]
    for date_column, measure in product(dates, numeric[:1]):
        candidates.append(
            f"What are the monthly trends for {date_column} and {measure}?"
        )

    for operation in ("average", "total"):
        candidates.extend(f"What is the {operation} {column}?" for column in numeric)

    for operation in ("non-missing", "distinct", "descriptive statistics"):
        if operation == "non-missing":
            candidates.extend(
                f"How many non-missing values are in {column}?"
                for column in numeric
            )
        elif operation == "distinct":
            candidates.extend(
                f"How many distinct values are in {column}?"
                for column in numeric
            )
        else:
            candidates.extend(
                f"Show descriptive statistics for {column}."
                for column in numeric
            )

    for operation in ("records", "most common", "least common", "distinct"):
        for column in categories:
            if operation == "records":
                candidates.append(f"How many records belong to each {column}?")
            elif operation == "distinct":
                candidates.append(f"How many distinct values are in {column}?")
            else:
                candidates.append(f"Which value of {column} is {operation}?")

    for category, measure in product(categories, numeric[:1]):
        candidates.extend(
            (
                f"What is the average {measure} for each {category}?",
                f"What is the total {measure} for each {category}?",
                f"Which {category} has the highest average {measure}?",
            )
        )

    for category, measure in product(categories, numeric[1:]):
        candidates.extend(
            (
                f"What is the average {measure} for each {category}?",
                f"What is the total {measure} for each {category}?",
            )
        )

    for operation in ("minimum", "maximum", "median"):
        candidates.extend(f"What is the {operation} {column}?" for column in numeric)
    candidates.extend(f"What is the range of {column}?" for column in numeric)

    if numeric:
        if mode == "ai":
            candidates.append(
                f"What is the correlation between {numeric[0]} and {numeric[1]}?"
                if len(numeric) > 1
                else f"How many outliers are in {numeric[0]}?"
            )
        candidates.append("Which columns contain missing values?")
    elif any(frame[column].isna().any() for column in frame.columns):
        candidates.append("Which columns contain missing values?")

    return candidates


def _categorical_values(frame: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    profile = build_dataset_profile(frame)
    values = {}
    for column, entries in profile["category_frequencies"].items():
        distinct = frame[column].dropna().astype(str).drop_duplicates()
        if 1 < len(distinct) <= 12 and all(len(value) <= 80 for value in distinct):
            values[column] = tuple(distinct.tolist())
    return values


def _is_answerable(
    question: str,
    frame: pd.DataFrame,
    table_name: str,
    schema: dict[str, str],
    mode: str,
    category_values: dict[str, tuple[str, ...]],
) -> bool:
    try:
        if mode == "ai":
            analysis = analyze_dataset_question(question, frame)
            return analysis.clarification is None

        plan = generate_query_plan(
            question,
            table_name,
            mode="demo",
            schema=schema,
            categorical_values=category_values,
        )
        if plan.clarification or not plan.sql:
            return False
        validate_sql(plan.sql, table_name, schema=schema)
        return True
    except (LLMServiceError, SQLValidationError, ValueError):
        return False


def generate_suggested_questions(
    frame: pd.DataFrame,
    mode: str,
    table_name: str = "orders",
    schema: dict[str, str] | None = None,
) -> SuggestedQuestions:
    if mode not in {"ai", "demo"}:
        raise ValueError("mode must be either 'ai' or 'demo'")
    if frame.empty or frame.shape[1] == 0:
        return SuggestedQuestions((), "The active dataset has no data to analyze.")

    data = infer_dataset_types(frame)
    active_schema = schema or _column_schema(data)
    category_values = _categorical_values(data)
    seen = set()
    accepted = []

    for question in _question_candidates(data, mode):
        normalized = " ".join(question.casefold().split())
        if normalized in seen:
            continue
        seen.add(normalized)
        if not _is_answerable(
            question,
            data,
            table_name,
            active_schema,
            mode,
            category_values,
        ):
            continue
        accepted.append(question)
        if len(accepted) >= MAX_SUGGESTED_QUESTIONS:
            break

    limitation = None
    if len(accepted) < 10:
        limitation = (
            f"This dataset supports {len(accepted)} distinct safe suggestions. "
            "It does not contain enough analyzable fields for ten meaningful questions; "
            "suggestions are not padded with unsupported columns or metrics."
        )
    return SuggestedQuestions(tuple(accepted), limitation)
