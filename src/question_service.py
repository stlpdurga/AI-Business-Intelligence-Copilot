from dataclasses import dataclass
from pathlib import Path

from config import DATABASE_PATH, GEMINI_MODEL
from src.analytics import summarize_results
from src.llm_service import (
    LLMServiceError,
    QueryPlan,
    explain_verified_analysis,
    generate_query_plan,
)
from src.query_executor import QueryResult, execute_query
from src.sql_validator import SQLValidationError, validate_sql


@dataclass
class QuestionAnswer:
    plan: QueryPlan
    result: QueryResult | None
    answer: str | None
    explanation: str | None
    generation_source: str
    fallback_reason: str | None
    explanation_warning: str | None
    validation_status: str
    validation_error: str | None = None


def _fallback_plan(
    question: str,
    table_name: str,
    schema: dict[str, str],
    categorical_values: dict[str, tuple[str, ...]] | None,
    fallback_reason: str | None,
) -> tuple[QueryPlan, str | None]:
    try:
        plan = generate_query_plan(
            question=question,
            table_name=table_name,
            mode="demo",
            schema=schema,
            categorical_values=categorical_values,
        )
    except LLMServiceError as exc:
        clarification = str(exc)
        if fallback_reason:
            clarification = f"{clarification} Gemini was unavailable, so BizInsight tried its local SQL fallback."
        return (
            QueryPlan(
                sql="",
                explanation="",
                assumptions=("No query was executed because the request could not be mapped safely.",),
                mode="local",
                clarification=clarification,
            ),
            fallback_reason,
        )
    return plan, fallback_reason


def _apply_profile_types(schema: dict[str, str], profile: dict) -> dict[str, str]:
    effective_schema = dict(schema)
    for column in profile.get("columns", []):
        name = column.get("name")
        if (
            isinstance(name, str)
            and column.get("type") == "numeric"
            and effective_schema.get(name, "").upper() in {"TEXT", "VARCHAR", "CHAR"}
        ):
            effective_schema[name] = "REAL"
    return effective_schema


def answer_question(
    question: str,
    mode: str,
    table_name: str,
    schema: dict[str, str],
    profile: dict,
    api_key: str | None = None,
    model: str | None = None,
    categorical_values: dict[str, tuple[str, ...]] | None = None,
    database_path: Path = DATABASE_PATH,
) -> QuestionAnswer:
    if mode not in {"AI", "Demo"}:
        raise ValueError("Choose AI Mode or Demo Mode.")
    if not question.strip():
        raise ValueError("Enter a business question first.")

    schema = _apply_profile_types(schema, profile)
    plan: QueryPlan | None = None
    validated = None
    fallback_reason = None
    generation_source = "Demo local SQL rules"

    if mode == "AI":
        generation_source = "Google Gemini"
        feedback = None
        for _ in range(2):
            try:
                plan = generate_query_plan(
                    question=question,
                    table_name=table_name,
                    mode="ai",
                    api_key=api_key,
                    model=model or GEMINI_MODEL,
                    schema=schema,
                    feedback=feedback,
                    categorical_values=categorical_values,
                )
            except LLMServiceError as exc:
                fallback_reason = str(exc)
                plan = None
                break

            if plan.clarification or not plan.sql:
                fallback_reason = "Gemini could not provide a query for this request."
                plan = None
                break
            try:
                validated = validate_sql(plan.sql, table_name, schema=schema)
                break
            except SQLValidationError as exc:
                fallback_reason = f"Gemini SQL did not pass local validation: {exc}"
                feedback = str(exc)
                plan = None

        if plan is None or validated is None:
            plan, fallback_reason = _fallback_plan(
                question,
                table_name,
                schema,
                categorical_values,
                fallback_reason,
            )
            generation_source = "Local SQL fallback"
            if not plan.sql:
                return QuestionAnswer(
                    plan=plan,
                    result=None,
                    answer=None,
                    explanation=plan.clarification,
                    generation_source=generation_source,
                    fallback_reason=fallback_reason,
                    explanation_warning=None,
                    validation_status="needs clarification",
                )
            try:
                validated = validate_sql(plan.sql, table_name, schema=schema)
            except SQLValidationError as exc:
                return QuestionAnswer(
                    plan=plan,
                    result=None,
                    answer=None,
                    explanation=(
                        "The local fallback query did not pass SQL safety validation. "
                        "No query was executed."
                    ),
                    generation_source=generation_source,
                    fallback_reason=fallback_reason,
                    explanation_warning=None,
                    validation_status="rejected",
                    validation_error=str(exc),
                )
    else:
        plan, fallback_reason = _fallback_plan(
            question,
            table_name,
            schema,
            categorical_values,
            None,
        )
        if not plan.sql:
            return QuestionAnswer(
                plan=plan,
                result=None,
                answer=None,
                explanation=plan.clarification,
                generation_source=generation_source,
                fallback_reason=None,
                explanation_warning=None,
                validation_status="needs clarification",
            )
        try:
            validated = validate_sql(plan.sql, table_name, schema=schema)
        except SQLValidationError as exc:
            return QuestionAnswer(
                plan=plan,
                result=None,
                answer=None,
                explanation="The generated SQL did not pass safety validation. No query was executed.",
                generation_source=generation_source,
                fallback_reason=None,
                explanation_warning=None,
                validation_status="rejected",
                validation_error=str(exc),
            )

    if plan is None or validated is None:
        raise SQLValidationError("No safe SQL query was generated.")

    result = execute_query(validated.sql, table_name, database_path)
    if result.status != "success" and mode == "AI" and generation_source == "Google Gemini":
        fallback_reason = result.error or "Gemini SQL could not execute successfully."
        plan, fallback_reason = _fallback_plan(
            question,
            table_name,
            schema,
            categorical_values,
            fallback_reason,
        )
        generation_source = "Local SQL fallback"
        if plan.sql:
            try:
                validated = validate_sql(plan.sql, table_name, schema=schema)
            except SQLValidationError as exc:
                return QuestionAnswer(
                    plan=plan,
                    result=None,
                    answer=None,
                    explanation="The local fallback query did not pass SQL safety validation.",
                    generation_source=generation_source,
                    fallback_reason=fallback_reason,
                    explanation_warning=None,
                    validation_status="rejected",
                    validation_error=str(exc),
                )
            result = execute_query(validated.sql, table_name, database_path)
        else:
            return QuestionAnswer(
                plan=plan,
                result=None,
                answer=None,
                explanation=plan.clarification,
                generation_source=generation_source,
                fallback_reason=fallback_reason,
                explanation_warning=None,
                validation_status="needs clarification",
            )

    if result.status != "success":
        return QuestionAnswer(
            plan=plan,
            result=result,
            answer=None,
            explanation=result.error or "The SQL query did not execute successfully.",
            generation_source=generation_source,
            fallback_reason=fallback_reason,
            explanation_warning=None,
            validation_status="execution failed",
            validation_error=result.error,
        )

    answer = summarize_results(result.dataframe)
    explanation = plan.explanation or "This answer is based on the displayed SQL result."
    explanation_warning = None
    if mode == "AI" and generation_source == "Google Gemini" and api_key:
        try:
            answer = explain_verified_analysis(
                question=question,
                profile=profile,
                verified_summary=answer,
                result_frame=result.dataframe,
                api_key=api_key,
                model=model or GEMINI_MODEL,
            )
            explanation = plan.explanation or "This explanation is grounded in the displayed query result."
        except LLMServiceError as exc:
            explanation_warning = str(exc)

    return QuestionAnswer(
        plan=plan,
        result=result,
        answer=answer,
        explanation=explanation,
        generation_source=generation_source,
        fallback_reason=fallback_reason,
        explanation_warning=explanation_warning,
        validation_status="passed",
    )
