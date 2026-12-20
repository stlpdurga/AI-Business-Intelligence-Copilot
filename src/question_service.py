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
    explanation_warning: str | None
    validation_status: str
    validation_error: str | None = None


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

    feedback = None
    plan = None
    validated = None
    validation_error = None
    for attempt in range(2 if mode == "AI" else 1):
        plan = generate_query_plan(
            question=question,
            table_name=table_name,
            mode=mode.lower(),
            api_key=api_key,
            model=model or GEMINI_MODEL,
            schema=schema,
            feedback=feedback,
            categorical_values=categorical_values,
        )
        if plan.clarification or not plan.sql:
            return QuestionAnswer(
                plan=plan,
                result=None,
                answer=None,
                explanation_warning=None,
                validation_status="needs clarification",
            )
        try:
            validated = validate_sql(plan.sql, table_name, schema=schema)
            validation_error = None
            break
        except SQLValidationError as exc:
            validation_error = exc
            feedback = str(exc)
            if attempt == (1 if mode == "AI" else 0):
                return QuestionAnswer(
                    plan=plan,
                    result=None,
                    answer=None,
                    explanation_warning=None,
                    validation_status="rejected",
                    validation_error=str(exc),
                )

    if plan is None or validated is None:
        raise SQLValidationError(str(validation_error or "No safe SQL query was generated."))

    result = execute_query(validated.sql, table_name, database_path)
    if result.status != "success":
        return QuestionAnswer(
            plan=plan,
            result=result,
            answer=None,
            explanation_warning=None,
            validation_status="passed",
            validation_error=result.error,
        )

    answer = summarize_results(result.dataframe)
    explanation_warning = None
    if mode == "AI":
        if not api_key:
            raise LLMServiceError("AI Mode requires a configured Google Gemini API key.")
        try:
            explanation = explain_verified_analysis(
                question=question,
                profile=profile,
                verified_summary=answer,
                result_frame=result.dataframe,
                api_key=api_key,
                model=model or "gemini-3.6-flash",
            )
            answer = explanation
        except LLMServiceError as exc:
            explanation_warning = str(exc)

    return QuestionAnswer(
        plan=plan,
        result=result,
        answer=answer,
        explanation_warning=explanation_warning,
        validation_status="passed",
    )
