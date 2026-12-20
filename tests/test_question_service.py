from pathlib import Path

import pandas as pd
import pytest

from src.dataset_profiler import build_dataset_profile, infer_dataset_types
from src.database import describe_schema, initialize_database, load_dataset
from src.llm_service import LLMServiceError, QueryPlan, generate_query_plan
from src.question_generator import generate_suggested_questions
from src.question_service import answer_question


def demo_database(tmp_path: Path) -> Path:
    database_path = tmp_path / "demo.db"
    initialize_database(database_path)
    return database_path


def test_each_demo_suggestion_executes_against_the_real_demo_data(tmp_path: Path) -> None:
    database_path = demo_database(tmp_path)
    dataset = infer_dataset_types(load_dataset("orders", database_path))
    schema = describe_schema("orders", database_path)
    profile = build_dataset_profile(dataset)
    suggestions = generate_suggested_questions(
        dataset,
        mode="demo",
        table_name="orders",
        schema=schema,
    )

    assert len(suggestions.questions) >= 10, suggestions.limitation
    for question in suggestions.questions:
        response = answer_question(
            question,
            "Demo",
            "orders",
            schema,
            profile,
            database_path=database_path,
        )
        assert response.result is not None, question
        assert response.result.status == "success", question
        assert response.result.sql.startswith("SELECT"), question
        assert response.answer, question


def test_ai_answer_validates_executes_and_explains_generated_sql(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = demo_database(tmp_path)
    dataset = infer_dataset_types(load_dataset("orders", database_path))
    schema = describe_schema("orders", database_path)
    profile = build_dataset_profile(dataset)
    calls = []

    def fake_plan(**kwargs):
        calls.append(kwargs)
        return QueryPlan(
            sql='SELECT COUNT(*) AS row_count FROM "orders"',
            explanation="Counts the demo rows.",
            assumptions=(),
            mode="ai",
        )

    monkeypatch.setattr("src.question_service.generate_query_plan", fake_plan)
    monkeypatch.setattr(
        "src.question_service.explain_verified_analysis",
        lambda **kwargs: "The dataset contains 600 rows.",
    )
    response = answer_question(
        "How many rows are in the dataset?",
        "AI",
        "orders",
        schema,
        profile,
        api_key="test-key",
        model="test-model",
        database_path=database_path,
    )

    assert calls[0]["schema"] == schema
    assert response.result is not None and response.result.status == "success"
    assert response.result.dataframe.iloc[0]["row_count"] == 600
    assert response.answer == "The dataset contains 600 rows."


def test_ai_retries_rejected_sql_and_reports_unsupported_demo_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = demo_database(tmp_path)
    dataset = infer_dataset_types(load_dataset("orders", database_path))
    schema = describe_schema("orders", database_path)
    profile = build_dataset_profile(dataset)
    generated_feedback = []

    def fake_plan(**kwargs):
        generated_feedback.append(kwargs["feedback"])
        sql = "SELECT password FROM orders" if kwargs["feedback"] is None else (
            "SELECT COUNT(*) AS row_count FROM orders"
        )
        return QueryPlan(sql=sql, explanation="", assumptions=(), mode="ai")

    monkeypatch.setattr("src.question_service.generate_query_plan", fake_plan)
    monkeypatch.setattr(
        "src.question_service.explain_verified_analysis",
        lambda **kwargs: "Verified row count.",
    )
    response = answer_question(
        "Count rows",
        "AI",
        "orders",
        schema,
        profile,
        api_key="test-key",
        database_path=database_path,
    )
    assert generated_feedback[0] is None
    assert generated_feedback[1]
    assert response.result is not None and response.result.status == "success"

    monkeypatch.setattr("src.question_service.generate_query_plan", generate_query_plan)
    with pytest.raises(LLMServiceError):
        answer_question(
            "Tell me about an unavailable marketing campaign.",
            "Demo",
            "orders",
            schema,
            profile,
            database_path=database_path,
        )


def test_ai_rejects_sql_that_remains_outside_the_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = demo_database(tmp_path)
    dataset = infer_dataset_types(load_dataset("orders", database_path))
    schema = describe_schema("orders", database_path)

    monkeypatch.setattr(
        "src.question_service.generate_query_plan",
        lambda **kwargs: QueryPlan(
            sql="SELECT password FROM orders",
            explanation="",
            assumptions=(),
            mode="ai",
        ),
    )
    response = answer_question(
        "Get the password",
        "AI",
        "orders",
        schema,
        build_dataset_profile(dataset),
        api_key="test-key",
        database_path=database_path,
    )
    assert response.validation_status == "rejected"
    assert response.validation_error
    assert response.plan.sql == "SELECT password FROM orders"
