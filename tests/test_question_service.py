import io
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import load_tabular_data
from src.dataset_profiler import build_dataset_profile, infer_dataset_types
from src.database import (
    describe_schema,
    import_dataset,
    initialize_database,
    load_dataset,
)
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
    unsupported = answer_question(
        "Tell me about an unavailable marketing campaign.",
        "Demo",
        "orders",
        schema,
        profile,
        database_path=database_path,
    )
    assert unsupported.validation_status == "needs clarification"
    assert unsupported.explanation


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


def test_ai_mode_falls_back_to_real_local_sql_when_gemini_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = demo_database(tmp_path)
    dataset = infer_dataset_types(load_dataset("orders", database_path))
    schema = describe_schema("orders", database_path)

    def unavailable_provider(**kwargs):
        if kwargs["mode"] == "ai":
            raise LLMServiceError("Google Gemini quota is exhausted.")
        return generate_query_plan(**kwargs)

    monkeypatch.setattr("src.question_service.generate_query_plan", unavailable_provider)
    response = answer_question(
        "What is the average sales?",
        "AI",
        "orders",
        schema,
        build_dataset_profile(dataset),
        api_key="test-key",
        database_path=database_path,
    )

    assert response.generation_source == "Local SQL fallback"
    assert "quota" in (response.fallback_reason or "").lower()
    assert response.result is not None and response.result.status == "success"
    assert "AVG" in response.result.sql.upper()
    assert response.answer
    assert response.explanation


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
def test_telco_questions_execute_for_csv_and_excel_uploads(
    tmp_path: Path,
    extension: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = pd.DataFrame(
        {
            "Contract": [
                "Month-to-month", "One year", "Two year", "Month-to-month",
                "One year", "Month-to-month", "Two year", "One year",
            ],
            "PaymentMethod": [
                "Electronic check", "Mailed check", "Credit card", "Electronic check",
                "Credit card", "Electronic check", "Mailed check", "Credit card",
            ],
            "SeniorCitizen": [0, 1, 0, 1, 0, 1, 0, 1],
            "tenure": [1, 12, 24, 2, 36, 18, 48, 60],
            "TotalCharges": ["29.85", "", "abc", "84.0", "100", "120.5", "150", "200"],
        }
    )
    if extension == "csv":
        file_bytes = source.to_csv(index=False).encode("utf-8")
    else:
        workbook = io.BytesIO()
        source.to_excel(workbook, index=False, sheet_name="Telco")
        file_bytes = workbook.getvalue()

    filename = f"telco.{extension}"
    imported = load_tabular_data(file_bytes, filename)
    database_path = tmp_path / f"telco_{extension}.db"
    initialize_database(database_path)
    table_name = import_dataset(imported, filename, file_bytes, database_path)
    schema = describe_schema(table_name, database_path)
    schema["TotalCharges"] = "TEXT"
    profile = build_dataset_profile(imported)
    categories = {
        "SeniorCitizen": ("0", "1"),
        "Contract": ("Month-to-month", "One year", "Two year"),
        "PaymentMethod": ("Electronic check", "Mailed check", "Credit card"),
    }
    questions = (
        "How many rows are in the active dataset?",
        "Summarize the active dataset.",
        "What is the average SeniorCitizen?",
        "What is the average tenure?",
        "What is the average TotalCharges?",
        "What is the total SeniorCitizen?",
        "What is the total tenure?",
        "What is the total TotalCharges?",
        "How many non-missing values are in SeniorCitizen?",
        "Which Contract category has the highest count?",
        "What is the distribution of PaymentMethod?",
        "What are the top 5 Contract categories by count?",
    )

    gemini_questions = []

    def generate_test_plan(**kwargs):
        if kwargs["mode"] != "ai":
            return generate_query_plan(**kwargs)
        gemini_questions.append(kwargs["question"])
        local_plan = generate_query_plan(
            kwargs["question"],
            kwargs["table_name"],
            mode="demo",
            schema=kwargs["schema"],
            categorical_values=kwargs["categorical_values"],
        )
        return QueryPlan(
            sql=local_plan.sql,
            explanation=local_plan.explanation,
            assumptions=local_plan.assumptions,
            visualization=local_plan.visualization,
            mode="ai",
        )

    monkeypatch.setattr("src.question_service.generate_query_plan", generate_test_plan)
    responses = []
    for question in questions:
        response = answer_question(
            question,
            "Demo",
            table_name,
            schema,
            profile,
            categorical_values=categories,
            database_path=database_path,
        )
        assert response.result is not None, question
        assert response.result.status == "success", question
        assert response.result.sql.startswith("SELECT"), question
        assert response.answer, question
        responses.append(response)

    ai_responses = []
    for question in questions:
        response = answer_question(
            question,
            "AI",
            table_name,
            schema,
            profile,
            categorical_values=categories,
            database_path=database_path,
        )
        assert response.generation_source == "Google Gemini", question
        assert response.result is not None, question
        assert response.result.status == "success", question
        assert response.result.sql.startswith("SELECT"), question
        assert response.answer, question
        ai_responses.append(response)

    assert gemini_questions == list(questions)
    assert responses[0].result.dataframe.iloc[0]["row_count"] == len(source)
    assert "0/1" in responses[2].explanation
    assert responses[4].result.dataframe.iloc[0, 0] == pytest.approx(
        pd.to_numeric(source["TotalCharges"], errors="coerce").mean()
    )
    assert responses[5].result.dataframe.iloc[0, 0] == source["SeniorCitizen"].sum()
    assert responses[7].result.dataframe.iloc[0, 0] == pytest.approx(
        pd.to_numeric(source["TotalCharges"], errors="coerce").sum()
    )
    assert responses[8].result.dataframe.iloc[0, 0] == len(source)
    assert len(responses[10].result.dataframe) == 3
    assert len(responses[11].result.dataframe) == 3
    assert ai_responses[4].result.dataframe.iloc[0, 0] == pytest.approx(
        pd.to_numeric(source["TotalCharges"], errors="coerce").mean()
    )
    assert len(ai_responses[11].result.dataframe) == 3
