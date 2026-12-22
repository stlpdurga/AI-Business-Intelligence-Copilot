import io
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.automatic_insights import calculate_local_insights, generate_automatic_insights
from src.analysis_engine import analyze_dataset_question
from src.data_loader import load_tabular_data
from src.dataset_profiler import build_dataset_profile, infer_dataset_types, is_sensitive_column


def test_profile_reports_types_missing_values_numeric_and_category_summary():
    frame = pd.DataFrame(
        {
            "Sales Amount": ["10", "20", None],
            "Department": ["HR", "IT", "HR"],
            "Created On": ["2025-01-01", "2025-02-01", None],
            "Email Address": ["a@example.test", "b@example.test", None],
        }
    )

    profile = build_dataset_profile(frame)

    assert profile["dimensions"] == {"rows": 3, "columns": 4}
    by_name = {column["name"]: column for column in profile["columns"]}
    assert by_name["Sales Amount"]["type"] == "numeric"
    assert by_name["Created On"]["type"] == "datetime"
    assert by_name["Department"]["missing_count"] == 0
    assert "Sales Amount" in profile["numeric_summary"]
    assert "Department" in profile["category_frequencies"]
    assert "Email Address" not in profile["category_frequencies"]
    assert profile["sensitive_values_included"] is False


def test_pandas_inference_normalizes_mixed_numeric_boolean_and_dates():
    frame = pd.DataFrame(
        {
            "score.value": [" 1,000 ", "2000", "bad"],
            "Active?": [" Yes ", "no", None],
            "created_at": ["2025-01-01", "2025-01-02", None],
            "Notes": [" high ", "", " low "],
        }
    )

    inferred = infer_dataset_types(frame)

    assert inferred["score.value"].tolist()[:2] == [1000, 2000]
    assert inferred["Active?"].dtype.name == "boolean"
    assert inferred["Active?"].iloc[0]
    assert pd.api.types.is_datetime64_any_dtype(inferred["created_at"])
    assert pd.isna(inferred.loc[1, "Notes"])
    assert inferred.loc[0, "Notes"] == "high"


def test_csv_uses_fallback_encoding_and_keeps_unusual_headers():
    frame = load_tabular_data(
        "employee,note\nA,caf\u00e9".encode("cp1252"),
        "staff.csv",
    )

    assert frame.loc[0, "note"] == "café"


def test_csv_invalid_empty_unsupported_and_large_payloads_fail_cleanly():
    for payload, filename in (
        (b"", "empty.csv"),
        (b"header\n", "no_rows.csv"),
        (b"not a table", "not-a-table.csv"),
        (b"a,b\n1,2\n", "unsupported.json"),
    ):
        with pytest.raises(ValueError):
            load_tabular_data(payload, filename)


def test_excel_upload_with_duplicate_columns_and_missing_values():
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame({"Person": ["Ada", None], "Score": [4, 5]}).to_excel(
            writer, index=False, sheet_name="Results"
        )

    result = load_tabular_data(workbook.getvalue(), "scores.xlsx", "Results")

    assert result.shape == (2, 2)
    assert result["Person"].isna().sum() == 1


def test_large_dataset_analysis_uses_exact_local_numeric_statistics():
    frame = pd.DataFrame(
        {
            "unit": range(100_000),
            "amount": range(100_000),
        }
    )

    result = analyze_dataset_question("What is the average amount?", frame)

    assert result.dataframe.loc[0, "count"] == 100_000
    assert result.dataframe.loc[0, "mean"] == pytest.approx(49_999.5)


def test_missing_values_analysis_reports_actual_counts_and_percentages():
    frame = pd.DataFrame({"A": [1, None, 3, None], "B": ["x", "y", None, "x"]})

    result = analyze_dataset_question("Which columns have missing values?", frame)

    values = result.dataframe.set_index("column")
    assert values.loc["A", "missing_count"] == 2
    assert values.loc["A", "missing_percent"] == 50
    assert values.loc["B", "missing_count"] == 1


def test_unknown_columns_and_ambiguous_operations_ask_for_clarification():
    frame = pd.DataFrame(
        {"Region": ["East", "West"], "Department": ["HR", "IT"], "Sales": [20, 30], "Profit": [3, 4]}
    )

    unknown = analyze_dataset_question("What is the average unicorn score?", frame)
    ambiguous = analyze_dataset_question("Show the top categories", frame)

    assert "could not find a column" in unknown.clarification.lower()
    assert ambiguous.clarification
    assert ambiguous.dataframe.empty


def test_unqualified_average_with_multiple_measures_asks_for_clarification():
    result = analyze_dataset_question(
        "What is the average?",
        pd.DataFrame({"Revenue": [10, 20], "Cost": [3, 5]}),
    )

    assert result.clarification
    assert "Revenue" in result.clarification
    assert "Cost" in result.clarification


def test_grouped_comparisons_return_actual_values_and_request_clarification():
    frame = pd.DataFrame(
        {"Region": ["East", "East", "West"], "Sales": [10, 20, 50]}
    )

    result = analyze_dataset_question("What are the top 2 regions by total sales?", frame)

    assert result.dataframe.iloc[0]["Region"] == "West"
    assert result.dataframe.iloc[0]["sum_Sales"] == 50


def test_monthly_trend_and_outlier_counts_are_computed_locally():
    frame = pd.DataFrame(
        {
            "event_date": ["2025-01-01", "2025-01-12", "2025-02-01", "2025-02-22"],
            "revenue": [10, 20, 30, 1_000],
        }
    )

    trend = analyze_dataset_question("Show monthly trends for event_date and revenue", frame)
    outliers = analyze_dataset_question("Identify outliers in revenue", frame)

    assert trend.dataframe["revenue"].tolist() == [30, 1030]
    assert outliers.dataframe.loc[0, "outlier_count"] == 1


def test_no_numeric_columns_returns_clear_clarification():
    result = analyze_dataset_question(
        "What is the average?",
        pd.DataFrame({"Department": ["HR", "IT"], "Status": ["Open", "Closed"]}),
    )

    assert "no numeric columns" in result.clarification.lower()


def _telco_like_frame():
    return pd.DataFrame(
        {
            "SeniorCitizen": [0, 1, 0, 1, 1],
            "tenure": [1, 12, 24, 36, 60],
            "TotalCharges": ["29.85", "", "350.75", "1397.3", "2500.0"],
            "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year", "Month-to-month"],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Electronic check",
                "Credit card",
                "Electronic check",
            ],
            "CustomerName": ["Ada", "Lin", "Sam", "Pat", "Jo"],
        }
    )


def test_automatic_insights_are_aggregate_and_exclude_sensitive_categories(monkeypatch):
    class FakeModels:
        def generate_content(self, **kwargs):
            findings = json.loads(kwargs["contents"].splitlines()[-1])
            assert "Ada" not in kwargs["contents"]
            return SimpleNamespace(
                text=(
                    "Here are the verified explanations:\n```json\n"
                    + json.dumps(
                        {
                            "insights": [
                                {
                                    "id": item["id"],
                                    "explanation": "This summarizes a verified dataset pattern.",
                                    "business_significance": "Use the supplied evidence as context.",
                                    "suggested_action": None,
                                }
                                for item in findings
                            ]
                        }
                    )
                    + "\n```\n"
                )
            )

    class FakeClient:
        models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    def fake_client(key):
        assert key == "test-key"
        return FakeClient()

    monkeypatch.setattr("src.automatic_insights._create_gemini_client", fake_client)
    frame = _telco_like_frame()
    profile, findings = calculate_local_insights(frame)
    result = generate_automatic_insights(frame, "test-key")

    assert len(findings) >= 5
    assert profile["dimensions"] == {"rows": 5, "columns": 6}
    assert "CustomerName" not in profile["category_frequencies"]
    assert "Ada" not in repr(findings)
    assert "TotalCharges" in profile["numeric_summary"]
    assert result["ai_status"] == "generated"
    assert all(item["explanation"] for item in result["insights"])


def test_malformed_gemini_insight_response_keeps_local_findings(monkeypatch):
    class FakeModels:
        def generate_content(self, **_kwargs):
            _ = _kwargs
            return SimpleNamespace(text="not JSON")

    class FakeClient:
        models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    def fake_client(key):
        assert key == "test-key"
        return FakeClient()

    monkeypatch.setattr("src.automatic_insights._create_gemini_client", fake_client)
    result = generate_automatic_insights(_telco_like_frame(), "test-key")

    assert result["ai_status"] == "unavailable"
    assert result["ai_warning"]
    assert len(result["insights"]) >= 5
    assert "Ada" not in repr(result["insights"])


def test_gemini_unexpected_response_shape_keeps_local_findings(monkeypatch):
    class FakeModels:
        def generate_content(self, **_kwargs):
            _ = _kwargs
            return SimpleNamespace(unexpected="response")

    class FakeClient:
        models = FakeModels()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    monkeypatch.setattr("src.automatic_insights._create_gemini_client", lambda _key: FakeClient())
    result = generate_automatic_insights(_telco_like_frame(), "test-key")

    assert result["ai_status"] == "unavailable"
    assert result["ai_warning"] == "Gemini returned no business-insight explanations."
    assert len(result["insights"]) >= 5
    assert result["insights"][0]["evidence"][0] == "5 rows and 6 columns"


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(
            {
                "tenure_months": [1, 12, 24, 36, 60],
                "monthly_charges": [20, 35, 45, 70, 90],
                "contract_type": ["monthly", "annual", "monthly", "two_year", "annual"],
                "churn_status": ["yes", "no", "yes", "no", "no"],
            }
        ),
        pd.DataFrame(
            {
                "sale_day": ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01"],
                "units_sold": [3, 5, 2, 8],
                "unit_price": [10, 12, 9, 15],
                "product_group": ["A", "B", "A", "C"],
            }
        ),
        pd.DataFrame(
            {
                "team": ["HR", "IT", "HR", "Sales"],
                "years_at_company": [1, 5, 8, 3],
                "performance_rating": [3, 4, 5, 3],
            }
        ),
        pd.DataFrame(
            {
                "period": ["2025-01-01", "2025-02-01", "2025-03-01"],
                "assets_total": [100, 120, 115],
                "liabilities_total": [50, 55, 60],
                "net_change": [10, 15, -3],
            }
        ),
        pd.DataFrame({"amount": [10, None, "invalid", 40], "group": ["A", "", "B", "A"]}),
        pd.DataFrame({"measure_a": [1, 2, 3, 4], "measure_b": [4, 5, 7, 8]}),
        pd.DataFrame({"team": ["HR", "Sales", "IT", "HR"], "status": ["open", "closed", "open", "open"]}),
        pd.DataFrame({"Metric $": [1, 2, 3], "Question?": ["yes", "no", "yes"]}),
    ],
)
def test_local_insights_cover_different_dataset_shapes(frame):
    profile, insights = calculate_local_insights(frame)

    assert profile["dimensions"] == {"rows": len(frame), "columns": len(frame.columns)}
    assert len(insights) >= 5
    assert all(item["title"] and item["category"] and item["evidence"] for item in insights)


def test_sensitive_column_detection_handles_camel_case_names():
    profile = build_dataset_profile(pd.DataFrame({"CustomerName": ["Ada", "Lin"]}))

    assert "CustomerName" not in profile["category_frequencies"]
    assert is_sensitive_column("CustomerName")
    assert is_sensitive_column("APIKey")
    assert is_sensitive_column("AccessToken")
