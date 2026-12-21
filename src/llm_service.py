import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from config import GEMINI_MODEL, GEMINI_TIMEOUT_SECONDS
from src.analytics import (
    churn_labels,
    find_churn_column,
    find_contract_column,
    find_monthly_charges_column,
)
from src.schema_inspector import schema_prompt

logger = logging.getLogger(__name__)

class LLMServiceError(RuntimeError):
    """Raised when a question cannot be translated into a safe structured response."""


@dataclass(frozen=True)
class QueryPlan:
    sql: str
    explanation: str
    assumptions: tuple[str, ...]
    visualization: str | None = None
    mode: str = "demo"
    clarification: str | None = None


def parse_ai_response(response: str, mode: str = "ai") -> QueryPlan:
    if not isinstance(response, str) or not response.strip():
        raise LLMServiceError("Google Gemini returned an empty response. Please try again.")

    text = response.strip().lstrip("\ufeff")
    payload = _response_json(text)
    if payload is None:
        sql, explanation = _response_sql(text)
        if not sql:
            raise LLMServiceError(
                "Google Gemini returned an invalid response without a readable SQL query or query plan."
            )
        return QueryPlan(
            sql=sql,
            explanation=explanation,
            assumptions=(),
            mode=mode,
        )

    sql = payload.get("sql", "")
    explanation = payload.get("explanation", "")
    assumptions = payload.get("assumptions", [])
    visualization = payload.get("visualization")
    clarification = payload.get("clarification")
    if not isinstance(sql, str):
        raise LLMServiceError("The AI response did not include a valid SQL query.")
    if not isinstance(explanation, str) or not isinstance(assumptions, list):
        raise LLMServiceError("The AI response did not match the expected query-plan format.")
    if not all(isinstance(item, str) for item in assumptions):
        raise LLMServiceError("The AI returned invalid assumptions.")
    if visualization is not None and visualization not in {"bar", "line"}:
        raise LLMServiceError("The AI returned an invalid visualization suggestion.")
    if clarification is not None and not isinstance(clarification, str):
        raise LLMServiceError("The AI returned an invalid clarification.")
    if not sql.strip() and not (explanation.strip() or clarification):
        raise LLMServiceError("The AI response did not include a query or clarification.")

    return QueryPlan(
        sql=sql.strip(),
        explanation=explanation.strip(),
        assumptions=tuple(assumptions),
        visualization=visualization,
        mode=mode,
        clarification=clarification,
    )


def _response_json(response: str) -> dict[str, Any] | None:
    candidates = [response]
    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", response, re.DOTALL | re.IGNORECASE)
    )
    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            payload = None
        if isinstance(payload, dict):
            return payload
        for match in re.finditer(r"\{", candidate):
            try:
                payload, _ = decoder.raw_decode(candidate[match.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict) and "sql" in payload:
                return payload
    return None


def _response_sql(response: str) -> tuple[str, str]:
    fences = list(
        re.finditer(
            r"```(?P<language>[a-zA-Z0-9_-]*)\s*(?P<sql>.*?)```",
            response,
            re.DOTALL,
        )
    )
    for fence in fences:
        sql = fence.group("sql").strip()
        language = fence.group("language").casefold()
        if language in {"sql", "sqlite", "sqlite3"} or re.match(
            r"(?is)^(?:SELECT|WITH)\b", sql
        ):
            explanation = (response[:fence.start()] + response[fence.end():]).strip()
            return sql, explanation

    labelled = re.search(
        r"(?is)\bSQL\s*:\s*(.*?)(?=\n\s*(?:(?:Explanation|Assumptions|Notes)\s*:|(?:This query|The query|In summary)\b)|\Z)",
        response,
    )
    if labelled:
        return labelled.group(1).strip(), response[:labelled.start()].strip()

    statement = re.search(r"(?is)\b(?:SELECT|WITH)\b", response)
    if not statement:
        return "", ""
    sql = response[statement.start():].strip()
    explanation = response[:statement.start()].strip()
    trailing = re.search(
        r"(?im)(?:;\s*(?:\r?\n\s*)?|\r?\n\s*)"
        r"(?:(?:Explanation|Assumptions|Notes)\s*:|(?:This query|The query|In summary)\b).*\Z",
        sql,
    )
    if trailing:
        explanation = "\n".join(part for part in (explanation, sql[trailing.start():].strip()) if part)
        sql = sql[:trailing.start()].strip()
    return sql, explanation


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _safe_numeric_value(identifier: str) -> str:
    value = f"TRIM(CAST({identifier} AS TEXT))"
    digits = f"REPLACE(REPLACE(REPLACE({value}, '+', ''), '-', ''), '.', '')"
    valid = (
        f"{value} != '' "
        f"AND {value} NOT GLOB '*[^0-9.+-]*' "
        f"AND {value} GLOB '*[0-9]*' "
        f"AND (LENGTH({value}) - LENGTH(REPLACE({value}, '.', ''))) <= 1 "
        f"AND SUBSTR({value}, 2) NOT GLOB '*[+-]*' "
        f"AND {digits} NOT GLOB '*[^0-9]*'"
    )
    return f"CASE WHEN {valid} THEN CAST({value} AS REAL) ELSE NULL END"


def _churn_conditions(
    column: str,
    categorical_values: dict[str, tuple[str, ...]] | None,
) -> tuple[str, str]:
    observed = (categorical_values or {}).get(column, ())
    positive = churn_labels(observed, positive=True) or (
        "1", "true", "yes", "y", "churn", "churned", "left", "exited",
        "terminated", "cancelled", "canceled", "departed", "lost",
    )
    negative = churn_labels(observed, positive=False) or (
        "0", "false", "no", "n", "stayed", "retained", "active", "current",
        "notchurned",
    )
    quote_values = lambda values: ", ".join(
        "'" + value.casefold().replace("'", "''") + "'" for value in values
    )
    normalized_column = f"LOWER(TRIM({_quote(column)}))"
    return (
        f"{normalized_column} IN ({quote_values(positive)})",
        f"{normalized_column} IN ({quote_values((*positive, *negative))})",
    )


def _raise_provider_error(exc: Exception) -> None:
    from google.genai.errors import APIError
    import httpx

    if isinstance(exc, APIError):
        status = getattr(exc, "code", None)
        logger.warning("Gemini request failed with HTTP status %s.", status)
        provider_error = " ".join(
            str(value)
            for value in (getattr(exc, "status", ""), getattr(exc, "message", ""))
        ).casefold()
        if status == 401 or (
            status == 400
            and ("api_key_invalid" in provider_error or "api key not valid" in provider_error)
        ):
            message = (
                "Google Gemini rejected GOOGLE_API_KEY. Check that it is an active Gemini API "
                "key from Google AI Studio and that it is loaded from the expected source."
            )
        elif status == 403:
            message = (
                "Google Gemini denied this request. Check API-key restrictions, project access, "
                "and permission settings."
            )
        elif status == 404:
            message = (
                "Google Gemini did not make this model available for text generation. A listed "
                "model may still be retired or unavailable to this account; discover models again "
                "and select another returned text model."
            )
        elif status == 429:
            if any(term in provider_error for term in ("quota", "resource_exhausted", "billing")):
                message = (
                    "Google Gemini quota is exhausted. Check AI Studio usage, billing, and "
                    "model-specific quota limits."
                )
            else:
                message = "Google Gemini rate limit reached. Wait and try again."
        elif status == 413:
            message = (
                "The Gemini request was too large. Reduce the question or dataset profile size "
                "and try again."
            )
        elif status in {400, 422}:
            message = (
                "Google Gemini rejected the request. Check the configured model and its "
                "supported request settings."
            )
        elif status == 408 or isinstance(status, int) and status >= 500:
            message = (
                "Google Gemini remained temporarily unavailable after bounded retries. "
                "Try again shortly or use Demo Mode."
            )
        else:
            message = "Google Gemini could not complete the request. Check provider settings and try again."
    elif isinstance(exc, httpx.TimeoutException):
        logger.warning("Gemini request timed out (%s).", type(exc).__name__)
        message = "Google Gemini did not respond before the timeout. Try again or use Demo Mode."
    elif isinstance(exc, httpx.NetworkError):
        logger.warning("Gemini network request failed (%s).", type(exc).__name__)
        message = "Could not connect to Google Gemini. Check network access or use Demo Mode."
    else:
        message = "Google Gemini could not complete the request. Check provider settings and try again."
    raise LLMServiceError(message) from exc


def _validated_google_api_key(api_key: str | None) -> str:
    key = api_key.strip() if api_key else ""
    if not key:
        raise LLMServiceError(
            "Google Gemini API key is missing. Set GOOGLE_API_KEY in the project-root .env file "
            "or process environment, then restart Streamlit."
        )
    return key


def _create_gemini_client(api_key: str):
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        vertexai=False,
        http_options=types.HttpOptions(
            timeout=int(GEMINI_TIMEOUT_SECONDS * 1_000),
            retry_options=types.HttpRetryOptions(
                attempts=2,
                initial_delay=1.0,
                max_delay=3.0,
                exp_base=2.0,
                jitter=0.5,
                http_status_codes=[408, 500, 502, 503, 504],
            ),
        ),
    )


def list_gemini_text_models(api_key: str) -> tuple[str, ...]:
    api_key = _validated_google_api_key(api_key)
    from google.genai.errors import APIError
    import httpx

    excluded_model_terms = (
        "audio",
        "antigravity",
        "computer-use",
        "deep-research",
        "embedding",
        "image",
        "live",
        "lyria",
        "nano-banana",
        "robotics",
        "transcribe",
        "tts",
        "veo",
    )
    try:
        with _create_gemini_client(api_key) as client:
            models = client.models.list()
            text_models = {
                model.name
                for model in models
                if isinstance(getattr(model, "name", None), str)
                and "generatecontent"
                in {
                    str(action).replace("_", "").replace("-", "").casefold()
                    for action in (getattr(model, "supported_actions", None) or [])
                }
                and not any(
                    term in model.name.casefold()
                    for term in excluded_model_terms
                )
            }
    except (APIError, httpx.TimeoutException, httpx.NetworkError) as exc:
        _raise_provider_error(exc)
    return tuple(sorted(text_models, key=str.casefold))


def test_gemini_connection(api_key: str, model: str = GEMINI_MODEL) -> str:
    api_key = _validated_google_api_key(api_key)
    from google.genai.errors import APIError
    import httpx

    try:
        with _create_gemini_client(api_key) as client:
            response = client.models.generate_content(
                model=model,
                contents="Reply with OK.",
            )
    except (APIError, httpx.TimeoutException, httpx.NetworkError) as exc:
        _raise_provider_error(exc)
    if not isinstance(response.text, str) or not response.text.strip():
        raise LLMServiceError("Google Gemini accepted the request but returned an empty response.")
    return f"Google Gemini connection verified using model {model}."


def explain_verified_analysis(
    question: str,
    profile: dict[str, Any],
    verified_summary: str,
    result_frame: pd.DataFrame,
    api_key: str,
    model: str = GEMINI_MODEL,
) -> str:
    from src.dataset_profiler import compact_profile_json, is_sensitive_column

    api_key = _validated_google_api_key(api_key)
    safe_result = result_frame.iloc[:20, :12].copy()
    safe_result = safe_result.loc[
        :,
        [column for column in safe_result.columns if not is_sensitive_column(str(column))],
    ]
    records = []
    for row in safe_result.to_dict(orient="records"):
        records.append({
            str(column)[:80]: (
                str(value)[:100]
                if isinstance(value, str)
                else value.item()
                if hasattr(value, "item")
                else value
            )
            for column, value in row.items()
        })
    safe_profile = compact_profile_json(profile, max_chars=4_000)
    prompt = ""
    for row_limit in (20, 10, 5, 0):
        context = {
            "dataset_profile": safe_profile,
            "locally_verified_calculation": verified_summary[:1_500],
            "result_rows": records[:row_limit],
        }
        serialized_context = json.dumps(
            context,
            ensure_ascii=True,
            separators=(",", ":"),
            default=str,
        )
        prompt = (
            "Explain the following verified local dataset analysis to a business user. "
            "Use only facts and figures present in this context. Do not recompute, invent, "
            "extrapolate, or claim statistical work that is not shown. If the evidence is "
            "insufficient, say so. The result rows are locally computed aggregates, not raw "
            "dataset records. Keep the response concise.\n"
            f"Question: {question.strip()[:1_000]}\n"
            f"Verified context: {serialized_context}"
        )
        if len(prompt) <= 16_000:
            break
    if len(prompt) > 16_000:
        raise LLMServiceError(
            "The analysis context is too large for a safe Gemini request. Narrow the question "
            "or select fewer columns, then try again."
        )

    try:
        from google.genai import types
        import httpx
        from google.genai.errors import APIError

        with _create_gemini_client(api_key) as client:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=512,
                ),
            )
    except (APIError, httpx.TimeoutException, httpx.NetworkError) as exc:
        _raise_provider_error(exc)

    if not isinstance(response.text, str) or not response.text.strip():
        raise LLMServiceError(
            "Gemini did not return an explanation. The verified local results are still available."
        )
    return response.text.strip()


def _column_is_mentioned(question: str, column: str) -> bool:
    normalized_question = " ".join(re.findall(r"[a-z0-9]+", question.casefold()))
    aliases = [column]
    aliases.extend(
        re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", column).split()
    )
    camel_spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", column)
    aliases.append(camel_spaced)
    for alias in aliases:
        normalized_alias = " ".join(re.findall(r"[a-z0-9]+", alias.casefold()))
        if normalized_alias and re.search(
            rf"(?<![a-z0-9]){re.escape(normalized_alias)}(?![a-z0-9])",
            normalized_question,
        ):
            return True
    return False


def _mentioned_columns(question: str, columns: list[str]) -> list[str]:
    return [column for column in columns if _column_is_mentioned(question, column)]


def _demo_plan(
    question: str,
    table_name: str,
    schema: dict[str, str],
    categorical_values: dict[str, tuple[str, ...]] | None = None,
) -> QueryPlan:
    normalized = " ".join(question.lower().strip().rstrip("?.!").split())
    table = _quote(table_name)
    dimension = None
    metric = None
    aggregate = None
    numeric = [
        name
        for name, kind in schema.items()
        if kind.upper() in {"INTEGER", "REAL", "NUMERIC"}
        and not re.search(r"(?:^|[^a-z0-9])(?:id|key|uuid)(?:$|[^a-z0-9])", name, re.I)
    ]
    dimensions = [
        name
        for name, kind in schema.items()
        if kind.upper() not in {"INTEGER", "REAL", "NUMERIC", "DATE", "DATETIME"}
        and not re.search(r"date|time", name, flags=re.IGNORECASE)
        and not re.search(r"(?:^|[^a-z0-9])(?:id|key|uuid)(?:$|[^a-z0-9])", name, re.I)
    ]
    date_columns = [
        name
        for name, kind in schema.items()
        if kind.upper() in {"DATE", "DATETIME"}
        or re.search(r"date|time|timestamp", name, flags=re.IGNORECASE)
    ]

    mentioned_dimensions = _mentioned_columns(question, dimensions)
    sql = ""
    explanation = ""
    top_match = re.search(r"\btop\s+(\d{1,2})\b", normalized)
    if (
        top_match
        and len(mentioned_dimensions) >= 2
        and any(word in normalized for word in ("count", "category", "categories", "values"))
    ):
        top_count = min(max(int(top_match.group(1)), 1), 20)
        first, second = mentioned_dimensions[:2]
        sql = (
            f"SELECT {_quote(first)}, {_quote(second)}, COUNT(*) AS row_count "
            f"FROM {table} WHERE {_quote(first)} IS NOT NULL AND {_quote(second)} IS NOT NULL "
            f"GROUP BY {_quote(first)}, {_quote(second)} "
            f"ORDER BY row_count DESC LIMIT {top_count}"
        )
        explanation = (
            f"Counts observed combinations of {first} and {second}, ordered from most to least frequent."
        )
        dimension = first
    elif any(term in normalized for term in ("duplicate record", "duplicate row", "duplicate entries")):
        quoted_columns = [_quote(name) for name in schema]
        if not quoted_columns:
            raise LLMServiceError("The selected dataset has no columns to check for duplicate records.")
        selected = ", ".join(quoted_columns)
        grouped = ", ".join(quoted_columns)
        sql = (
            f"SELECT {selected}, COUNT(*) AS duplicate_count FROM {table} "
            f"GROUP BY {grouped} HAVING COUNT(*) > 1 ORDER BY duplicate_count DESC"
        )
        explanation = "Returns actual repeated full-row records and how many times each occurs."
    elif "distribution" in normalized and mentioned_dimensions:
        dimension = mentioned_dimensions[0]
        sql = (
            f"SELECT {_quote(dimension)}, COUNT(*) AS row_count FROM {table} "
            f"WHERE {_quote(dimension)} IS NOT NULL "
            f"GROUP BY {_quote(dimension)} ORDER BY row_count DESC"
        )
        explanation = f"Shows the observed row count for every non-missing {dimension} category."

    churn_column = find_churn_column(schema)
    contract_column = find_contract_column(schema)
    monthly_charges_column = find_monthly_charges_column(schema)

    if sql:
        pass
    elif (
        churn_column
        and contract_column
        and "churn" in normalized
        and "contract" in normalized
        and any(word in normalized for word in ("highest", "most", "top"))
    ):
        positive_condition, eligible_condition = _churn_conditions(
            churn_column,
            categorical_values,
        )
        sql = (
            f"SELECT {_quote(contract_column)} AS contract_type, "
            f"100.0 * SUM(CASE WHEN {positive_condition} THEN 1 ELSE 0 END) "
            f"/ NULLIF(COUNT({_quote(churn_column)}), 0) AS churn_rate_percent "
            f"FROM {table} WHERE {eligible_condition} "
            f"AND {_quote(contract_column)} IS NOT NULL "
            f"GROUP BY {_quote(contract_column)} "
            "ORDER BY churn_rate_percent DESC LIMIT 1"
        )
        explanation = (
            f"Finds the contract type with the highest churn rate among records "
            f"with a recognized {_quote(churn_column)} outcome."
        )
        dimension = contract_column
    elif churn_column and any(
        term in normalized for term in ("churn rate", "churn percentage", "percentage churn")
    ):
        positive_condition, eligible_condition = _churn_conditions(
            churn_column,
            categorical_values,
        )
        sql = (
            f"SELECT 100.0 * SUM(CASE WHEN {positive_condition} THEN 1 ELSE 0 END) "
            f"/ NULLIF(COUNT({_quote(churn_column)}), 0) AS churn_rate_percent "
            f"FROM {table} WHERE {eligible_condition}"
        )
        explanation = (
            f"Calculates churned records as a share of records with a recognized "
            f"{_quote(churn_column)} outcome."
        )
    elif (
        monthly_charges_column
        and any(word in normalized for word in ("average", "mean", "avg"))
        and "month" in normalized
        and any(word in normalized for word in ("charge", "cost", "fee"))
    ):
        sql = (
            f"SELECT AVG({_safe_numeric_value(_quote(monthly_charges_column))}) "
            f"AS average_monthly_charges FROM {table}"
        )
        explanation = (
            f"Calculates the average of the observed {_quote(monthly_charges_column)} values."
        )
    elif any(term in normalized for term in ("how many rows", "how many records", "row count", "number of rows")):
        sql = f"SELECT COUNT(*) AS row_count FROM {table}"
        explanation = "Counts the rows in the active dataset."
    elif top_match and mentioned_dimensions and "count" not in normalized and len(mentioned_dimensions) == 1:
        dimension = mentioned_dimensions[0]
        sql = (
            f"SELECT {_quote(dimension)}, COUNT(*) AS row_count FROM {table} "
            f"WHERE {_quote(dimension)} IS NOT NULL GROUP BY {_quote(dimension)} "
            f"ORDER BY row_count DESC LIMIT {min(max(int(top_match.group(1)), 1), 20)}"
        )
        explanation = f"Returns the {min(max(int(top_match.group(1)), 1), 20)} most frequent observed values of {dimension}."
    elif top_match and mentioned_dimensions and _mentioned_columns(question, numeric):
        dimension = mentioned_dimensions[0]
        metric = _mentioned_columns(question, numeric)[0]
        value = _safe_numeric_value(_quote(metric))
        limit = min(max(int(top_match.group(1)), 1), 20)
        alias = "total_" + re.sub(r"\W+", "_", metric).strip("_")
        sql = (
            f"SELECT {_quote(dimension)}, SUM({value}) AS {_quote(alias)} "
            f"FROM {table} WHERE {_quote(dimension)} IS NOT NULL "
            f"GROUP BY {_quote(dimension)} ORDER BY {_quote(alias)} DESC LIMIT {limit}"
        )
        explanation = f"Ranks {dimension} categories by the sum of valid {metric} values."
        aggregate = "SUM"
    elif top_match and _mentioned_columns(question, numeric):
        metric = _mentioned_columns(question, numeric)[0]
        metric_value = _safe_numeric_value(_quote(metric))
        sql = (
            f"SELECT {metric_value} AS {_quote(metric)} FROM {table} "
            f"WHERE {metric_value} IS NOT NULL ORDER BY {_quote(metric)} DESC "
            f"LIMIT {min(max(int(top_match.group(1)), 1), 20)}"
        )
        explanation = f"Returns the highest observed values of {metric}, excluding blank and non-numeric entries."
    elif "distinct" in normalized and any(word in normalized for word in ("values", "categories", "records")):
        column = next(
            iter(_mentioned_columns(question, list(schema))),
            None,
        )
        if not column:
            raise LLMServiceError("Name the dataset column whose distinct values you want to count.")
        sql = f"SELECT COUNT(DISTINCT {_quote(column)}) AS distinct_values FROM {table}"
        explanation = f"Counts distinct, non-missing values in {column}."
    elif any(term in normalized for term in ("non-missing", "non missing", "non-null", "non null")):
        column = next(
            iter(_mentioned_columns(question, list(schema))),
            None,
        )
        if not column:
            raise LLMServiceError("Name a column to count its observed values.")
        observed_condition = f"{_quote(column)} IS NOT NULL"
        if schema[column].upper() in {"TEXT", "VARCHAR", "CHAR"}:
            observed_condition += f" AND TRIM({_quote(column)}) != ''"
        sql = f"SELECT COUNT(*) AS observed_values FROM {table} WHERE {observed_condition}"
        explanation = f"Counts non-missing values in {column}."
    elif "missing" in normalized and "values" in normalized:
        column = next(
            (name for name in schema if _column_is_mentioned(question, name)),
            None,
        )
        if column:
            missing_condition = f"{_quote(column)} IS NULL"
            if schema[column].upper() in {"TEXT", "VARCHAR", "CHAR"}:
                missing_condition += f" OR TRIM({_quote(column)}) = ''"
            sql = f"SELECT COUNT(*) AS missing_values FROM {table} WHERE {missing_condition}"
            explanation = f"Counts NULL and blank values in {column}."
        else:
            raise LLMServiceError(
                "Name a column to count its missing values; this avoids truncating results on wide datasets."
            )
    elif "summar" in normalized or "overview" in normalized:
        sql = f"SELECT COUNT(*) AS row_count FROM {table}"
        explanation = "Counts the rows in the active dataset; the dataset profile shows its columns and types."
    elif "descriptive statistics" in normalized:
        column = next(iter(_mentioned_columns(question, numeric)), None)
        if not column:
            raise LLMServiceError("Name a numeric column for descriptive statistics.")
        quoted = _quote(column)
        value = _safe_numeric_value(quoted)
        sql = (
            f"SELECT COUNT({value}) AS value_count, SUM({value}) AS total, "
            f"AVG({value}) AS average, MIN({value}) AS minimum, "
            f"MAX({value}) AS maximum FROM {table}"
        )
        explanation = f"Calculates count, total, average, minimum, and maximum for {column}."
    elif "median" in normalized:
        column = next(iter(_mentioned_columns(question, numeric)), None)
        if not column:
            raise LLMServiceError("Name one numeric column for the median calculation.")
        quoted = _quote(column)
        value = _safe_numeric_value(quoted)
        sql = (
            f"SELECT AVG(value) AS median FROM ("
            f"SELECT {value} AS value FROM {table} "
            f"WHERE {value} IS NOT NULL ORDER BY value "
            f"LIMIT 2 - (SELECT COUNT({value}) FROM {table}) % 2 "
            f"OFFSET (SELECT (COUNT({value}) - 1) / 2 FROM {table}))"
        )
        explanation = f"Calculates the median of observed values in {column}."
    elif "range" in normalized:
        column = next(iter(_mentioned_columns(question, numeric)), None)
        if not column:
            raise LLMServiceError("Name one numeric column for the range calculation.")
        quoted = _quote(column)
        value = _safe_numeric_value(quoted)
        sql = f"SELECT MAX({value}) - MIN({value}) AS value_range FROM {table}"
        explanation = f"Calculates the observed maximum minus minimum for {column}."
    elif "trend" in normalized or "monthly" in normalized or "over time" in normalized:
        date_column = next(
            iter(_mentioned_columns(question, date_columns)),
            date_columns[0] if len(date_columns) == 1 else None,
        )
        measure_column = next(
            iter(_mentioned_columns(question, numeric)),
            numeric[0] if len(numeric) == 1 else None,
        )
        if not date_column or not measure_column:
            raise LLMServiceError("Name one date/time column and one numeric column for a trend.")
        period = f"strftime('%Y-%m', {_quote(date_column)})"
        sql = (
            f"SELECT {period} AS period, "
            f"SUM({_safe_numeric_value(_quote(measure_column))}) AS total "
            f"FROM {table} WHERE {_quote(date_column)} IS NOT NULL "
            f"GROUP BY {period} ORDER BY period"
        )
        explanation = f"Groups the observed {measure_column} values by month using {date_column}."
    else:
        mentioned_numeric = _mentioned_columns(question, numeric)
        mentioned_dimensions = _mentioned_columns(question, dimensions)
        metric = mentioned_numeric[0] if mentioned_numeric else numeric[0] if len(numeric) == 1 else None
        dimension = (
            mentioned_dimensions[0]
            if mentioned_dimensions
            else dimensions[0]
            if len(dimensions) == 1
            else None
        )
        aggregate = None
        if any(word in normalized for word in ("average", "mean", "avg")):
            aggregate = "AVG"
        elif any(word in normalized for word in ("total", "sum")):
            aggregate = "SUM"
        elif "minimum" in normalized or "lowest" in normalized:
            aggregate = "MIN"
        elif "maximum" in normalized or "highest" in normalized:
            aggregate = "MAX"
        elif any(word in normalized for word in ("count", "how many")):
            aggregate = "COUNT"
        elif any(word in normalized for word in ("most common", "most frequent", "least common", "least frequent")):
            aggregate = "COUNT"
        elif "top" in normalized:
            aggregate = "COUNT"
        elif "distinct" in normalized:
            aggregate = "COUNT"
        if metric and dimension and aggregate and any(
            token in normalized for token in ("each", "by", "per", "highest", "lowest", "most", "least")
        ):
            direction = "DESC" if any(word in normalized for word in ("highest", "most", "top")) else "ASC"
            measure = (
                f"{aggregate}({_safe_numeric_value(_quote(metric))})"
                if aggregate != "COUNT"
                else "COUNT(*)"
            )
            alias = aggregate.lower() + "_" + re.sub(r"\W+", "_", metric).strip("_")
            sql = (
                f"SELECT {_quote(dimension)}, {measure} AS {_quote(alias)} "
                f"FROM {table} GROUP BY {_quote(dimension)} ORDER BY {_quote(alias)} {direction}"
            )
            explanation = f"Groups the selected dataset by {dimension} and calculates {aggregate.lower()} of {metric}."
        elif metric and aggregate:
            measure = f"{aggregate}({_safe_numeric_value(_quote(metric))})"
            alias = aggregate.lower() + "_" + re.sub(r"\W+", "_", metric).strip("_")
            sql = f"SELECT {measure} AS {_quote(alias)} FROM {table}"
            explanation = f"Calculates {aggregate.lower()} of {metric} in the active dataset."
        elif dimension and any(
            word in normalized
            for word in (
                "how many", "count", "each", "most common", "most frequent",
                "least common", "least frequent", "highest", "lowest", "top",
            )
        ):
            direction = "ASC" if any(word in normalized for word in ("least", "lowest")) else "DESC"
            limit_clause = ""
            if any(word in normalized for word in ("highest", "lowest", "most common", "least common")):
                limit_clause = " LIMIT 1"
            elif top_match:
                limit_clause = f" LIMIT {min(max(int(top_match.group(1)), 1), 20)}"
            sql = (
                f"SELECT {_quote(dimension)}, COUNT(*) AS row_count FROM {table} "
                f"WHERE {_quote(dimension)} IS NOT NULL "
                f"GROUP BY {_quote(dimension)} ORDER BY row_count {direction}{limit_clause}"
            )
            explanation = f"Counts dataset rows for each value of {dimension}."
        else:
            raise LLMServiceError(
                "Demo Mode is rule-based and cannot answer that question from the detected schema. "
                "Choose a suggested question or switch to AI Mode."
            )

    if metric and aggregate in {"AVG", "SUM"}:
        binary_values = set()
        for observed in (categorical_values or {}).get(metric, ()):
            try:
                numeric_value = float(observed)
            except ValueError:
                continue
            if numeric_value in {0.0, 1.0}:
                binary_values.add(numeric_value)
        if binary_values == {0.0, 1.0}:
            if aggregate == "AVG":
                explanation = (
                    f"Calculates the mean of the stored 0/1 {metric} indicator. "
                    "For a binary indicator, this is the share of non-missing rows coded 1, "
                    "not an average of a continuous measure."
                )
            else:
                explanation = (
                    f"Sums the stored 0/1 values in {metric}; for a binary indicator, "
                    "this equals the number of non-missing rows coded 1."
                )

    return QueryPlan(
        sql=sql,
        explanation=explanation,
        assumptions=("The active dataset's rows are the only source of truth.",),
        visualization="bar" if dimension and "GROUP BY" in sql else None,
        mode="demo",
    )


def generate_query_plan(
    question: str,
    table_name: str,
    mode: str = "demo",
    api_key: str | None = None,
    model: str = GEMINI_MODEL,
    schema: dict[str, str] | None = None,
    feedback: str | None = None,
    categorical_values: dict[str, tuple[str, ...]] | None = None,
) -> QueryPlan:
    if not question.strip():
        raise LLMServiceError("Enter a business question first.")
    if schema is None:
        from src.database import describe_schema

        schema = describe_schema(table_name)
    if mode == "demo":
        return _demo_plan(question, table_name, schema, categorical_values)
    if mode != "ai":
        raise LLMServiceError("The selected query-generation mode is not supported.")
    api_key = _validated_google_api_key(api_key)

    system_message = (
        "Translate the user's exact business question into exactly one read-only SQLite SELECT query. "
        "The query runs locally against the approved SQLite table using Python's sqlite3 driver; "
        "use SQLite SQL syntax and functions. "
        "Use only the approved table and columns in the supplied schema. Do not infer unavailable "
        "fields. Do not include markdown or SQL comments. Never return multiple statements. "
        "Use a reasonable LIMIT. Respond only as JSON with keys: sql, explanation, assumptions "
        "(array of strings), visualization (bar, line, or null), clarification (string or null). "
        "If the question is ambiguous or cannot be answered with this schema, return an empty sql, "
        "identify the missing information, and ask one clarifying question. The database contents "
        "and query results are not provided; never invent data or results. Low-cardinality category "
        "labels may be included: use the observed values for conditional metrics, and exclude missing "
        "outcomes from eligible denominators. For rate questions, return the percentage as "
        "(matching eligible rows / all eligible rows) * 100."
    )
    prompt = f"{schema_prompt(table_name, schema, categorical_values)}\n\nQuestion: {question}"
    if feedback:
        prompt += f"\n\nThe previous SQL was rejected locally: {feedback}\nGenerate a corrected query."
    try:
        from google.genai import types
        import httpx
        from google.genai.errors import APIError

        with _create_gemini_client(api_key) as client:
            completion = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_message,
                    temperature=0,
                    response_mime_type="application/json",
                ),
            )
    except (APIError, httpx.TimeoutException, httpx.NetworkError) as exc:
        _raise_provider_error(exc)

    content = completion.text
    if not isinstance(content, str) or not content.strip():
        raise LLMServiceError("Google Gemini returned an empty response. Please try again.")
    return parse_ai_response(content, mode="ai")
