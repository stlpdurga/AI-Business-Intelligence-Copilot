import logging
import sqlite3
import uuid
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from config import (
    APP_NAME,
    GEMINI_MODEL,
    get_google_api_key,
    get_google_api_key_source,
)
from src.analytics import summarize_results
from src.automatic_insights import generate_automatic_insights
from src.chart_builder import build_chart, build_dashboard_charts
from src.data_loader import dataset_fingerprint, excel_sheet_names, load_tabular_data
from src.database import (
    dataset_display_name,
    describe_schema,
    import_dataset,
    initialize_database,
    list_datasets,
    load_dataset,
)
from src.llm_service import (
    LLMServiceError,
    list_gemini_text_models,
    test_gemini_connection,
)
from src.dataset_profiler import build_dataset_profile, infer_dataset_types, is_sensitive_column
from src.question_generator import generate_suggested_questions
from src.question_service import answer_question
from src.session_workspace import session_database_path
from src.sql_validator import SQLValidationError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def show_dataframe(frame: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(frame, **kwargs)
    except ImportError:
        logger.exception("Streamlit's interactive table dependency could not be loaded.")
        st.warning(
            "The interactive table is unavailable because a local display dependency could not load. "
            "The data below is the actual dataset/query output."
        )
        st.code(frame.to_json(orient="records", date_format="iso", indent=2), language="json")


def _categorical_values(
    frame: pd.DataFrame,
    columns: list[str],
) -> dict[str, tuple[str, ...]]:
    values_by_column = {}
    for column in columns:
        if is_sensitive_column(column):
            continue
        distinct = frame[column].dropna().astype(str).drop_duplicates()
        if not 1 <= len(distinct) <= 12:
            continue
        values = tuple(distinct.tolist())
        if all(len(value) <= 80 for value in values):
            values_by_column[column] = values
    return values_by_column


def _automatic_insights_cache_key(
    session_id: str,
    fingerprint: str,
    model: str,
) -> str:
    return f"automatic_insights_{session_id}_{fingerprint}_{model}"


def _queue_suggested_question(question: str, session_id: str) -> None:
    st.session_state[f"question_input_{session_id}"] = question
    st.session_state[f"pending_suggested_question_{session_id}"] = question


def _reset_history_page(session_id: str) -> None:
    st.session_state[f"history_page_{session_id}"] = 0


def _show_history_page(session_id: str, dataset_labels: dict[str, str]) -> None:
    history_key = f"question_history_{session_id}"
    st.subheader("Question history")
    st.caption("History is kept only for this browser session and is cleared when the session ends.")
    search_key = f"history_search_{session_id}"
    filter_key = f"history_dataset_filter_{session_id}"
    page_key = f"history_page_{session_id}"
    opened_key = f"opened_history_entry_{session_id}"
    with st.container():
        search_column, filter_column = st.columns([2, 1])
        with search_column:
            search = st.text_input(
                "Search this session's questions",
                key=search_key,
                on_change=_reset_history_page,
                args=(session_id,),
                placeholder="Search question text",
            )
        with filter_column:
            dataset_filter = st.selectbox(
                "Filter by dataset",
                ["all", *dataset_labels],
                format_func=lambda value: (
                    "All datasets" if value == "all" else dataset_labels[value]
                ),
                key=filter_key,
                on_change=_reset_history_page,
                args=(session_id,),
            )

    history = st.session_state.setdefault(history_key, [])
    search_text = search.strip().casefold()
    filtered_history = [
        entry
        for entry in history
        if (dataset_filter == "all" or entry["dataset"] == dataset_filter)
        and search_text in entry["question"].casefold()
    ]
    page = max(0, int(st.session_state.get(page_key, 0)))
    page_size = 50
    total = len(filtered_history)
    if page * page_size >= total and page > 0:
        page = max(0, (total - 1) // page_size)
        st.session_state[page_key] = page
    page_entries = filtered_history[page * page_size : (page + 1) * page_size]

    if not page_entries:
        st.info("No questions in this session match the search.")
    else:
        st.caption(f"{total:,} session answers")
        for entry in page_entries:
            with st.container(border=True):
                st.markdown(f"**{entry['question']}**")
                st.caption(
                    f"{dataset_labels.get(entry['dataset'], entry['dataset'])} · {entry['created_at']} · "
                    f"{entry['generation_source']}"
                )
                open_column, delete_column = st.columns([1, 1])
                with open_column:
                    if st.button("Open answer", key=f"history_open_{entry['id']}"):
                        st.session_state[opened_key] = entry
                with delete_column:
                    if st.button("Delete", key=f"history_delete_{entry['id']}"):
                        st.session_state[history_key] = [
                            item for item in history if item["id"] != entry["id"]
                        ]
                        if st.session_state.get(opened_key, {}).get("id") == entry["id"]:
                            st.session_state.pop(opened_key, None)
                        st.rerun()

    page_count = max(1, (total + 49) // 50)
    previous_column, page_column, next_column = st.columns([1, 2, 1])
    with previous_column:
        if st.button("Previous", disabled=page == 0, key="history_previous"):
            st.session_state[page_key] = page - 1
            st.rerun()
    with page_column:
        st.caption(f"Page {page + 1} of {page_count}")
    with next_column:
        if st.button("Next", disabled=page + 1 >= page_count, key="history_next"):
            st.session_state[page_key] = page + 1
            st.rerun()

    opened = st.session_state.get(opened_key)
    if opened:
        st.divider()
        st.subheader("Saved answer")
        st.markdown("**Business question**")
        st.write(opened["question"])
        st.markdown("**Generated SQL**")
        st.code(opened["sql"], language="sql")
        st.success("Original SQL execution status: successful.")
        st.markdown("**Observed result**")
        history_result = opened.get("result")
        if not isinstance(history_result, pd.DataFrame):
            history_result = pd.DataFrame(history_result or [])
        show_dataframe(history_result, width="stretch", hide_index=True)
        st.markdown("**Business answer**")
        st.write(opened["answer"])
        if opened.get("explanation"):
            st.markdown("**Explanation**")
            st.write(opened["explanation"])

    st.divider()
    with st.expander("Clear this session's question history"):
        confirmed = st.checkbox(
            "I understand this clears this session's question history.",
            key=f"confirm_clear_history_{session_id}",
        )
        if st.button(
            "Clear session history",
            disabled=not confirmed,
            key=f"clear_all_history_{session_id}",
        ):
            st.session_state[history_key] = []
            st.session_state.pop(opened_key, None)
            st.session_state[page_key] = 0
            st.success("This session's question history was cleared.")
            st.rerun()


st.set_page_config(
    page_title=APP_NAME,
    page_icon="📊",
    layout="wide",
)
st.markdown(
    """
    <style>
    :root {
        --bi-light-blue: #91B6F8; --bi-soft-blue: #B0D0F8;
        --bi-sky-blue: #C5E1FA; --bi-light-lavender: #B59BE4;
        --bi-purple: #A386D9; --bi-deep-purple: #9270D2;
        --bi-white: #FFFFFF; --bi-navy: #172554;
    }
    [data-testid="stAppViewContainer"] {
        color: var(--bi-navy);
        background: linear-gradient(145deg, var(--bi-sky-blue), var(--bi-white) 42%, var(--bi-soft-blue));
    }
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"],
    [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] {color: var(--bi-navy);}
    header[data-testid="stHeader"] {background: var(--bi-sky-blue);}
    [data-testid="stToolbar"] {background: transparent;}
    .block-container {max-width: 1320px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--bi-sky-blue), var(--bi-white) 46%, var(--bi-soft-blue));
        border-right: 1px solid var(--bi-light-blue);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {color: var(--bi-navy);}
    [data-testid="stMetric"] {
        background: var(--bi-sky-blue); border: 1px solid var(--bi-light-blue);
        border-top: 3px solid var(--bi-light-blue); padding: 1rem 1.1rem;
        border-radius: .9rem; box-shadow: 0 5px 18px rgba(23, 37, 84, .09); min-height: 7rem;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    [data-testid="stMetric"]:nth-child(even) {
        background: #FFFFFF; border-color: var(--bi-light-lavender); border-top-color: var(--bi-deep-purple);
    }
    [data-testid="stMetric"]:hover {transform: translateY(-2px); box-shadow: 0 9px 22px rgba(23, 37, 84, .13);}
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {color: var(--bi-navy);}
    [data-testid="stForm"] {
        background: var(--bi-white); border: 1px solid var(--bi-light-blue);
        border-radius: 1rem; padding: 1.25rem; box-shadow: 0 8px 26px rgba(23, 37, 84, .09);
    }
    [data-testid="stExpander"] {background: rgba(255,255,255,.94); border: 1px solid var(--bi-soft-blue); border-radius: .8rem;}
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
        background: linear-gradient(105deg, var(--bi-light-blue), var(--bi-purple), var(--bi-deep-purple));
        color: var(--bi-navy); border: 1px solid var(--bi-deep-purple);
        border-radius: .7rem; font-weight: 700; transition: transform .18s ease, box-shadow .18s ease;
    }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button:hover {
        border-color: var(--bi-deep-purple); color: var(--bi-navy);
        box-shadow: 0 6px 16px rgba(23, 37, 84, .16); transform: translateY(-1px);
    }
    div.stButton > button:not([kind="primary"]), div[data-testid="stFileUploader"] button {
        color: var(--bi-navy); border-color: var(--bi-light-blue); background: var(--bi-white);
        border-radius: .65rem;
    }
    div.stButton > button:not([kind="primary"]):hover, div[data-testid="stFileUploader"] button:hover {
        color: var(--bi-navy); border-color: var(--bi-deep-purple); background: var(--bi-sky-blue);
    }
    h1, h2, h3 {color: var(--bi-navy);}
    h1 {letter-spacing: -.035em; font-weight: 750; background: linear-gradient(95deg, var(--bi-light-blue), var(--bi-deep-purple)); background-clip: text; color: transparent;}
    .bi-subtitle {color: var(--bi-navy); font-size: 1.08rem; margin-top: -.6rem; margin-bottom: 1.4rem;}
    .muted {color: var(--bi-navy); font-size: 0.95rem;}
    [data-testid="stAlert"] {
        background: var(--bi-sky-blue); color: var(--bi-navy);
        border: 1px solid var(--bi-light-blue); border-radius: .75rem;
    }
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {color: var(--bi-navy);}
    [data-testid="stAlert"] svg {color: var(--bi-deep-purple); fill: var(--bi-deep-purple);}
    [data-testid="stTextInput"] input, [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        border-color: var(--bi-light-blue); color: var(--bi-navy); background: var(--bi-white);
    }
    [data-testid="stTextInput"] input:focus, [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
        border-color: var(--bi-deep-purple); box-shadow: 0 0 0 .15rem var(--bi-soft-blue);
    }
    [data-testid="stRadio"] [role="radio"][aria-checked="true"] > div:first-child {
        border-color: var(--bi-deep-purple); background: var(--bi-deep-purple);
    }
    [data-testid="stRadio"] [role="radio"] > div:first-child {border-color: var(--bi-light-blue);}
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
        background: var(--bi-white); border: 1px solid var(--bi-soft-blue); border-radius: .85rem;
        padding: .35rem; box-shadow: 0 5px 18px rgba(23, 37, 84, .07);
    }
    @media (max-width: 768px) {
        .block-container {padding: 1.1rem 1rem 2rem;}
        h1 {font-size: 1.8rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(APP_NAME)
st.markdown(
    '<div class="bi-subtitle">Turn business data into actionable insights with AI.</div>',
    unsafe_allow_html=True,
)

session_id = st.session_state.setdefault("bizinsight_session_id", uuid.uuid4().hex)
api_key = get_google_api_key()
api_key_source = get_google_api_key_source()
try:
    database_path = session_database_path(st.session_state)
    initialize_database(database_path)
    dataset_options = list_datasets(database_path)
    dataset_labels = {
        table_name: dataset_display_name(table_name, database_path)
        for table_name in dataset_options
    }
except (OSError, sqlite3.Error, ValueError):
    logger.exception("Could not initialize the session-scoped dataset workspace.")
    st.error("The temporary dataset workspace could not be opened.")
    st.stop()

selector_key = f"dataset_selector_{session_id}"
pending_dataset = st.session_state.pop(f"pending_dataset_{session_id}", None)
default_dataset = pending_dataset if pending_dataset in dataset_options else dataset_options[0]
if st.session_state.get(selector_key) not in dataset_options:
    st.session_state[selector_key] = default_dataset
if pending_dataset in dataset_options:
    st.session_state[selector_key] = pending_dataset
dataset_name = st.session_state[selector_key]
active_dataset_key = f"active_dataset_{session_id}"
previous_dataset = st.session_state.get(active_dataset_key)
if previous_dataset != dataset_name:
    st.session_state.pop(f"last_query_{session_id}", None)
    st.session_state.pop(f"query_error_{session_id}", None)
    st.session_state[active_dataset_key] = dataset_name

with st.sidebar:
    st.header(f"📊 {APP_NAME}")
    st.caption("Ask a question, review its SQL, and verify the results.")
    st.caption("Uploads and question history are limited to this browser session.")
    st.subheader("Data source")
    st.selectbox(
        "Active dataset",
        dataset_options,
        key=selector_key,
        format_func=dataset_labels.get,
    )
    dataset_name = st.session_state[selector_key]
    page_view = st.radio(
        "Workspace",
        ("Explore and ask", "Question history"),
        key=f"workspace_view_{session_id}",
    )

    uploaded_file = st.file_uploader(
        "Upload a tabular dataset",
        type=["csv", "xlsx", "xls"],
        help="CSV and Excel files up to 20 MB and 100,000 rows are supported.",
    )
    selected_sheet = None
    if uploaded_file is not None and uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        try:
            sheets = excel_sheet_names(uploaded_file.getvalue())
            if sheets:
                selected_sheet = st.selectbox("Excel worksheet", sheets)
        except ValueError as exc:
            st.error(str(exc))
    if st.button("Validate and import dataset", disabled=uploaded_file is None, use_container_width=True):
        try:
            file_bytes = uploaded_file.getvalue()
            imported = load_tabular_data(file_bytes, uploaded_file.name, selected_sheet)
            table_name = import_dataset(
                imported,
                uploaded_file.name,
                file_bytes,
                path=database_path,
                sheet_name=selected_sheet,
            )
            fingerprints = st.session_state.setdefault(
                f"dataset_fingerprints_{session_id}",
                {},
            )
            fingerprint = dataset_fingerprint(
                file_bytes,
                uploaded_file.name,
                selected_sheet,
            )
            fingerprints[table_name] = fingerprint
            upload_model = st.session_state.get(
                f"selected_gemini_model_{session_id}",
                GEMINI_MODEL,
            )
            upload_cache_key = _automatic_insights_cache_key(
                session_id,
                fingerprint,
                upload_model,
            )
            if upload_cache_key not in st.session_state:
                with st.spinner(
                    "Calculating dataset findings and generating optional Gemini explanations..."
                ):
                    st.session_state[upload_cache_key] = generate_automatic_insights(
                        imported,
                        api_key,
                        upload_model,
                    )
            st.session_state[f"pending_dataset_{session_id}"] = table_name
            st.success(
                f"Imported {len(imported):,} rows and {len(imported.columns):,} columns "
                "for this browser session."
            )
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
        except (OSError, sqlite3.Error):
            logger.exception("Could not import a dataset into the current session.")
            st.error("The dataset could not be imported into this session. Please retry.")

    st.subheader("AI provider status")
    selected_model = GEMINI_MODEL
    if api_key:
        st.info(
            f"Google Gemini API key loaded from {api_key_source}. "
            "Provider connection has not been verified in this session."
        )
    else:
        st.warning(
            "Google Gemini API key missing. Set `GOOGLE_API_KEY` in the project-root `.env` or process "
            "environment, then restart Streamlit. Never paste the key into chat or source code."
        )

    if st.button(
        "Discover available Gemini text models",
        use_container_width=True,
        disabled=not api_key,
    ):
        try:
            with st.spinner("Listing models available to this API key..."):
                discovered_models = list_gemini_text_models(api_key)
                st.session_state["gemini_text_models"] = discovered_models
            if st.session_state.get("gemini_model_selector") not in discovered_models:
                st.session_state.pop("gemini_model_selector", None)
            st.session_state.pop("gemini_model_discovery_error", None)
        except LLMServiceError as exc:
            st.session_state["gemini_text_models"] = ()
            st.session_state["gemini_model_discovery_error"] = str(exc)

    discovery_error = st.session_state.get("gemini_model_discovery_error")
    if discovery_error:
        st.error(discovery_error)
    available_models = st.session_state.get("gemini_text_models", ()) if api_key else ()
    if available_models:
        configured_model = GEMINI_MODEL.removeprefix("models/")
        configured_match = next(
            (
                index for index, name in enumerate(available_models)
                if name.removeprefix("models/") == configured_model
            ),
            0,
        )
        selected_model = st.selectbox(
            "Available text-generation model",
            available_models,
            index=configured_match,
            help="These exact model identifiers were returned by Google for this API key.",
        )
        model_key = f"selected_gemini_model_{session_id}"
        previous_model = st.session_state.get(model_key)
        if previous_model != selected_model:
            st.session_state.pop(f"provider_test_{session_id}", None)
        st.session_state[model_key] = selected_model
    else:
        st.caption(
            f"Configured model: `{GEMINI_MODEL}`. Discover available models to choose one "
            "returned by Google."
        )
        if "gemini_text_models" in st.session_state:
            st.warning("Google returned no eligible text-generation models for this key.")

    if st.button("Test Google Gemini connection", use_container_width=True, key=f"test_gemini_{session_id}"):
        if not api_key:
            st.session_state[f"provider_test_{session_id}"] = (
                "error",
                "API key missing. Add GOOGLE_API_KEY to the local .env file or process environment.",
            )
        else:
            try:
                with st.spinner("Checking Google Gemini connectivity..."):
                    message = test_gemini_connection(api_key, selected_model)
                st.session_state[f"provider_test_{session_id}"] = ("success", message)
            except LLMServiceError as exc:
                st.session_state[f"provider_test_{session_id}"] = ("error", str(exc))
    provider_test = st.session_state.get(f"provider_test_{session_id}")
    if provider_test:
        if provider_test[0] == "success":
            st.success(provider_test[1])
        else:
            st.error(provider_test[1])

    default_mode = "AI" if api_key else "Demo"
    mode = st.radio(
        "Select query mode",
        ("AI", "Demo"),
        index=("AI", "Demo").index(default_mode),
        horizontal=True,
        key=f"query_mode_{session_id}",
        help="AI Mode generates schema-aware SQL with Gemini. Demo Mode uses deterministic local SQL patterns.",
    )
    if mode == "Demo":
        st.info("Demo Mode is rule-based; answers are limited to supported patterns.")

if page_view == "Question history":
    _show_history_page(session_id, dataset_labels)
    st.stop()

try:
    data = infer_dataset_types(load_dataset(dataset_name, database_path))
    actual_schema = describe_schema(dataset_name, database_path)
    schema = {
        str(column): (
            "DATE"
            if pd.api.types.is_datetime64_any_dtype(data[column])
            else "INTEGER"
            if pd.api.types.is_bool_dtype(data[column])
            or pd.api.types.is_integer_dtype(data[column])
            else "REAL"
            if pd.api.types.is_numeric_dtype(data[column])
            else actual_schema.get(str(column), "TEXT")
        )
        for column in data.columns
    }
except (OSError, sqlite3.Error, ValueError):
    logger.exception("Could not read the selected dataset.")
    st.error("The selected dataset could not be read.")
    st.stop()

st.subheader(dataset_labels.get(dataset_name, dataset_name))
st.caption(f"{len(data):,} rows · {len(data.columns):,} columns")
profile = build_dataset_profile(data)
numeric_columns = list(data.select_dtypes(include="number").columns)
date_columns = list(data.select_dtypes(include=["datetime", "datetimetz"]).columns)
categorical_columns = [
    str(column)
    for column in data.columns
    if column not in numeric_columns and column not in date_columns
]
profile_columns = st.columns(4)
profile_columns[0].metric("Rows", f"{len(data):,}")
profile_columns[1].metric("Columns", f"{len(data.columns):,}")
profile_columns[2].metric("Duplicate rows", f"{profile['duplicate_rows']:,}")
profile_columns[3].metric(
    "Missing values",
    f"{sum(item['missing_count'] for item in profile['columns']):,}",
)

try:
    dashboard_charts = build_dashboard_charts(data)
except (KeyError, TypeError, ValueError):
    logger.exception("Could not build the dashboard charts for the selected dataset.")
    dashboard_charts = []

fingerprints = st.session_state.setdefault(f"dataset_fingerprints_{session_id}", {})
active_fingerprint = fingerprints.get(dataset_name)
if not active_fingerprint:
    active_fingerprint = dataset_fingerprint(b"", dataset_name)
insight_cache_key = _automatic_insights_cache_key(
    session_id,
    active_fingerprint,
    selected_model,
)

retry_insights = False
cached_insights = st.session_state.get(insight_cache_key)
if cached_insights and cached_insights.get("ai_status") == "unavailable" and api_key:
    retry_insights = st.button(
        "Retry Gemini insight explanations",
        key=f"retry_insights_{dataset_name}",
    )

needs_insight_generation = (
    cached_insights is None
    or (cached_insights.get("ai_status") == "not_configured" and bool(api_key))
    or retry_insights
)
if needs_insight_generation:
    with st.spinner("Calculating dataset findings and generating optional Gemini explanations..."):
        automatic_insights = generate_automatic_insights(data, api_key, selected_model)
    st.session_state[insight_cache_key] = automatic_insights
else:
    automatic_insights = cached_insights
if automatic_insights["ai_status"] == "unavailable" and not automatic_insights.get("ai_warning"):
    automatic_insights["ai_warning"] = "Gemini was unavailable when this session's insights were created."

st.subheader("Automatic insights")
if automatic_insights["ai_status"] == "generated":
    st.caption("Statistics are calculated from the active dataset; Gemini provides concise explanations.")
elif automatic_insights["ai_status"] == "unavailable":
    st.warning(
        "Gemini could not provide insight explanations. Verified local findings are shown instead. "
        f"{automatic_insights.get('ai_warning') or ''}"
    )
else:
    st.info("Findings are calculated locally. Configure Gemini to add AI-generated explanations.")
insights_by_category: dict[str, list[dict]] = {}
for insight in automatic_insights.get("insights", []):
    insights_by_category.setdefault(str(insight["category"]), []).append(insight)
for category, findings in insights_by_category.items():
    st.markdown(f"**{category}**")
    columns = st.columns(2)
    for index, finding in enumerate(findings):
        with columns[index % 2]:
            with st.container(border=True):
                st.write(finding["title"])
                for evidence in finding.get("evidence", []):
                    st.write(f"- {evidence}")
                if finding.get("explanation"):
                    st.caption(finding["explanation"])
                if finding.get("business_significance"):
                    st.write(finding["business_significance"])
                if finding.get("suggested_action"):
                    st.info(finding["suggested_action"])

if dashboard_charts:
    st.subheader("Automatic charts")
    chart_columns = st.columns(len(dashboard_charts))
    for column, (chart_title, chart) in zip(chart_columns, dashboard_charts):
        with column:
            st.markdown(f"**{chart_title}**")
            try:
                st.plotly_chart(chart, width="stretch", key=f"dashboard_{chart_title}")
            except (ImportError, TypeError, ValueError):
                logger.exception("Streamlit could not render a dashboard chart.")
                st.info(f"{chart_title} is available in the dataset but could not be rendered.")

with st.expander("Dataset profile and preview", expanded=True):
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Detected column types**")
        show_dataframe(
            pd.DataFrame(
                {
                    "Column": data.columns,
                    "Type": [str(data[column].dtype) for column in data.columns],
                    "Missing": [int(data[column].isna().sum()) for column in data.columns],
                    "Missing %": [
                        round(float(data[column].isna().mean() * 100), 2)
                        if len(data) else 0
                        for column in data.columns
                    ],
                    "Distinct": [int(data[column].nunique(dropna=True)) for column in data.columns],
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Numeric: {', '.join(numeric_columns) or 'none'}")
        st.caption(f"Categorical: {', '.join(categorical_columns) or 'none'}")
        st.caption(f"Date/time: {', '.join(date_columns) or 'none'}")
        if profile["date_ranges"]:
            st.markdown("**Date ranges**")
            show_dataframe(
                pd.DataFrame(
                    [
                        {"Column": column, **limits}
                        for column, limits in profile["date_ranges"].items()
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        if profile["category_frequencies"]:
            st.markdown("**Frequent category values**")
            show_dataframe(
                pd.DataFrame(
                    [
                        {"Column": column, **item}
                        for column, values in profile["category_frequencies"].items()
                        for item in values
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
    with right:
        st.markdown("**Data preview**")
        preview_page_size = 20
        preview_page_count = max(1, (len(data) + preview_page_size - 1) // preview_page_size)
        preview_page = st.number_input(
            "Preview page",
            min_value=1,
            max_value=preview_page_count,
            value=1,
            step=1,
            key=f"preview_page_{dataset_name}",
        )
        preview_start = (int(preview_page) - 1) * preview_page_size
        show_dataframe(
            data.iloc[preview_start : preview_start + preview_page_size],
            width="stretch",
            hide_index=True,
        )
        if numeric_columns:
            st.markdown("**Numeric descriptive statistics**")
            statistics = (
                data[numeric_columns]
                .describe()
                .T
                .rename_axis("Metric")
                .reset_index()
                .round(2)
            )
            show_dataframe(statistics, width="stretch", hide_index=True)

suggestions = generate_suggested_questions(
    data,
    mode=mode.lower(),
    table_name=dataset_name,
    schema=schema,
)

with st.sidebar:
    st.subheader(f"Suggested questions ({len(suggestions.questions)})")
    if suggestions.limitation:
        st.caption(suggestions.limitation)
    for index, example in enumerate(suggestions.questions):
        st.button(
            example,
            key=f"suggested_{session_id}_{dataset_name}_{index}",
            use_container_width=True,
            on_click=_queue_suggested_question,
            args=(example, session_id),
        )

st.subheader("Ask your data")
question_input_key = f"question_input_{session_id}"
pending_question_key = f"pending_suggested_question_{session_id}"
last_query_key = f"last_query_{session_id}"
query_error_key = f"query_error_{session_id}"
history_key = f"question_history_{session_id}"
with st.form(f"question_form_{session_id}"):
    question = st.text_input(
        "Business question",
        key=question_input_key,
        placeholder="For example: Which department has the highest average salary?",
        max_chars=1_000,
    )
    submitted = st.form_submit_button(f"Ask {APP_NAME}", type="primary")
pending_question = st.session_state.pop(pending_question_key, None)
if pending_question is not None:
    question = pending_question
    submitted = True

if submitted:
    st.session_state.pop(last_query_key, None)
    st.session_state.pop(query_error_key, None)
    if not question.strip():
        st.session_state[query_error_key] = "Enter a business question first."
    else:
        try:
            with st.spinner("Generating, validating, and executing a read-only SQL query..."):
                answer = answer_question(
                    question=question,
                    mode=mode,
                    table_name=dataset_name,
                    schema=schema,
                    profile=profile,
                    api_key=api_key,
                    model=selected_model,
                    categorical_values=_categorical_values(
                        data,
                        [str(column) for column in data.columns],
                    ),
                    database_path=database_path,
                )
            if (
                answer.result is not None
                and answer.result.status == "success"
                and answer.answer
            ):
                session_history = st.session_state.setdefault(history_key, [])
                session_history.insert(
                    0,
                    {
                        "id": uuid.uuid4().hex,
                        "dataset": dataset_name,
                        "question": question,
                        "sql": answer.result.sql,
                        "result": answer.result.dataframe.copy(),
                        "answer": answer.answer,
                        "explanation": answer.explanation,
                        "generation_source": answer.generation_source,
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                )
            st.session_state[last_query_key] = {
                "dataset": dataset_name,
                "question": question,
                "plan": answer.plan,
                "sql": answer.result.sql if answer.result else answer.plan.sql,
                "validation_status": answer.validation_status,
                "validation_error": answer.validation_error,
                "result": answer.result,
                "answer": answer.answer,
                "explanation": answer.explanation,
                "generation_source": answer.generation_source,
                "fallback_reason": answer.fallback_reason,
                "analysis_warning": answer.explanation_warning,
            }
        except (LLMServiceError, SQLValidationError, OSError, sqlite3.Error, ValueError) as exc:
            logger.exception("Could not complete the BizInsight question-answer flow.")
            st.session_state[query_error_key] = str(exc) or (
                "The question could not be answered from the selected dataset."
            )

if st.session_state.get(query_error_key):
    st.error(st.session_state[query_error_key])

last_query = st.session_state.get(last_query_key)
if last_query and last_query.get("dataset") == dataset_name:
    plan = last_query["plan"]
    result = last_query["result"]
    st.divider()
    st.subheader("Answer")
    st.caption(
        f"SQL generation: {last_query['generation_source']} · "
        f"Dataset: {dataset_labels.get(dataset_name, dataset_name)}"
    )
    st.markdown("**User question**")
    st.write(last_query["question"])
    if plan.clarification:
        st.info(plan.clarification)
    if last_query.get("fallback_reason"):
        st.caption(
            "Gemini was not used for this answer because: "
            f"{last_query['fallback_reason']}"
        )
    if last_query.get("sql"):
        st.markdown("**Generated SQL query**")
        st.code(last_query["sql"], language="sql")
    else:
        st.markdown("**Generated SQL query**")
        st.info("No SQL was generated because this question needs clarification.")
    if last_query.get("analysis_warning"):
        st.warning(
            f"The verified SQL result is still available, but Gemini could not provide an explanation: "
            f"{last_query['analysis_warning']}"
        )
    if last_query["validation_status"] == "passed":
        st.success("Query execution status: SQL validated and executed successfully.")
    elif last_query["validation_status"] == "rejected":
        st.error(f"SQL validation rejected the query: {last_query['validation_error']}")
    elif last_query["validation_status"] == "execution failed":
        st.error(f"Query execution status: failed. {last_query['validation_error'] or ''}")
    elif last_query["validation_status"] == "needs clarification":
        st.info("Query execution status: not run; clarification is required.")
    if result is not None:
        if result.status == "success":
            st.caption(f"Completed in {result.duration_seconds:.3f}s.")
            st.markdown("**Observed result**")
            show_dataframe(result.dataframe, width="stretch", hide_index=True)
            st.markdown("**Natural-language answer**")
            st.write(last_query["answer"] or summarize_results(result.dataframe))
            if last_query.get("explanation"):
                st.markdown("**Explanation**")
                st.write(last_query["explanation"])
            if result.dataframe.empty:
                st.info("The approved query returned no rows.")
            else:
                try:
                    chart = build_chart(result.dataframe, last_query["question"], plan.visualization)
                except (KeyError, TypeError, ValueError):
                    logger.exception("Could not build a chart for the query results.")
                    chart = None
                if chart is not None:
                    st.subheader("Visualization")
                    try:
                        st.plotly_chart(chart, width="stretch")
                    except (ImportError, TypeError, ValueError):
                        logger.exception("Streamlit could not render the result visualization.")
                        st.info("The query results are available, but the chart could not be rendered.")
        else:
            st.error(result.error or "Query execution failed.")
