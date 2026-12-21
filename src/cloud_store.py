from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pandas as pd
from postgrest.exceptions import APIError as PostgrestAPIError
from storage3.utils import StorageException
from supabase import Client, ClientOptions, create_client
from supabase_auth.errors import AuthApiError

from config import MAX_CSV_BYTES

logger = logging.getLogger(__name__)
STORAGE_BUCKET = "bizinsight-datasets"
_ALLOWED_SUFFIXES = {".csv", ".xlsx", ".xls"}
_CONTENT_TYPES = {
    ".csv": "text/csv",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
}
_DATASET_TABLE_NAME = re.compile(r"^dataset_[0-9a-f]{16}$")


class AuthenticationError(RuntimeError):
    """The supplied Supabase session is not valid for this application."""


class CloudStoreError(RuntimeError):
    """A user-scoped Supabase operation could not be completed."""


def _uuid(value: str, label: str) -> str:
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"The {label} identifier is invalid.") from exc


def _safe_json(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if hasattr(value, "item"):
        return _safe_json(value.item())
    return str(value)


def user_cache_database_path(user_id: str) -> Path:
    normalized_user_id = _uuid(user_id, "user")
    cache_id = hashlib.sha256(normalized_user_id.encode("ascii")).hexdigest()[:32]
    return Path.home() / ".bizinsight" / "user-cache" / f"{cache_id}.db"


def create_authenticated_client(
    supabase_url: str,
    anon_key: str,
    access_token: str,
) -> tuple[Client, Any]:
    if not access_token or len(access_token) > 16_384:
        raise AuthenticationError("Your sign-in session is missing or invalid. Please sign in again.")
    client = create_client(
        supabase_url,
        anon_key,
        ClientOptions(
            headers={"Authorization": f"Bearer {access_token}"},
            auto_refresh_token=False,
            persist_session=False,
        ),
    )
    try:
        response = client.auth.get_user(access_token)
    except AuthApiError as exc:
        raise AuthenticationError(
            "Your sign-in session could not be verified. Please sign in again."
        ) from exc
    except httpx.HTTPError as exc:
        raise CloudStoreError("Supabase could not be reached to verify your sign-in.") from exc
    user = response.user
    if user is None:
        raise AuthenticationError("Your sign-in session is no longer valid. Please sign in again.")
    _uuid(user.id, "user")
    return client, user


def upsert_user_profile(client: Client, user: Any) -> None:
    user_id = _uuid(str(getattr(user, "id", "")), "user")
    metadata = getattr(user, "user_metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}

    def bounded_text(value: Any, maximum: int) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()[:maximum]

    raw_email = bounded_text(getattr(user, "email", None), 320)
    email_verified = bool(
        raw_email
        and getattr(user, "email_confirmed_at", None)
    )
    display_name = bounded_text(
        metadata.get("full_name") or metadata.get("name") or metadata.get("preferred_username"),
        255,
    )
    avatar_url = bounded_text(metadata.get("avatar_url") or metadata.get("picture"), 2_048)
    if avatar_url:
        try:
            parsed_avatar_url = urlsplit(avatar_url)
            valid_avatar_url = (
                parsed_avatar_url.scheme == "https"
                and bool(parsed_avatar_url.hostname)
                and not parsed_avatar_url.username
                and not parsed_avatar_url.password
            )
        except ValueError:
            valid_avatar_url = False
        if not valid_avatar_url:
            avatar_url = None

    row = {
        "user_id": user_id,
        "email": raw_email if email_verified else None,
        "email_verified": email_verified,
        "display_name": display_name,
        "avatar_url": avatar_url,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        client.table("bi_profiles").upsert(row, on_conflict="user_id").execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("User profile save failed (%s).", type(exc).__name__)
        raise CloudStoreError("Your verified BizInsight profile could not be saved.") from exc


def list_dataset_uploads(client: Client, owner_id: str) -> list[dict[str, Any]]:
    try:
        response = (
            client.table("bi_datasets")
            .select(
                "id,owner_id,filename,storage_path,sha256,file_size_bytes,row_count,"
                "column_count,sheet_name,table_name,created_at"
            )
            .eq("owner_id", _uuid(owner_id, "user"))
            .order("created_at", desc=True)
            .execute()
        )
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Dataset listing failed (%s).", type(exc).__name__)
        raise CloudStoreError("Your saved datasets could not be loaded from Supabase.") from exc
    if not isinstance(response.data, list):
        raise CloudStoreError("Supabase returned an invalid saved-dataset response.")
    return response.data


def store_dataset_upload(
    client: Client,
    owner_id: str,
    dataset_id: str,
    filename: str,
    file_bytes: bytes,
    row_count: int,
    column_count: int,
    table_name: str,
    sheet_name: str | None = None,
) -> dict[str, Any]:
    owner_id = _uuid(owner_id, "user")
    dataset_id = _uuid(dataset_id, "dataset")
    suffix = Path(filename.replace("\\", "/")).suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise ValueError("Only CSV, XLSX, and XLS datasets can be stored.")
    if not file_bytes or len(file_bytes) > MAX_CSV_BYTES:
        raise ValueError(f"Dataset files must be between 1 byte and {MAX_CSV_BYTES // (1024 * 1024)} MB.")
    if row_count < 1 or column_count < 1 or not _DATASET_TABLE_NAME.fullmatch(table_name):
        raise ValueError("The uploaded dataset metadata is invalid.")
    safe_filename = Path(filename.replace("\\", "/")).name
    safe_filename = safe_filename[: 255 - len(suffix)] + suffix if len(safe_filename) > 255 else safe_filename
    storage_path = f"{owner_id}/{dataset_id}/source{suffix}"
    row = {
        "id": dataset_id,
        "owner_id": owner_id,
        "filename": safe_filename,
        "storage_path": storage_path,
        "sha256": hashlib.sha256(file_bytes).hexdigest(),
        "file_size_bytes": len(file_bytes),
        "row_count": int(row_count),
        "column_count": int(column_count),
        "sheet_name": sheet_name,
        "table_name": table_name,
    }
    try:
        client.storage.from_(STORAGE_BUCKET).upload(
            storage_path,
            file_bytes,
            file_options={"content-type": _CONTENT_TYPES[suffix], "upsert": "false"},
        )
    except (StorageException, httpx.HTTPError) as exc:
        logger.error("Dataset file upload failed (%s).", type(exc).__name__)
        raise CloudStoreError("The uploaded dataset file could not be stored securely.") from exc

    try:
        response = client.table("bi_datasets").insert(row).execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        try:
            client.storage.from_(STORAGE_BUCKET).remove([storage_path])
        except (StorageException, httpx.HTTPError) as cleanup_error:
            logger.error("Unreferenced dataset cleanup failed (%s).", type(cleanup_error).__name__)
        logger.error("Dataset metadata insert failed (%s).", type(exc).__name__)
        raise CloudStoreError("Dataset metadata could not be saved to Supabase.") from exc
    if not isinstance(response.data, list) or not response.data:
        raise CloudStoreError("Supabase did not confirm the saved dataset metadata.")
    return response.data[0]


def download_dataset_file(
    client: Client,
    owner_id: str,
    dataset: dict[str, Any],
) -> bytes:
    owner_id = _uuid(owner_id, "user")
    dataset_id = _uuid(str(dataset.get("id", "")), "dataset")
    storage_path = dataset.get("storage_path")
    suffix = Path(str(dataset.get("filename", ""))).suffix.lower()
    expected_path = f"{owner_id}/{dataset_id}/source{suffix}"
    if suffix not in _ALLOWED_SUFFIXES or storage_path != expected_path:
        raise CloudStoreError("The saved dataset file reference is invalid.")
    try:
        payload = client.storage.from_(STORAGE_BUCKET).download(storage_path)
    except (StorageException, httpx.HTTPError) as exc:
        logger.error("Dataset download failed (%s).", type(exc).__name__)
        raise CloudStoreError("The selected dataset could not be downloaded from Supabase.") from exc
    if not isinstance(payload, bytes):
        raise CloudStoreError("Supabase returned an invalid saved dataset file.")
    try:
        expected_size = int(dataset.get("file_size_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise CloudStoreError("The saved dataset size reference is invalid.") from exc
    if len(payload) != expected_size:
        raise CloudStoreError("The saved dataset failed its size integrity check.")
    if hashlib.sha256(payload).hexdigest() != dataset.get("sha256"):
        raise CloudStoreError("The saved dataset failed its integrity check.")
    return payload


def get_dataset_analysis(client: Client, owner_id: str, dataset_id: str) -> dict[str, Any] | None:
    try:
        response = (
            client.table("bi_analyses")
            .select("dataset_id,profile,statistics,insights,chart_metadata,ai_status,updated_at")
            .eq("owner_id", _uuid(owner_id, "user"))
            .eq("dataset_id", _uuid(dataset_id, "dataset"))
            .limit(1)
            .execute()
        )
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Dataset analysis lookup failed (%s).", type(exc).__name__)
        raise CloudStoreError("Saved dataset analysis could not be loaded.") from exc
    if not isinstance(response.data, list):
        raise CloudStoreError("Supabase returned an invalid dataset analysis response.")
    return response.data[0] if response.data else None


def save_dataset_analysis(
    client: Client,
    owner_id: str,
    dataset_id: str,
    profile: dict[str, Any],
    statistics: dict[str, Any],
    insights: list[dict[str, Any]],
    chart_metadata: list[dict[str, Any]],
    ai_status: str,
) -> None:
    if ai_status not in {"generated", "unavailable", "not_configured"}:
        raise ValueError("The automatic insight AI status is invalid.")
    row = {
        "owner_id": _uuid(owner_id, "user"),
        "dataset_id": _uuid(dataset_id, "dataset"),
        "profile": _safe_json(profile),
        "statistics": _safe_json(statistics),
        "insights": _safe_json(insights),
        "chart_metadata": _safe_json(chart_metadata),
        "ai_status": ai_status,
    }
    try:
        client.table("bi_analyses").upsert(row, on_conflict="dataset_id").execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Dataset analysis save failed (%s).", type(exc).__name__)
        raise CloudStoreError("Automatic insights could not be saved to Supabase.") from exc


def save_question_history(
    client: Client,
    owner_id: str,
    dataset_id: str | None,
    dataset_name: str,
    question: str,
    sql: str,
    result_frame: pd.DataFrame,
    answer: str,
    explanation: str | None,
    generation_source: str,
) -> None:
    row = {
        "owner_id": _uuid(owner_id, "user"),
        "dataset_id": _uuid(dataset_id, "dataset") if dataset_id else None,
        "dataset_name": dataset_name[:255],
        "question": question[:1_000],
        "sql": sql[:20_000],
        "result": json.loads(
            result_frame.to_json(orient="records", date_format="iso", default_handler=str)
        ),
        "answer": answer[:8_000],
        "explanation": explanation[:8_000] if explanation else None,
        "generation_source": generation_source[:100],
        "status": "success",
    }
    try:
        client.table("bi_question_history").insert(row).execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Question history insert failed (%s).", type(exc).__name__)
        raise CloudStoreError("The verified answer could not be saved to your history.") from exc


def list_question_history(
    client: Client,
    owner_id: str,
    search: str = "",
    dataset_id: str | None = None,
    sample_only: bool = False,
    offset: int = 0,
    page_size: int = 50,
) -> tuple[list[dict[str, Any]], int]:
    if offset < 0 or not 1 <= page_size <= 100:
        raise ValueError("The history page selection is invalid.")
    try:
        query = (
            client.table("bi_question_history")
            .select(
                "id,dataset_id,dataset_name,question,sql,result,answer,explanation,"
                "generation_source,status,created_at",
                count="exact",
            )
            .eq("owner_id", _uuid(owner_id, "user"))
            .order("created_at", desc=True)
        )
        if search.strip():
            query = query.ilike("question", f"%{search.strip()[:200]}%")
        if dataset_id:
            query = query.eq("dataset_id", _uuid(dataset_id, "dataset"))
        elif sample_only:
            query = query.is_("dataset_id", "null")
        response = query.range(offset, offset + page_size - 1).execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Question history listing failed (%s).", type(exc).__name__)
        raise CloudStoreError("Your saved question history could not be loaded.") from exc
    if not isinstance(response.data, list):
        raise CloudStoreError("Supabase returned an invalid question history response.")
    return response.data, int(response.count or 0)


def delete_question_history_entry(client: Client, owner_id: str, history_id: str) -> None:
    try:
        client.table("bi_question_history").delete().eq(
            "owner_id", _uuid(owner_id, "user")
        ).eq("id", _uuid(history_id, "history")).execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Question history delete failed (%s).", type(exc).__name__)
        raise CloudStoreError("The selected history item could not be deleted.") from exc


def clear_question_history(client: Client, owner_id: str) -> None:
    try:
        client.table("bi_question_history").delete().eq(
            "owner_id", _uuid(owner_id, "user")
        ).execute()
    except (PostgrestAPIError, httpx.HTTPError) as exc:
        logger.error("Question history clear failed (%s).", type(exc).__name__)
        raise CloudStoreError("Your saved question history could not be cleared.") from exc
