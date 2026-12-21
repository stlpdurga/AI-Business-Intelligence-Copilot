import base64
import json
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values, load_dotenv

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
APP_NAME = "BizInsight"
_GOOGLE_API_KEY_WAS_SET_BEFORE_DOTENV = bool(
    os.getenv("GOOGLE_API_KEY", "").strip()
)
load_dotenv(BASE_DIR / ".env", override=False)
DATABASE_PATH = Path(os.getenv("BI_DATABASE_PATH", BASE_DIR / "business.db")).resolve()
MAX_CSV_BYTES = 20 * 1024 * 1024
MAX_CSV_ROWS = 100_000
MAX_RESULT_ROWS = int(os.getenv("BI_MAX_RESULT_ROWS", "1000"))
if not 1 <= MAX_RESULT_ROWS <= 10_000:
    raise ValueError("BI_MAX_RESULT_ROWS must be between 1 and 10000.")
QUERY_TIMEOUT_SECONDS = 2.0
GEMINI_TIMEOUT_SECONDS = float(os.getenv("BI_GEMINI_TIMEOUT_SECONDS", "30"))
if not 1 <= GEMINI_TIMEOUT_SECONDS <= 120:
    raise ValueError("BI_GEMINI_TIMEOUT_SECONDS must be between 1 and 120.")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
_GOOGLE_API_KEY_PLACEHOLDERS = {
    "your-google-api-key",
    "your-google-ai-studio-api-key",
    "replace-with-your-api-key",
}


def _normalize_api_key(value: str) -> str:
    key = value.strip()
    if len(key) >= 2 and key[0] in {"'", '"'} and key[-1] == key[0]:
        return key[1:-1].strip()
    return key


def get_google_api_key() -> str:
    key = _normalize_api_key(os.getenv("GOOGLE_API_KEY", ""))
    if key and key.lower() not in _GOOGLE_API_KEY_PLACEHOLDERS:
        return key

    try:
        import streamlit as st
    except ImportError:
        return ""
    try:
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        return ""
    try:
        return _normalize_api_key(str(st.secrets.get("GOOGLE_API_KEY", "")))
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return ""


def get_google_api_key_source() -> str:
    key = _normalize_api_key(os.getenv("GOOGLE_API_KEY", ""))
    if key and key.lower() not in _GOOGLE_API_KEY_PLACEHOLDERS:
        dotenv_key = _normalize_api_key(
            str(dotenv_values(BASE_DIR / ".env").get("GOOGLE_API_KEY") or "")
        )
        if _GOOGLE_API_KEY_WAS_SET_BEFORE_DOTENV or key != dotenv_key:
            return "process environment"
        return "project-root .env"

    try:
        import streamlit as st
    except ImportError:
        return "not configured"
    try:
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        return "not configured"
    try:
        secret = _normalize_api_key(str(st.secrets.get("GOOGLE_API_KEY", "")))
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return "not configured"
    if secret and secret.lower() not in _GOOGLE_API_KEY_PLACEHOLDERS:
        return "Streamlit secrets"
    return "not configured"


def _read_setting(name: str) -> str:
    environment_value = os.getenv(name, "").strip()
    try:
        import streamlit as st
        from streamlit.errors import StreamlitAPIException, StreamlitSecretNotFoundError
    except ImportError:
        return environment_value
    try:
        secret_value = st.secrets[name]
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return environment_value
    except KeyError:
        return environment_value
    except (OSError, ValueError, StreamlitAPIException) as exc:
        logger.warning(
            "Streamlit secrets could not be read for %s (%s); using environment configuration.",
            name,
            type(exc).__name__,
        )
        return environment_value
    if secret_value is None:
        return environment_value
    return str(secret_value).strip() or environment_value


def get_supabase_config_status() -> tuple[tuple[str, str] | None, str | None]:
    supabase_url = _read_setting("SUPABASE_URL")
    anon_key = _read_setting("SUPABASE_ANON_KEY")
    missing = [
        name
        for name, value in (
            ("SUPABASE_URL", supabase_url),
            ("SUPABASE_ANON_KEY", anon_key),
        )
        if not value
    ]
    if missing:
        return None, f"Missing required setting(s): {', '.join(missing)}."
    if "your-project-ref" in supabase_url.lower() or "your-supabase" in anon_key.lower():
        return None, "Replace the Supabase placeholder values with your project's URL and public key."
    if not _is_secure_supabase_url(supabase_url):
        return None, "SUPABASE_URL must be an HTTPS project URL (localhost is allowed for development)."
    if _is_service_role_key(anon_key):
        return None, "SUPABASE_ANON_KEY must be a publishable/anon key; service-role keys are rejected."
    return (supabase_url.rstrip("/"), anon_key), None


def get_supabase_config() -> tuple[str, str] | None:
    return get_supabase_config_status()[0]


def _is_secure_supabase_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    if not parsed.scheme or not parsed.hostname or parsed.username or parsed.password:
        return False
    return parsed.scheme == "https" or parsed.hostname in {"localhost", "127.0.0.1"}


def _is_service_role_key(value: str) -> bool:
    key = value.strip()
    if key.lower().startswith(("sb_secret_", "service_role_")):
        return True
    parts = key.split(".")
    if len(parts) != 3:
        return False
    try:
        payload_text = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_text).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("role") == "service_role"


def get_supabase_auth_redirect_url() -> str | None:
    return _read_setting("SUPABASE_AUTH_REDIRECT_URL") or None
