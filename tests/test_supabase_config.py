import base64
import json

from config import (
    get_supabase_auth_redirect_url,
    get_supabase_config,
    get_supabase_config_status,
)


def _legacy_jwt(role: str) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"role": role}).encode()).decode().rstrip("=")
    return f"header.{payload}.signature"


def test_supabase_config_accepts_https_project_and_publishable_key(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co/")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "sb_publishable_public-key")

    assert get_supabase_config() == (
        "https://example.supabase.co",
        "sb_publishable_public-key",
    )


def test_supabase_config_loads_streamlit_cloud_secrets(monkeypatch):
    import streamlit as st

    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "SUPABASE_URL": "https://cloud-project.supabase.co",
            "SUPABASE_ANON_KEY": "sb_publishable_cloud-test",
            "SUPABASE_AUTH_REDIRECT_URL": "https://bizinsight.streamlit.app/",
        },
    )

    assert get_supabase_config() == (
        "https://cloud-project.supabase.co",
        "sb_publishable_cloud-test",
    )
    assert get_supabase_auth_redirect_url() == "https://bizinsight.streamlit.app/"


def test_streamlit_secrets_take_precedence_over_stale_environment_values(monkeypatch):
    import streamlit as st

    monkeypatch.setenv("SUPABASE_URL", "https://stale-project.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "stale-anon-key")
    monkeypatch.setattr(
        st,
        "secrets",
        {
            "SUPABASE_URL": "https://configured-project.supabase.co",
            "SUPABASE_ANON_KEY": "sb_publishable_configured",
        },
    )

    assert get_supabase_config() == (
        "https://configured-project.supabase.co",
        "sb_publishable_configured",
    )


def test_secrets_loading_exception_falls_back_without_logging_secret_values(monkeypatch, caplog):
    import streamlit as st

    class BrokenSecrets:
        def __getitem__(self, name):
            assert name in {"SUPABASE_URL", "SUPABASE_ANON_KEY"}
            raise ValueError("untrusted TOML detail")

    monkeypatch.setattr(st, "secrets", BrokenSecrets())
    monkeypatch.setenv("SUPABASE_URL", "https://environment-project.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "environment-public-key")

    assert get_supabase_config() == (
        "https://environment-project.supabase.co",
        "environment-public-key",
    )
    assert "untrusted TOML detail" not in caplog.text


def test_supabase_config_rejects_service_role_credentials(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    for service_key in ("sb_secret_private-key", _legacy_jwt("service_role")):
        monkeypatch.setenv("SUPABASE_ANON_KEY", service_key)
        assert get_supabase_config() is None


def test_supabase_config_rejects_insecure_remote_urls_but_allows_local_development(monkeypatch):
    monkeypatch.setenv("SUPABASE_ANON_KEY", "local-test-key")
    monkeypatch.setenv("SUPABASE_URL", "http://example.supabase.co")
    assert get_supabase_config() is None

    monkeypatch.setenv("SUPABASE_URL", "http://localhost:54321")
    assert get_supabase_config() == ("http://localhost:54321", "local-test-key")


def test_supabase_config_status_names_missing_settings_without_echoing_values(monkeypatch):
    def empty_setting(name):
        assert name in {"SUPABASE_URL", "SUPABASE_ANON_KEY"}
        return ""

    monkeypatch.setattr("config._read_setting", empty_setting)

    config, issue = get_supabase_config_status()

    assert config is None
    assert issue == "Missing required setting(s): SUPABASE_URL, SUPABASE_ANON_KEY."


def test_supabase_config_status_rejects_service_role_key_with_safe_message(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "sb_secret_do-not-use")

    config, issue = get_supabase_config_status()

    assert config is None
    assert issue is not None
    assert "service-role keys are rejected" in issue
    assert "do-not-use" not in issue
