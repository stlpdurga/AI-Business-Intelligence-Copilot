import base64
import json

from config import get_supabase_config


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
