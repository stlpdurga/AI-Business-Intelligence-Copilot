from pathlib import Path

import streamlit.components.v1 as components

_COMPONENT = components.declare_component(
    "bizinsight_supabase_auth",
    path=str(Path(__file__).parent / "frontend" / "build"),
)


def auth_widget(
    supabase_url: str,
    anon_key: str,
    redirect_to: str,
    mode: str,
    oauth_code: str | None = None,
    oauth_error: str | None = None,
    key: str = "bizinsight_auth",
) -> dict | None:
    return _COMPONENT(
        supabase_url=supabase_url,
        anon_key=anon_key,
        redirect_to=redirect_to,
        mode=mode,
        oauth_code=oauth_code,
        oauth_error=oauth_error,
        key=key,
        default=None,
    )
