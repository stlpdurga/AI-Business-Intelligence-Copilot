from pathlib import Path

from src.session_workspace import session_database_path


def test_session_database_paths_are_isolated_and_temporary():
    first_state = {}
    second_state = {}

    first_path = session_database_path(first_state)
    second_path = session_database_path(second_state)

    assert session_database_path(first_state) == first_path
    assert first_path != second_path
    assert isinstance(first_path, Path)
    assert first_path.parent.exists()
    assert second_path.parent.exists()


def test_suggested_question_submits_without_sign_in(monkeypatch):
    import config
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "get_google_api_key", lambda: None)
    monkeypatch.setattr(config, "get_google_api_key_source", lambda: "not configured")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()
    workspace = app.session_state["_bizinsight_session_workspace"]
    try:
        visible_text = "\n".join(
            str(element.value)
            for group in (
                app.title,
                app.header,
                app.subheader,
                app.caption,
                app.markdown,
                app.warning,
                app.error,
                app.info,
            )
            for element in group
        )
        assert not app.exception
        assert app.title[0].value == "BizInsight"
        assert "Secure sign-in setup required" not in visible_text
        assert "limited to this browser session" in visible_text

        suggested_button = next(
            button for button in app.button if str(button.key).startswith("suggested_")
        )
        question = suggested_button.label
        suggested_button.click().run()

        assert not app.exception
        assert any(element.value == "Answer" for element in app.subheader)
        question_input = next(
            element for element in app.text_input if element.label == "Business question"
        )
        assert question_input.value == question
        session_id = app.session_state["bizinsight_session_id"]
        assert len(app.session_state[f"question_history_{session_id}"]) == 1
    finally:
        workspace.cleanup()
