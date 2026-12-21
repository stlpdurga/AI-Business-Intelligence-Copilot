from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


_WORKSPACE_KEY = "_bizinsight_session_workspace"


def session_database_path(session_state: Any) -> Path:
    workspace = session_state.get(_WORKSPACE_KEY)
    if not isinstance(workspace, TemporaryDirectory):
        workspace = TemporaryDirectory(prefix="bizinsight-session-")
        session_state[_WORKSPACE_KEY] = workspace
    return Path(workspace.name) / "business.db"
