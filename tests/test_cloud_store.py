from types import SimpleNamespace
import uuid

import pytest

from src.cloud_store import (
    CloudStoreError,
    create_authenticated_client,
    download_dataset_file,
    list_question_history,
    user_cache_database_path,
)


def test_authenticated_client_uses_the_user_bearer_token(monkeypatch):
    user_id = str(uuid.uuid4())
    access_token = "user-access-token"
    captured = {}

    class FakeAuth:
        def get_user(self, token):
            assert token == access_token
            return SimpleNamespace(user=SimpleNamespace(id=user_id, email="user@example.test"))

    class FakeClient:
        auth = FakeAuth()

    def fake_create_client(url, key, options):
        captured.update(url=url, key=key, options=options)
        return FakeClient()

    monkeypatch.setattr("src.cloud_store.create_client", fake_create_client)
    client, user = create_authenticated_client(
        "https://example.supabase.co",
        "public-anon-key",
        access_token,
    )

    assert user.id == user_id
    assert client.auth is not None
    assert captured["options"].headers["Authorization"] == f"Bearer {access_token}"
    assert captured["options"].persist_session is False
    assert captured["options"].auto_refresh_token is False


def test_history_queries_are_scoped_by_owner_and_requested_filters():
    owner_id = str(uuid.uuid4())
    dataset_id = str(uuid.uuid4())
    captured = {"filters": []}

    class FakeQuery:
        def select(self, *_args, **_kwargs):
            _ = (_args, _kwargs)
            return self

        def eq(self, column, value):
            captured["filters"].append(("eq", column, value))
            return self

        def ilike(self, column, value):
            captured["filters"].append(("ilike", column, value))
            return self

        def is_(self, column, value):
            captured["filters"].append(("is", column, value))
            return self

        def order(self, *_args, **_kwargs):
            _ = (_args, _kwargs)
            return self

        def range(self, first, last):
            captured["range"] = (first, last)
            return self

        def execute(self):
            return SimpleNamespace(data=[], count=0)

    class FakeClient:
        def table(self, name):
            assert name == "bi_question_history"
            return FakeQuery()

    rows, total = list_question_history(
        FakeClient(),
        owner_id,
        search="tenure",
        dataset_id=dataset_id,
        offset=50,
        page_size=25,
    )

    assert rows == []
    assert total == 0
    assert ("eq", "owner_id", owner_id) in captured["filters"]
    assert ("eq", "dataset_id", dataset_id) in captured["filters"]
    assert ("ilike", "question", "%tenure%") in captured["filters"]
    assert captured["range"] == (50, 74)

    captured["filters"].clear()
    list_question_history(FakeClient(), owner_id, sample_only=True)
    assert ("is", "dataset_id", "null") in captured["filters"]


def test_download_rejects_a_foreign_owner_path_before_storage_access():
    owner_id = str(uuid.uuid4())
    dataset_id = str(uuid.uuid4())

    class FakeClient:
        storage_accessed = False

        @property
        def storage(self):
            self.storage_accessed = True
            raise AssertionError("A foreign path must not be requested.")

    client = FakeClient()
    dataset = {
        "id": dataset_id,
        "filename": "customers.csv",
        "storage_path": f"{uuid.uuid4()}/{dataset_id}/source.csv",
    }

    with pytest.raises(CloudStoreError, match="reference is invalid"):
        download_dataset_file(client, owner_id, dataset)
    assert client.storage_accessed is False


def test_user_cache_database_path_is_unique_and_does_not_expose_user_id():
    first_user = str(uuid.uuid4())
    second_user = str(uuid.uuid4())

    first_path = user_cache_database_path(first_user)
    second_path = user_cache_database_path(second_user)

    assert first_path != second_path
    assert first_user not in str(first_path)
    assert second_user not in str(second_path)
