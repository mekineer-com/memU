from __future__ import annotations

import sqlite3
import struct
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from pydantic import BaseModel
from sqlalchemy import event
from sqlalchemy.schema import CreateTable

from memu.app.service import MemoryService
from memu.database.sqlite.schema import get_sqlite_sqlalchemy_models
from memu.database.sqlite.session import SQLiteSessionManager
from memu.database.sqlite.sqlite import SQLiteStore


class EmbeddingBlobScope(BaseModel):
    user_id: str | None = None


class LegacyEmbeddingScope(BaseModel):
    user_id: str | None = None


def _service() -> MemoryService:
    return MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": EmbeddingBlobScope},
    )


def test_embedding_blob_round_trips_across_repositories(tmp_path) -> None:
    dsn = f"sqlite:///{tmp_path / 'round-trip.db'}"
    store = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)
    scope = {"user_id": "blob"}

    item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="before",
        embedding=[0.1, 0.2],
        user_data=scope,
    )
    updated_item = store.memory_item_repo.update_item(item_id=item.id, embedding=[0.3, 0.4])
    with store._sessions.session() as session, session.begin():
        edited_item = store.memory_item_repo.update_summary_with_history(
            item_id=item.id, summary="after", embedding=[0.5, 0.6], where=scope, session=session,
        )

    category = store.memory_category_repo.get_or_create_category(
        name="blob category",
        description="blob category",
        embedding=[1.1, 1.2],
        user_data=scope,
    )
    updated_category = store.memory_category_repo.update_category(
        category_id=category.id,
        embedding=[1.3, 1.4],
    )

    resource = store.resource_repo.create_resource(
        url="blob-resource",
        modality="conversation",
        local_path="blob-resource",
        caption=None,
        embedding=[2.1, 2.2],
        user_data=scope,
    )
    observer = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)
    assert observer.resource_repo.list_resources()[resource.id].embedding == pytest.approx([2.1, 2.2])
    assert observer.memory_category_repo.list_categories(scope)[category.id].embedding == pytest.approx([1.3, 1.4])
    updated_resource = store.resource_repo.create_resource(
        url="blob-resource",
        modality="conversation",
        local_path="blob-resource",
        caption=None,
        embedding=[2.3, 2.4],
        user_data=scope,
    )

    assert updated_item.embedding == pytest.approx([0.3, 0.4])
    assert edited_item.embedding == pytest.approx([0.5, 0.6])
    assert updated_category.embedding == pytest.approx([1.3, 1.4])
    assert updated_resource.id == resource.id
    assert updated_resource.embedding == pytest.approx([2.3, 2.4])
    store.memory_category_repo.update_category(category_id=category.id, description="persisted update", where=scope)
    assert observer.resource_repo.list_resources()[resource.id].embedding == pytest.approx([2.3, 2.4])
    assert observer.memory_category_repo.list_categories(scope)[category.id].description == "persisted update"
    with store._sessions.session() as session:
        rolled_back = store.resource_repo.create_resource(
            url="rolled-back", modality="image", local_path="rolled-back", caption="not committed",
            embedding=[2.3, 2.4], user_data=scope, session=session,
        )
        store.memory_category_repo.update_category(
            category_id=category.id, summary="not committed", where=scope, session=session,
        )
        session.rollback()
    assert rolled_back.id not in store.resource_repo.list_resources()
    assert store.memory_category_repo.list_categories(scope)[category.id].summary is None
    other_resource = store.resource_repo.create_resource(
        url="other-scope", modality="image", local_path="other-scope", caption=None,
        embedding=[2.3, 2.4], user_data={"user_id": "other"},
    )
    assert set(store.resource_repo.list_resources(scope)) == {resource.id}
    assert set(store.resource_repo.list_resources()) == {resource.id, other_resource.id}
    assert set(observer.resource_repo.clear_resources({"user_id": "other"})) == {other_resource.id}
    assert set(store.resource_repo.list_resources()) == {resource.id}
    observer.close()

    with store._sessions.engine.connect() as conn:
        canonical = [
            conn.exec_driver_sql(
                "SELECT typeof(embedding), length(embedding) FROM memory_items WHERE id = ?", (item.id,)
            ).one(),
            conn.exec_driver_sql(
                "SELECT typeof(embedding), length(embedding) FROM categories WHERE id = ?", (category.id,)
            ).one(),
            conn.exec_driver_sql(
                "SELECT typeof(embedding), length(embedding) FROM resources WHERE id = ?", (resource.id,)
            ).one(),
        ]
        history_type, history_blob = conn.exec_driver_sql(
            "SELECT typeof(embedding_before), embedding_before FROM memory_item_edit_history WHERE memory_item_id = ?",
            (item.id,),
        ).one()

    assert canonical == [("blob", 8), ("blob", 8), ("blob", 8)]
    assert history_type == "blob"
    assert struct.unpack("2f", history_blob) == pytest.approx((0.3, 0.4))


def test_store_rejects_legacy_text_embeddings(tmp_path) -> None:
    dsn = f"sqlite:///{tmp_path / 'legacy.db'}"
    models = get_sqlite_sqlalchemy_models(scope_model=LegacyEmbeddingScope)
    manager = SQLiteSessionManager(dsn=dsn)
    try:
        current_ddl = str(CreateTable(models.Resource.__table__).compile(manager.engine))
        legacy_ddl = current_ddl.replace("embedding BLOB", "embedding TEXT")
        assert legacy_ddl != current_ddl
        with manager.engine.begin() as conn:
            conn.exec_driver_sql(legacy_ddl)
            conn.exec_driver_sql(
                "INSERT INTO resources "
                "(id, created_at, updated_at, url, modality, local_path, embedding, user_id) "
                "VALUES ('legacy', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, 'legacy', "
                "'conversation', 'legacy', ?, 'legacy')",
                ("[0.25, 0.75]",),
            )
    finally:
        manager.close()

    with pytest.raises(RuntimeError, match=r"non-canonical SQLite embeddings \(resources: non_blob=1"):
        SQLiteStore(dsn=dsn, scope_model=LegacyEmbeddingScope, sqla_models=models)


@pytest.mark.parametrize(
    ("blob", "error"),
    [
        (b"", "empty_blob=1, malformed_blob=0"),
        (b"bad", "empty_blob=0, malformed_blob=1"),
    ],
)
def test_store_rejects_invalid_embedding_blob(tmp_path, blob: bytes, error: str) -> None:
    dsn = f"sqlite:///{tmp_path / 'invalid.db'}"
    store = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)
    with store._sessions.engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO resources "
            "(id, created_at, updated_at, url, modality, local_path, embedding, user_id) "
            "VALUES ('empty', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, 'empty', 'conversation', 'empty', ?, 'blob')",
            (blob,),
        )
    store.close()

    with pytest.raises(RuntimeError, match=error):
        SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)


def test_malformed_embedding_blob_fails_loudly() -> None:
    store = _service()._get_database()
    resource = store.resource_repo.create_resource(
        url="malformed",
        modality="conversation",
        local_path="malformed",
        caption=None,
        embedding=[1.0],
        user_data={"user_id": "blob"},
    )
    with store._sessions.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE resources SET embedding = ? WHERE id = ?", (b"bad", resource.id))
    with pytest.raises(ValueError, match="Malformed embedding BLOB length: 3 bytes"):
        store.resource_repo.list_resources({"user_id": "blob"})


def test_empty_embedding_write_fails_loudly() -> None:
    store = _service()._get_database()
    with pytest.raises(ValueError, match="Embedding vector cannot be empty"):
        store.resource_repo.create_resource(
            url="empty",
            modality="conversation",
            local_path="empty",
            caption=None,
            embedding=[],
            user_data={"user_id": "blob"},
        )


@pytest.mark.parametrize("embedding", [[float("nan")], [1e39]])
def test_non_finite_float32_embedding_write_fails_loudly(embedding) -> None:
    store = _service()._get_database()
    with pytest.raises(ValueError, match="finite"):
        store.resource_repo.create_resource(
            url="non-finite",
            modality="conversation",
            local_path="non-finite",
            caption=None,
            embedding=embedding,
            user_data={"user_id": "blob"},
        )


def test_embedding_profile_stamps_first_write_and_rejects_wrong_database(tmp_path) -> None:
    dsn = f"sqlite:///{tmp_path / 'profile.db'}"
    profile = "text-embedding-3-large:3072"
    store = SQLiteStore(
        dsn=dsn,
        scope_model=EmbeddingBlobScope,
        embedding_profile=profile,
    )
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT profile FROM embedding_profile").first() is None
    with store._sessions.session() as session:
        store._sessions.guard_embedding_write(session, 3072)
        store._sessions.guard_embedding_write(session, 3072)
        with store._sessions.engine.connect() as observer:
            assert observer.exec_driver_sql("SELECT profile FROM embedding_profile").first() is None
        session.rollback()
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT profile FROM embedding_profile").first() is None
    with pytest.raises(ValueError, match="expected 3072, got 2"):
        store.resource_repo.create_resource(
            url="wrong-dimension",
            modality="image",
            local_path="wrong-dimension",
            caption=None,
            embedding=[1.0, 0.0],
            user_data={"user_id": "blob"},
        )
    store.resource_repo.create_resource(
        url="image",
        modality="image",
        local_path="image",
        caption="caption",
        embedding=[0.0] * 3072,
        user_data={"user_id": "blob"},
    )
    store.close()

    matching = SQLiteStore(
        dsn=dsn,
        scope_model=EmbeddingBlobScope,
        embedding_profile=profile,
    )
    matching.resource_repo.create_resource(
        url="same-profile", modality="conversation", local_path="same-profile", caption=None,
        embedding=[0.0] * 3072, user_data={"user_id": "blob"},
    )
    matching.close()
    with pytest.raises(RuntimeError, match="database=text-embedding-3-large:3072 configured=gemini"):
        SQLiteStore(
            dsn=dsn,
            scope_model=EmbeddingBlobScope,
            embedding_profile="gemini-embedding-2:3072",
        )


def test_embedding_profile_interleaved_first_writes(tmp_path) -> None:
    profile = "text-embedding-3-large:3072"
    store = SQLiteStore(
        dsn=f"sqlite:///{tmp_path / 'interleaved.db'}",
        scope_model=EmbeddingBlobScope,
        embedding_profile=profile,
    )
    first_statements = []
    barrier = Barrier(2, timeout=5)

    def interleave(conn, _cursor, statement, _parameters, _context, _executemany):
        if "embedding_profile" in statement and not conn.info.get("profile_check_started"):
            conn.info["profile_check_started"] = True
            first_statements.append(statement)
            # Both sessions reach their first profile operation before either executes it.
            barrier.wait()

    def write():
        with store._sessions.session() as session:
            store._sessions.guard_embedding_write(session, 3072)
            session.commit()

    event.listen(store._sessions.engine, "before_cursor_execute", interleave)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(write) for _ in range(2)]
            for future in futures:
                future.result(timeout=10)
        assert len(first_statements) == 2
        assert all(statement.startswith("INSERT INTO embedding_profile") for statement in first_statements)
        with store._sessions.engine.connect() as conn:
            assert conn.exec_driver_sql("SELECT id, profile FROM embedding_profile").all() == [(1, profile)]
    finally:
        event.remove(store._sessions.engine, "before_cursor_execute", interleave)
        store.close()


def test_embedding_profile_mismatch_rolls_back_caller_write(tmp_path) -> None:
    profile = "text-embedding-3-large:3072"
    dsn = f"sqlite:///{tmp_path / 'mismatch.db'}"
    store = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope, embedding_profile=profile)
    manager = SQLiteSessionManager(dsn=dsn)
    manager.embedding_profile = "gemini-embedding-2:3072"
    try:
        with store._sessions.session() as session:
            store._sessions.guard_embedding_write(session, 3072)
            session.commit()
        with manager.session() as session:
            store.resource_repo.create_resource(
                url="rolled-back", modality="conversation", local_path="rolled-back", caption=None,
                embedding=None, user_data={"user_id": "blob"}, session=session,
            )
            with pytest.raises(RuntimeError, match="database=text-embedding-3-large:3072 configured=gemini"):
                manager.guard_embedding_write(session, 3072)
            session.rollback()
        assert store.resource_repo.list_resources() == {}
        with store._sessions.engine.connect() as conn:
            assert conn.exec_driver_sql("SELECT profile FROM embedding_profile").one() == (profile,)
    finally:
        manager.close()
        store.close()


def test_populated_unstamped_database_refuses_profiled_open(tmp_path) -> None:
    dsn = f"sqlite:///{tmp_path / 'unstamped.db'}"
    store = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)
    store.resource_repo.create_resource(
        url="legacy",
        modality="image",
        local_path="legacy",
        caption=None,
        embedding=[0.0] * 3072,
        user_data={"user_id": "blob"},
    )
    store.close()
    with pytest.raises(RuntimeError, match="populated database is missing embedding profile"):
        SQLiteStore(
            dsn=dsn,
            scope_model=EmbeddingBlobScope,
            embedding_profile="text-embedding-3-large:3072",
        )


@pytest.mark.parametrize("empty_fts", [False, True])
def test_current_schema_reopen_preserves_all_data(tmp_path, empty_fts) -> None:
    path = tmp_path / "current.db"
    dsn = f"sqlite:///{path}"
    store = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)
    try:
        store.memory_item_repo.create_item(
            memory_type="knowledge", summary="Fictional explorer collects moon rocks", embedding=[0.25, 0.75],
            user_data={"user_id": "fictional-explorer"},
        )
        with store._sessions.engine.begin() as conn:
            conn.exec_driver_sql("ALTER TABLE memory_items ADD COLUMN preserved_note TEXT")
            conn.exec_driver_sql("UPDATE memory_items SET preserved_note = 'keep', approved_at = NULL")
            if empty_fts:
                conn.exec_driver_sql("DELETE FROM memory_items_fts")
    finally:
        store.close()
    with sqlite3.connect(path) as conn:
        before = list(conn.iterdump())
    reopened = SQLiteStore(dsn=dsn, scope_model=EmbeddingBlobScope)
    reopened.close()
    with sqlite3.connect(path) as conn:
        assert list(conn.iterdump()) == before
