import asyncio
from pathlib import Path
from datetime import UTC, datetime
from types import SimpleNamespace
from itertools import count

import pytest
import httpx
from pydantic import BaseModel

from memu.app import memorize_persistence
from memu.app import memorize_dedupe
from memu.app.memorize import StructuredMemoryEntry
from memu.database.models import Triple
from memu.app.service import MemoryService
from memu.llm.http_client import HTTPLLMClient
from memu.utils.video import VideoFrameExtractor
from memu.utils.conversation import parse_happened_at


class Scope(BaseModel):
    user_id: str | None = None
    soul_id: str | None = None


def _service(tmp_path: Path) -> MemoryService:
    return MemoryService(
        blob_config={"resources_dir": str(tmp_path)},
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": Scope},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("modality, outcome", [("audio", "timeout"), ("video", "timeout"), ("video", "empty"), ("video", "tool_calls")])
async def test_media_provider_failure_stops_memorize_before_storage(tmp_path, monkeypatch, modality, outcome):
    service = _service(tmp_path)
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    source = tmp_path / ("source.wav" if modality == "audio" else "source.mp4")
    source.write_bytes(b"fictional media")
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"fictional frame")
    monkeypatch.setattr(VideoFrameExtractor, "is_ffmpeg_available", lambda: True)
    monkeypatch.setattr(VideoFrameExtractor, "extract_middle_frame", lambda _path: str(frame))
    calls = 0

    async def handler(_request):
        nonlocal calls
        calls += 1
        if outcome == "timeout":
            await asyncio.Event().wait()
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop" if outcome == "empty" else outcome,
            "message": {"content": "" if outcome == "empty" else "not a tool runner"},
        }]})

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(transport=httpx.MockTransport(handler), **kwargs))
    client = HTTPLLMClient(base_url="https://example.test/", api_key="test", chat_model="fictional", timeout=0.02)
    client._min_call_gap = 0

    class NoEmbedding:
        async def embed(self, *_args):
            raise AssertionError("failed media must not start embedding")

    service._llm_clients.update(default=client, embedding=NoEmbedding())
    try:
        async with asyncio.timeout(0.5):
            with pytest.raises(TimeoutError if outcome == "timeout" else RuntimeError):
                await service.memorize(resource_url=str(source), modality=modality, user=scope)
        assert calls == 1
        assert service.database.resource_repo.list_resources(scope) == {}
        assert service.database.memory_item_repo.list_items(scope) == {}
        if modality == "video":
            assert not frame.exists()
    finally:
        service.database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [False, True])
async def test_video_local_failure_keeps_existing_fallback(tmp_path, monkeypatch, available):
    service = _service(tmp_path)
    monkeypatch.setattr(VideoFrameExtractor, "is_ffmpeg_available", lambda: available)

    def fail_extraction(_path):
        raise OSError("fictional local failure")

    monkeypatch.setattr(VideoFrameExtractor, "extract_middle_frame", fail_extraction)
    try:
        assert await service._preprocess_video("missing.mp4", "template") == [{"text": None, "caption": None}]
    finally:
        service.database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("old_type", ["knowledge", "episode"])
@pytest.mark.parametrize("tokens_overlap", [True, False])
async def test_dedupe_preserves_memory_type_boundaries(tmp_path, old_type, tokens_overlap):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old, new = [store.memory_item_repo.create_item(
        memory_type=memory_type, summary=summary, embedding=[1.0, 0.0],
        happened_at=datetime(year, 1, 1, tzinfo=UTC), user_data=scope, speaker_id="entity:guest-a",
    ) for memory_type, summary, year in (
        (old_type, "Fictional garden project" if tokens_overlap else "Orchids flourish", 2020),
        ("knowledge", "Fictional garden project", 2021),
    )]
    state = {"items": [new], "store": store, "user": scope}
    try:
        await service._memorize_dedupe_merge(state, None)
        rows = store.memory_item_repo.list_items(scope, include_merged=True)
        assert rows[old.id].merged_into == (new.id if old_type == "knowledge" else None)
        assert set(store.memory_item_repo.list_items(scope)) == (
            {new.id} if old_type == "knowledge" else {old.id, new.id}
        )
        assert state["items"] == [new]
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("source_role", ["peer", None])
async def test_supersede_filters_speaker_before_top_k(tmp_path, source_role):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    outsiders = [store.memory_item_repo.create_item(
        memory_type="profile", summary="I grow roses", embedding=[1.0, 0.0],
        user_data=scope, source_role=role, speaker_id=speaker_id,
    ) for speaker_id, role in (
        ("entity:guest-b", source_role),
        ("entity:guest-a", "soul" if source_role is None else None),
    ) for _ in range(3)]
    old = store.memory_item_repo.create_item(
        memory_type="profile", summary="I grow roses in pots", embedding=[1.0, 0.5],
        user_data=scope, source_role=source_role, speaker_id="entity:guest-a",
    )
    entry = StructuredMemoryEntry("profile", "I grow orchids", [], source_role, 0.8, [0], None,
                                  replaces_previous_fact="I grow roses", speaker_id="entity:guest-a")

    class Client:
        async def embed(self, texts):
            return [[1.0, 0.0] for _ in texts]

    client = Client()
    service._llm_clients["embedding"] = client
    try:
        assert await service._find_supersede_targets(
            structured_entries=[entry], store=store, embed_client=client, user=scope,
        ) == {0: old.id}
        state = await service._memorize_categorize_items({
            "segment_plans": [{"resource_url": "memory://speaker-replacement", "entries": [entry]}],
            "modality": "conversation", "local_path": None, "store": store, "user": scope,
        }, {})
        new, = state["items"]
        edges = store.triple_repo.get_edges_from(old.id, "evolved_into", where=scope)
        assert [edge.object_id for edge in edges] == [new.id]
        assert set(store.memory_item_repo.list_items(scope)) == {new.id, *(item.id for item in outsiders)}
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "edit", "delete", "merge", "supersede", "conflict", "citation"])
async def test_dedupe_prepared_pairs_reject_concurrent_changes(tmp_path, monkeypatch, change):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    def add(year):
        return store.memory_item_repo.create_item(
            memory_type="knowledge", summary="Fictional garden project", embedding=[1.0, 0.0],
            happened_at=datetime(year, 1, 1, tzinfo=UTC), user_data=scope, speaker_id="entity:guest-a",
        )
    old, anchor = add(2020), add(2021)
    state = {"items": [old, anchor], "relations": [SimpleNamespace(item_id=old.id)],
             "store": store, "user": scope}
    prepare = memorize_dedupe._prepare_dedupe_merges
    async def interleave(*args, **kwargs):
        pairs = await prepare(*args, **kwargs)
        assert len(pairs) == 1
        if change == "edit":
            with store._sessions.session() as session, session.begin():
                store.memory_item_repo.update_summary_with_history(
                    item_id=anchor.id, summary="A completely different fictional topic",
                    embedding=[0.0, 1.0], where=scope, session=session,
                )
        elif change == "delete":
            service.graph_delete_memories([anchor.id], where=scope)
        elif change in {"merge", "supersede"}:
            successor = add(2022)
            if change == "merge":
                store.memory_item_repo.update_item(item_id=anchor.id, merged_into=successor.id)
            else:
                store.triple_repo.add(Triple(subject_id=anchor.id, subject_kind="memory",
                    predicate="evolved_into", object_id=successor.id, object_kind="memory"), user_data=scope)
        elif change == "conflict":
            for item, name in ((old, "First"), (anchor, "Second")):
                category = store.memory_category_repo.get_or_create_category(
                    name=name, description=name, embedding=[1.0, 0.0], user_data=scope,
                )
                candidate = store.dossier_candidate_repo.add_candidate(
                    proposed_name="Garden", item_id=item.id, where=scope,
                )
                with service._sqlite_write_session(store) as session:
                    session.connection().exec_driver_sql(
                        "UPDATE dossier_candidates SET resolved_category_id = ? WHERE id = ?",
                        (category.id, candidate.id),
                    )
                    session.commit()
        elif change == "citation":
            category = store.memory_category_repo.get_or_create_category(
                name="Garden", description="Garden", embedding=[1.0, 0.0], user_data=scope,
            )
            store.memory_category_repo.update_category(
                category_id=category.id, summary=f"Garden [M{old.memory_ref}].",
            )
        return pairs
    monkeypatch.setattr(memorize_dedupe, "_prepare_dedupe_merges", interleave)
    await service._memorize_dedupe_merge(state, None)
    rows = store.memory_item_repo.list_items(scope, include_merged=True, include_superseded=True)
    assert rows[old.id].merged_into == (anchor.id if change is None else None)
    assert {item.id for item in state["items"]} == ({anchor.id} if change is None else {old.id, anchor.id})
    assert bool(state["relations"]) == (change is not None)
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cited", ["old", "new", "both", "other_scope"])
async def test_dedupe_keeps_cited_memories(tmp_path, cited):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old, new = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Fictional garden project", embedding=[1.0, 0.0],
        happened_at=datetime(year, 1, 1, tzinfo=UTC), user_data=scope, speaker_id="entity:guest-a",
    ) for year in (2020, 2021)]
    refs = [old.memory_ref, new.memory_ref] if cited == "both" else [new.memory_ref if cited == "new" else old.memory_ref]
    category = store.memory_category_repo.get_or_create_category(
        name="Garden", description="Garden", embedding=[1.0, 0.0],
        user_data={**scope, "soul_id": "OtherSoul"} if cited == "other_scope" else scope,
    )
    prose = "Garden " + " ".join(f"[M{ref}]" for ref in refs)
    store.memory_category_repo.update_category(category_id=category.id, summary=prose)
    state = {"items": [new], "relations": [], "store": store, "user": scope}
    await service._memorize_dedupe_merge(state, None)
    rows = store.memory_item_repo.list_items(scope, include_merged=True)
    assert rows[old.id].merged_into == (new.id if cited in {"new", "other_scope"} else None)
    assert rows[new.id].merged_into == (old.id if cited == "old" else None)
    assert store.memory_category_repo.list_categories()[category.id].summary == prose
    store.close()


@pytest.mark.asyncio
async def test_dedupe_response_retains_dossier_transferred_to_old_survivor(tmp_path):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old, new = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Fictional garden project", embedding=[1.0, 0.0],
        user_data=scope, speaker_id="entity:guest-a",
    ) for _ in range(2)]
    cited, touched = [store.memory_category_repo.get_or_create_category(
        name=name, description=name, embedding=[1.0, 0.0], user_data=scope,
    ) for name in ("Earlier garden", "New garden topic")]
    store.memory_category_repo.update_category(
        category_id=cited.id, summary=f"Garden [M{old.memory_ref}].",
    )
    store.category_item_repo.link_item_category(old.id, cited.id, scope)
    relation = store.category_item_repo.link_item_category(new.id, touched.id, scope)
    state = {"items": [new], "relations": [relation], "category_ids": [touched.id],
             "store": store, "user": scope}
    try:
        await service._memorize_dedupe_merge(state, None)
        await service._memorize_persist_and_index(state, None)
        response = service._memorize_build_response(state, None)["response"]
        assert response["items"] == response["relations"] == []
        assert [category["id"] for category in response["categories"]] == [touched.id]
        assert {(rel.item_id, rel.category_id) for rel in store.category_item_repo.list_relations(scope)} == {
            (old.id, cited.id), (old.id, touched.id),
        }
        assert store.memory_item_repo.list_items(scope).keys() == {old.id}
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["candidate", "citation"])
async def test_dedupe_chain_rechecks_candidates_after_preceding_merge(tmp_path, monkeypatch, change):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    ids = count(1)
    with monkeypatch.context() as fixed_ids:
        fixed_ids.setattr("memu.database.sqlite.models.secrets.token_hex", lambda *_: f"{next(ids):08x}")
        items = [store.memory_item_repo.create_item(
            memory_type="knowledge", summary="Fictional garden project", embedding=[1.0, 0.0],
            happened_at=datetime(year, 1, 1, tzinfo=UTC), user_data=scope, speaker_id="entity:guest-a",
        ) for year in (2020, 2021, 2022)]
    assignments = zip(items, ["First", None, "Second"], strict=True) if change == "candidate" else []
    for item, name in assignments:
        candidate = store.dossier_candidate_repo.add_candidate(proposed_name="Garden", item_id=item.id, where=scope)
        if name:
            category = store.memory_category_repo.get_or_create_category(
                name=name, description=name, embedding=[1.0, 0.0], user_data=scope,
            )
            with service._sqlite_write_session(store) as session:
                session.connection().exec_driver_sql(
                    "UPDATE dossier_candidates SET resolved_category_id = ? WHERE id = ?", (category.id, candidate.id))
                session.commit()
    completed = []
    if change == "citation":
        prepare = memorize_dedupe._prepare_dedupe_merges
        async def interleave(*args, **kwargs):
            pairs = await prepare(*args, **kwargs)
            assert [(loser, winner) for loser, winner, *_ in pairs] == [
                (items[0].id, items[1].id), (items[1].id, items[2].id),
            ]
            category = store.memory_category_repo.get_or_create_category(
                name="Garden", description="Garden", embedding=[1.0, 0.0], user_data=scope,
            )
            store.memory_category_repo.update_category(
                category_id=category.id, summary=f"Garden [M{items[1].memory_ref}].",
            )
            return pairs
        monkeypatch.setattr(memorize_dedupe, "_prepare_dedupe_merges", interleave)
    state = {"items": items[:2], "relations": [], "store": store, "user": scope,
             "on_dedupe_complete": lambda _session: completed.append(True)}
    await service._memorize_dedupe_merge(state, None)
    rows = store.memory_item_repo.list_items(scope, include_merged=True)
    assert rows[items[0].id].merged_into == items[1].id
    assert rows[items[1].id].merged_into is None
    assert [item.id for item in state["items"]] == [items[1].id]
    assert completed == [True]
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["merge", "rollback", "disabled", "empty", "no_hook"])
@pytest.mark.parametrize("identity", ["entity:guest-a", None, "", "   "])
async def test_dedupe_phase_and_merges_share_transaction(tmp_path, monkeypatch, mode, identity):
    service = _service(tmp_path)
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    items = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Fictional garden project", embedding=[1.0, 0.0], user_data=scope,
        speaker_id=identity,
    ) for _ in range(2)]
    with service._sqlite_write_session(store) as session:
        session.connection().exec_driver_sql("CREATE TABLE test_phase (phase TEXT)")
        session.connection().exec_driver_sql("INSERT INTO test_phase VALUES ('dedupe')")
        session.commit()
    def complete(session):
        session.connection().exec_driver_sql("UPDATE test_phase SET phase = 'review'")
        if mode == "rollback":
            raise RuntimeError("phase write failed")
    service.memorize_config.semantic_dedupe_enabled = mode != "disabled"
    state = {"store": store, "user": scope, "items": [] if mode in {"empty", "no_hook"} else [items[1]],
             "relations": [], "on_dedupe_complete": None if mode == "no_hook" else complete}
    if mode == "no_hook":
        with monkeypatch.context() as no_transaction:
            no_transaction.setattr(memorize_persistence, "_sqlite_write_session",
                lambda *_: pytest.fail("No pairs or phase hook should open no write transaction"))
            await service._memorize_dedupe_merge(state, None)
    elif mode == "rollback":
        with pytest.raises(RuntimeError, match="phase write failed"):
            await service._memorize_dedupe_merge(state, None)
    else:
        await service._memorize_dedupe_merge(state, None)
    rows = store.memory_item_repo.list_items(scope, include_merged=True)
    assert sum(bool(row.merged_into) for row in rows.values()) == (
        1 if mode == "merge" and identity == "entity:guest-a" else 0)
    if identity != "entity:guest-a":
        assert set(store.memory_item_repo.list_items(scope)) == {item.id for item in items}
    with service._sqlite_write_session(store) as session:
        assert session.connection().exec_driver_sql("SELECT phase FROM test_phase").scalar_one() == (
            "dedupe" if mode in {"rollback", "no_hook"} else "review")
    store.close()


@pytest.mark.asyncio
async def test_supplied_image_caption_skips_preprocessor(tmp_path: Path) -> None:
    service = _service(tmp_path)

    async def fail(*_args, **_kwargs):
        raise AssertionError("image preprocessor must not run")

    service._split_into_episodes = fail
    state = {"supplied_caption": "A sitting-aware caption."}
    out = await service._memorize_split_episodes(state, None)
    assert out["episodes"] == [
        {"text": "A sitting-aware caption.", "caption": "A sitting-aware caption."}
    ]


@pytest.mark.asyncio
async def test_image_resource_uses_raw_bytes_and_preserves_path(tmp_path: Path) -> None:
    image = tmp_path / "image.png"
    image.write_bytes(b"pixels")
    captured = {}

    class Client:
        async def embed_media(self, data: bytes, mime_type: str) -> list[float]:
            captured["media"] = (data, mime_type)
            return [1.0, 0.0]

        async def embed(self, _texts):
            raise AssertionError("caption must not become the canonical Resource vector")

    class Repo:
        def create_resource(self, **kwargs):
            captured["resource"] = kwargs
            return kwargs

    await memorize_persistence._create_resource_with_caption(
        resource_url="mentra_media/test/image.png",
        modality="image",
        local_path=str(image),
        caption="A caption.",
        store=type("Store", (), {"resource_repo": Repo()})(),
        embed_client=Client(),
        select_embedding_client=lambda _context: Client(),
        user={"user_id": "u", "soul_id": "s"},
        segment_id=None,
        conversation_id="mentra:phone",
        memory_retrieve_history=None,
        memory_prior_context=None,
    )
    assert captured["media"] == (b"pixels", "image/png")
    assert captured["resource"]["local_path"] == str(image)
    assert captured["resource"]["embedding"] == [1.0, 0.0]


@pytest.mark.asyncio
async def test_image_resource_commits_before_extraction(tmp_path: Path) -> None:
    service = _service(tmp_path)
    image = tmp_path / "image.png"
    image.write_bytes(b"pixels")

    class Client:
        async def embed_media(self, _data: bytes, _mime_type: str) -> list[float]:
            return [1.0, 0.0]

    async def fail_workflow(*_args, **_kwargs):
        raise RuntimeError("fictional extraction failure")

    service._select_embedding_client = lambda _context: Client()
    service._run_workflow = fail_workflow
    scope = {"user_id": "u", "soul_id": "s"}

    with pytest.raises(RuntimeError, match="fictional extraction failure"):
        await service.memorize(
            resource_url="image.png",
            modality="image",
            user=scope,
            caption="A caption.",
        )

    resources = service.database.resource_repo.list_resources(scope)
    assert [(row.url, row.caption) for row in resources.values()] == [
        ("image.png", "A caption.")
    ]


@pytest.mark.asyncio
async def test_image_saved_chat_date_survives_failed_and_completed_retry(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.memorize_config.memory_types = ["knowledge"]
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    image = tmp_path / "mentra_media/test/image.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"pixels")
    caption = "A fictional village festival photographed in 1984."
    timestamp = "2026-06-17T14:23:45+00:00"
    expected = parse_happened_at(timestamp)
    assert expected is not None
    saved_day = expected.date().isoformat()
    prompts = []
    media_calls = []
    days = iter(["1984-06-17", saved_day])

    class Client:
        chat_model = "test-model"

        async def chat(self, prompt: str, **_kwargs) -> str:
            prompts.append(prompt)
            return (
                "<item><memory><source_role>environment</source_role>"
                f"<content>{caption}</content><day>{next(days)}</day>"
                "</memory></item>"
            )

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        async def embed_media(self, data: bytes, mime_type: str) -> list[float]:
            media_calls.append((data, mime_type))
            return [0.0, 1.0]

    client = Client()
    service._llm_clients.update(default=client, embedding=client)
    kwargs = dict(
        resource_url="mentra_media/test/image.png", modality="image", user=scope,
        local_path=str(image), caption=caption, source_timestamp=timestamp,
    )
    store = service.database
    try:
        with pytest.raises(ValueError, match="memory day must match a source day"):
            await service.memorize(**kwargs)
        resource, = store.resource_repo.list_resources(scope).values()
        assert resource.caption == caption
        assert resource.embedding == [0.0, 1.0]
        assert store.memory_item_repo.list_items(scope) == {}

        result = await service.memorize(**kwargs)
        item, = store.memory_item_repo.list_items(scope).values()
        assert result["resource"]["id"] == resource.id
        assert [row["id"] for row in result["items"]] == [item.id]
        assert item.resource_id == resource.id
        assert parse_happened_at(item.happened_at) == expected
        assert item.source_message_ids == []
        assert item.summary == caption

        repeated = await service.memorize(**kwargs)
        assert repeated["resource"]["id"] == resource.id
        assert [row["id"] for row in repeated["items"]] == [item.id]
        persisted, = store.memory_item_repo.list_items(scope).values()
        assert persisted.happened_at == item.happened_at
        assert parse_happened_at(persisted.happened_at) == expected
        assert persisted.source_message_ids == []
        saved_resource, = store.resource_repo.list_resources(scope).values()
        assert saved_resource.id == resource.id
        assert saved_resource.caption == caption
        assert saved_resource.embedding == [0.0, 1.0]
        assert media_calls == [(b"pixels", "image/png")]
        assert len(prompts) == 2
        assert all(f"--- {saved_day} ---" in prompt and caption in prompt for prompt in prompts)
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamp", ["", "not a timestamp", "2026-02-30T12:00:00"])
async def test_image_invalid_explicit_timestamp_fails_before_provider_work(tmp_path: Path, timestamp: str) -> None:
    service = _service(tmp_path)
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}

    class FailClient:
        async def embed_media(self, *_args):
            raise AssertionError("invalid timestamp must fail before media embedding")

        async def chat(self, *_args, **_kwargs):
            raise AssertionError("invalid timestamp must fail before extraction")

    client = FailClient()
    service._llm_clients.update(default=client, embedding=client)
    try:
        with pytest.raises(ValueError, match="image source_timestamp is invalid"):
            await service.memorize(
                resource_url="mentra_media/test/image.png", modality="image", user=scope,
                local_path=str(tmp_path / "image.png"), caption="A fictional photo.",
                source_timestamp=timestamp,
            )
        assert service.database.resource_repo.list_resources(scope) == {}
        assert service.database.memory_item_repo.list_items(scope) == {}
    finally:
        service.database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retired", [None, "merged", "superseded", "mixed"])
@pytest.mark.parametrize("resume_filing", [False, True])
async def test_completed_image_resource_retry_creates_no_second_item(tmp_path: Path, retired, resume_filing) -> None:
    service = _service(tmp_path)
    service.memorize_config.enforce_input_budget = True
    scope = {"user_id": "u", "soul_id": "s"}
    store = service.database
    resource = store.resource_repo.create_resource(
        url="mentra_media/test/image.png",
        modality="image",
        local_path=str(tmp_path / "image.png"),
        caption="A caption.",
        embedding=[1.0, 0.0],
        user_data=scope,
    )
    item = store.memory_item_repo.create_item(
        resource_id=resource.id,
        memory_type="episode",
        summary="A caption.",
        embedding=[1.0, 0.0],
        user_data=scope,
    )

    if retired:
        successor = store.memory_item_repo.create_item(
            memory_type="episode", summary="Surviving memory.", embedding=[1.0, 0.0], user_data=scope,
            resource_id=resource.id if retired == "mixed" else None,
        )
        if retired in {"merged", "mixed"}:
            store.memory_item_repo.update_item(item_id=item.id, merged_into=successor.id)
        else:
            store.triple_repo.add(Triple(
                subject_id=item.id, subject_kind="memory", predicate="evolved_into",
                object_id=successor.id, object_kind="memory",
            ), user_data=scope)
    expected_ids = [successor.id] if retired == "mixed" else [] if retired else [item.id]

    class FailClient:
        async def embed(self, _texts):
            raise AssertionError("retry must not embed or extract")

    async def fail_workflow(*_args, **_kwargs):
        raise AssertionError("completed retry must stop before the workflow")

    service._run_workflow = fail_workflow
    postprocessing = []

    async def dedupe(state, _context):
        postprocessing.append("dedupe")
        assert item.id in {row.id for row in state["items"]}
        return state

    async def review(state, _context, **_kwargs):
        postprocessing.append("review")
        return state

    service._memorize_dedupe_merge = dedupe
    service._memorize_persist_and_index = review
    if resume_filing:
        with pytest.raises(ValueError, match="context_window_tokens is required"):
            await service.memorize(resource_url=resource.url, modality="image", user=scope,
                                   caption="A caption.", resume_image_filing=True)
        assert postprocessing == []
        service.llm_profiles.profiles["default"].context_window_tokens = 100_000
    public = await service.memorize(
        resource_url=resource.url,
        modality="image",
        user=scope,
        caption="A caption.",
        resume_image_filing=resume_filing,
    )
    assert postprocessing == (["dedupe", "review"] if resume_filing else [])
    assert [row["id"] for row in public["items"]] == expected_ids

    service._llm_clients["embedding"] = FailClient()
    state = await service._memorize_categorize_items({
        "segment_plans": [{"resource_url": resource.url, "text": "A caption.", "caption": "A caption.", "entries": []}],
        "modality": "image", "local_path": resource.local_path,
        "store": store, "user": scope, "conversation_id": "mentra:phone",
    }, {})
    assert state["resources"][0].id == resource.id
    assert [row.id for row in state["items"]] == expected_ids
    assert state["homeless_item_count"] == 0
    linked_scope = {**scope, "resource_id": resource.id}
    assert list(store.memory_item_repo.list_items(linked_scope)) == expected_ids
    assert set(store.memory_item_repo.list_items(
        linked_scope, include_merged=True, include_superseded=True,
    )) == ({item.id, successor.id} if retired == "mixed" else {item.id})

    with pytest.raises(ValueError, match="caption conflicts"):
        await service._memorize_categorize_items({
            "segment_plans": [{"resource_url": resource.url, "text": "Different.", "caption": "Different.", "entries": []}],
            "modality": "image", "local_path": resource.local_path,
            "store": store, "user": scope, "conversation_id": "mentra:phone",
        }, {})


@pytest.mark.asyncio
async def test_unlinked_image_resource_retry_reuses_resource(tmp_path: Path) -> None:
    service = _service(tmp_path)
    scope = {"user_id": "u", "soul_id": "s"}
    store = service.database
    resource = store.resource_repo.create_resource(
        url="mentra_media/test/image.png",
        modality="image",
        local_path=str(tmp_path / "image.png"),
        caption="A caption.",
        embedding=[1.0, 0.0],
        user_data=scope,
    )

    class FailClient:
        async def embed_media(self, *_args):
            raise AssertionError("retry must not embed the saved media again")

    service._llm_clients["embedding"] = FailClient()
    state = await service._memorize_categorize_items({
        "segment_plans": [{"resource_url": resource.url, "text": "A caption.", "caption": "A caption.", "entries": []}],
        "modality": "image", "local_path": resource.local_path,
        "store": store, "user": scope, "conversation_id": "mentra:phone",
    }, {})
    assert [row.id for row in state["resources"]] == [resource.id]
    assert list(store.resource_repo.list_resources(where=scope)) == [resource.id]
