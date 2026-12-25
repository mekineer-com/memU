from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from defusedxml import ElementTree
from pydantic import BaseModel

from memu.app.dossier import DossierRevisionStaleError
from memu.app.dossier_revision import (
    label_sections,
    parse_anchor_revisions,
    parse_dossier_revision_batch,
    render_memory_records,
    revision_status_items,
)
from memu.app.service import MemoryService
from memu.database.models import DossierCandidate, MemoryCategory, MemoryItem, Triple


class DossierScope(BaseModel):
    user_id: str | None = None
    soul_id: str | None = None


SCOPE = {"user_id": "test-user", "soul_id": "test-soul"}
OTHER_SCOPE = {"user_id": "other-user", "soul_id": "other-soul"}


class FakeEmbedClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.casefold()
            if "health" in lowered:
                vectors.append([1.0, 0.0])
            elif "work" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.5, 0.5])
        return vectors


class FakeChatClient:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str | None]] = []

    async def chat(self, prompt: str, system_prompt: str | None = None) -> str:
        self.calls.append((prompt, system_prompt))
        return self.response


def test_single_markdown_section_is_structured_dossier_prose() -> None:
    assert label_sections("## unlabeled") == ("S1\n## unlabeled", [("S1", "## unlabeled")])


def _service(
    tmp_path,
    name: str = "dossier.db",
    *,
    retrieve_config=None,
    user_name=None,
    **memorize_config,
) -> MemoryService:
    return MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": f"sqlite:///{tmp_path / name}"}},
        memorize_config=memorize_config,
        retrieve_config=retrieve_config,
        user_config={"model": DossierScope, "user_name": user_name},
    )


def _category(
    service: MemoryService,
    name: str,
    *,
    scope: dict[str, str] = SCOPE,
    kind: str = "topic",
    evidence: datetime | None = None,
    embedding: list[float] | None = None,
    summary: str | None = None,
):
    category = service.database.memory_category_repo.get_or_create_category(
        name=name,
        description=f"{name} description",
        embedding=embedding or [1.0, 0.0],
        user_data=scope,
        kind=kind,
        last_evidence_at=evidence,
    )
    if summary is not None:
        category = service.database.memory_category_repo.update_category(category_id=category.id, summary=summary)
    return category


def _seed_anchors(service: MemoryService) -> dict[str, MemoryCategory]:
    repo = service.database.memory_category_repo
    return {
        role: repo.get_or_create_category(
            name=name,
            description=f"A personal account of {name}.",
            embedding=[1.0, 0.0],
            user_data=SCOPE,
            kind="lore",
            lore_subtype="person",
            anchor_role=role,
        )
        for role, name in (("soul", SCOPE["soul_id"]), ("user", SCOPE["user_id"]))
    }


def test_cutover_readiness_accepts_empty_and_valid_scopes(tmp_path) -> None:
    service = _service(tmp_path)
    service.require_dossier_cutover_ready(SCOPE)

    anchors = _seed_anchors(service)
    category = _category(service, "Health")
    cleanup = _category(service, "Past project")
    item = service.database.memory_item_repo.create_item(
        memory_type="episode",
        summary="A steady routine",
        embedding=[1.0, 0.0],
        user_data=SCOPE,
    )
    obsolete = service.database.memory_item_repo.create_item(
        memory_type="episode", summary="Old project state", embedding=[1.0, 0.0], user_data=SCOPE
    )
    survivor = service.database.memory_item_repo.create_item(
        memory_type="episode", summary="Current project state", embedding=[1.0, 0.0], user_data=SCOPE
    )
    refs = {row.id: row.memory_ref for row in (item, obsolete, survivor)}
    service.database.memory_category_repo.update_category(
        category_id=category.id,
        summary=f"## Health\nA steady routine [M{refs[item.id]}].",
    )
    service.database.category_item_repo.link_item_category(item.id, category.id, SCOPE)
    service.database.category_item_repo.link_item_category(obsolete.id, cleanup.id, SCOPE)
    service.database.memory_item_repo.update_item(item_id=obsolete.id, merged_into=survivor.id)

    service.require_dossier_cutover_ready(SCOPE)
    assert set(anchors) == {"soul", "user"}
    assert category.approved_description is None
    service.database.close()
    _service(tmp_path).require_dossier_cutover_ready(SCOPE)


def test_cutover_readiness_rejects_unmigrated_refs_but_not_stale_citations(tmp_path) -> None:
    service = _service(tmp_path)
    item = service.database.memory_item_repo.create_item(
        memory_type="episode",
        summary="An unreferenced memory",
        embedding=[1.0, 0.0],
        user_data=SCOPE,
    )
    with service.database._sessions.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE memory_items SET memory_ref = NULL WHERE id = ?", (item.id,))
    with pytest.raises(ValueError, match=r"positive \[M#\]"):
        service.require_dossier_cutover_ready(SCOPE)

    service.database.memory_item_repo.backfill_memory_refs(SCOPE)
    _seed_anchors(service)
    category = _category(service, "Health", summary="## Health\nAn unlinked citation [M1].")
    service.database.memory_category_repo.approve_category_summary(category.id, SCOPE)
    service.require_dossier_cutover_ready(SCOPE)

    service.database.category_item_repo.link_item_category(item.id, category.id, SCOPE)
    service.require_dossier_cutover_ready(SCOPE)


@pytest.mark.asyncio
@pytest.mark.parametrize("user_name", [None, "TestDisplay"])
async def test_anchor_seeding_is_scoped_idempotent_and_immutable(tmp_path, user_name) -> None:
    service = _service(tmp_path, user_name=user_name)
    expected_name = SCOPE["user_id"] if user_name is None else user_name
    client = FakeEmbedClient()

    anchors = await service.ensure_dossier_anchors(SCOPE, embedding_client=client)
    again = await service.ensure_dossier_anchors(SCOPE, embedding_client=client)

    assert set(anchors) == {"soul", "user"}
    assert {role: row.id for role, row in anchors.items()} == {role: row.id for role, row in again.items()}
    assert client.calls == [[
        "test-soul: Identity, history, relationships, and lived experience of test-soul.",
        f"{expected_name}: Identity, history, relationships, and lived experience of {expected_name}.",
    ]]
    assert all(row.kind == "lore" and row.lore_subtype == "person" for row in anchors.values())
    assert anchors["user"].name == expected_name
    assert service.database.memory_category_repo.list_anchor_categories(SCOPE)["user"].id == anchors["user"].id

    other = await service.ensure_dossier_anchors(OTHER_SCOPE, embedding_client=client)
    assert {row.id for row in other.values()}.isdisjoint({row.id for row in anchors.values()})
    with pytest.raises(ValueError, match="cannot be renamed"):
        await service.prepare_dossier_update(anchors["soul"].id, SCOPE, name="renamed", embedding_client=client)
    with pytest.raises(ValueError, match="remain Lore"):
        await service.prepare_dossier_update(anchors["soul"].id, SCOPE, kind="topic")
    with pytest.raises(ValueError, match="must differ"):
        await service.ensure_dossier_anchors(
            {"user_id": "same", "soul_id": "SAME"}, embedding_client=client
        )


@pytest.mark.asyncio
async def test_display_names_share_owner_scope_without_rebinding_anchors(tmp_path) -> None:
    client = FakeEmbedClient()
    for soul_id, user_name in (("TestSoulA", "TestDisplayA"), ("TestSoulB", "TestDisplayB")):
        scope = {"soul_id": soul_id, "user_id": "TestOwnerID"}
        service = _service(tmp_path, user_name=user_name)
        anchors = await service.ensure_dossier_anchors(scope, embedding_client=client)
        item = service.database.memory_item_repo.create_item(
            memory_type="profile", summary="Enjoys fiction.", embedding=[1.0, 0.0], user_data=scope,
            source_role="user", speaker_id=scope["user_id"],
        )
        service.database.category_item_repo.link_item_category(item.id, anchors["user"].id, scope)
        service.require_dossier_cutover_ready(scope)
        assert {row.name for row in service.list_active_dossiers(scope)} == {soul_id, user_name}
        assert service.prepare_anchor_revision("user", scope, [item.id])["dossier"].name == user_name
        bundle = service.prepare_dossier_revision(anchors["user"].id, scope)
        assert bundle["dossier"].name == user_name
        assert item.speaker_id == scope["user_id"]
        assert "user_name" not in service.user_model.model_fields

        wrong = _service(tmp_path, user_name="WrongDisplay")
        with pytest.raises(ValueError, match="Invalid user dossier anchor"):
            await wrong.ensure_dossier_anchors(scope, embedding_client=client)
        for check in (
            lambda: wrong.require_dossier_cutover_ready(scope),
            lambda: wrong.list_active_dossiers(scope),
            lambda: wrong.prepare_anchor_revision("user", scope, [item.id]),
            lambda: wrong.prepare_dossier_revision(anchors["user"].id, scope),
        ):
            with pytest.raises(ValueError, match="Invalid user dossier anchor"):
                check()
        assert service.database.memory_category_repo.list_anchor_categories(scope)["user"].name == user_name
    assert len(client.calls) == 2

    collision = _service(tmp_path, name="collision.db", user_name="TEST-SOUL")
    with pytest.raises(ValueError, match="must differ"):
        await collision.ensure_dossier_anchors(SCOPE, embedding_client=client)
    assert collision.database.memory_category_repo.list_categories(SCOPE) == {}
    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_anchor_collision_and_corruption_fail_without_replacement(tmp_path) -> None:
    collision = _service(tmp_path, "collision.db")
    _category(collision, "test-soul", kind="lore")
    with pytest.raises(ValueError, match="title already exists"):
        await collision.ensure_dossier_anchors(SCOPE, embedding_client=FakeEmbedClient())
    assert collision.database.memory_category_repo.list_anchor_categories(SCOPE) == {}

    corrupt = _service(tmp_path, "corrupt.db")
    anchors = await corrupt.ensure_dossier_anchors(SCOPE, embedding_client=FakeEmbedClient())
    corrupt.database.memory_category_repo.update_category(category_id=anchors["soul"].id, name="wrong")
    with pytest.raises(ValueError, match="Invalid soul"):
        await corrupt.ensure_dossier_anchors(SCOPE, embedding_client=FakeEmbedClient())
    assert len(corrupt.database.memory_category_repo.list_anchor_categories(SCOPE)) == 2


@pytest.mark.asyncio
async def test_activity_quota_and_compact_index_are_deterministic(tmp_path) -> None:
    service = _service(tmp_path)
    anchors = await service.ensure_dossier_anchors(SCOPE, embedding_client=FakeEmbedClient())
    start = datetime(2026, 1, 1, tzinfo=UTC)
    oldest_ids: set[str] = set()
    newest_names: list[str] = []
    for kind in ("lore", "topic", "goal"):
        for index in range(31):
            category = _category(
                service,
                f"{kind}-{index:02d}",
                kind=kind,
                evidence=start + timedelta(days=index),
            )
            if index == 0:
                oldest_ids.add(category.id)
            if index == 30:
                newest_names.append(category.name)
    dormant = _category(service, "dormant", kind="topic")

    active = service.list_active_dossiers(SCOPE)
    active_ids = {category.id for category in active}
    assert len(active) == 92
    assert {row.id for row in anchors.values()} <= active_ids
    assert not oldest_ids & active_ids
    assert dormant.id not in active_ids
    assert dormant.id in {category.id for category in service.list_inactive_dossiers(SCOPE)}

    index_lines = service.build_dossier_index(SCOPE).splitlines()
    assert len(index_lines) == 20
    assert index_lines[:3] == [
        "- goal-30: goal-30 description",
        "- lore-30: lore-30 description",
        "- topic-30: topic-30 description",
    ]
    assert not any(row.name in "\n".join(index_lines) for row in anchors.values())
    assert set(newest_names) <= {line.split(":", 1)[0].removeprefix("- ") for line in index_lines}


@pytest.mark.asyncio
async def test_activity_quota_spills_unused_slots_by_deterministic_recency(tmp_path) -> None:
    service = _service(tmp_path, active_dossiers_per_kind=2)
    anchors = await service.ensure_dossier_anchors(SCOPE, embedding_client=FakeEmbedClient())
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for name, kind, days in (
        ("Lore newest", "lore", 5),
        ("Lore second", "lore", 4),
        ("alpha overflow", "lore", 3),
        ("zeta overflow", "lore", 3),
        ("Topic newest", "topic", 5),
        ("Topic second", "topic", 4),
        ("beta overflow", "topic", 3),
    ):
        _category(service, name, kind=kind, evidence=start + timedelta(days=days))
    dormant = _category(service, "dormant", kind="goal")

    active = service.list_active_dossiers(SCOPE)
    active_names = {category.name for category in active if category.anchor_role is None}

    assert len(active) == 8
    assert {row.id for row in anchors.values()} <= {category.id for category in active}
    assert active_names == {
        "Lore newest",
        "Lore second",
        "Topic newest",
        "Topic second",
        "alpha overflow",
        "beta overflow",
    }
    inactive_names = {category.name for category in service.list_inactive_dossiers(SCOPE)}
    assert inactive_names == {"zeta overflow", "dormant"}


@pytest.mark.asyncio
async def test_prepare_and_write_dossier_update_refreshes_identity_and_derived_index(tmp_path) -> None:
    service = _service(tmp_path, active_dossiers_per_kind=1)
    client = FakeEmbedClient()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    alpha = _category(service, "Alpha", kind="topic", evidence=start + timedelta(days=2))
    beta = _category(service, "Beta", kind="topic", evidence=start + timedelta(days=1))
    assert "Beta" in service.build_dossier_index(SCOPE)

    prepared = await service.prepare_dossier_update(
        alpha.id,
        SCOPE,
        name="Health",
        description="A current health dossier",
        summary="Plain user-edited prose.",
        kind="goal",
        last_evidence_at=start,
        embedding_client=client,
    )

    with service.database._sessions.session() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        updated, _before = service.write_dossier_update(alpha.id, SCOPE, prepared, session=session)
        session.commit()

    rendered = service.build_dossier_index(SCOPE)
    assert updated.embedding == [1.0, 0.0]
    assert updated.summary == "## unlabeled\nPlain user-edited prose."
    assert "- Beta: Beta description" in rendered
    assert "- Health: A current health dossier" in rendered
    assert "Alpha" not in rendered
    assert client.calls == [["Health: A current health dossier"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["!!!", " beta ", "BETA", "work_topics"])
async def test_invalid_dossier_rename_fails_before_embedding(tmp_path, name):
    service = _service(tmp_path)
    current = _category(service, "Alpha", kind="topic")
    _category(service, "Beta", kind="topic")
    _category(service, "Work Topics", kind="lore")
    client = FakeEmbedClient()
    with pytest.raises(ValueError, match="letters or digits|Duplicate normalized"):
        await service.prepare_dossier_update(current.id, SCOPE, name=name, embedding_client=client)
    assert client.calls == []
    assert service.database.memory_category_repo.list_categories(SCOPE)[current.id].name == "Alpha"


@pytest.mark.asyncio
async def test_dossier_rename_rechecks_collisions_in_write_transaction(tmp_path):
    service = _service(tmp_path)
    current = _category(service, "!!!", kind="topic")
    prepared = await service.prepare_dossier_update(current.id, SCOPE, name="Health", embedding_client=FakeEmbedClient())
    collision = _category(service, "HEALTH", kind="goal")
    with service.database._sessions.session() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        with pytest.raises(ValueError, match="Duplicate normalized"):
            service.write_dossier_update(current.id, SCOPE, prepared, session=session)
        session.rollback()
    service.database.memory_category_repo.update_category(category_id=collision.id, name="Other", where=SCOPE)
    with service.database._sessions.session() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        updated, _ = service.write_dossier_update(current.id, SCOPE, prepared, session=session)
        session.commit()
    assert updated.name == "Health"


@pytest.mark.asyncio
async def test_identity_and_content_search_boundaries_and_cache(tmp_path) -> None:
    service = _service(tmp_path)
    client = FakeEmbedClient()
    now = datetime(2026, 1, 1, tzinfo=UTC)
    health = _category(
        service,
        "Health",
        evidence=now,
        embedding=[1.0, 0.0],
        summary="Health facts",
    )
    work = _category(
        service,
        "Work",
        evidence=now,
        embedding=[0.0, 1.0],
        summary="Work facts",
    )
    dormant = _category(service, "Dormant", embedding=[0.8, 0.2], summary="Inactive private prose")

    identity = await service.search_dossiers(
        [1.0, 0.0], where=SCOPE, view="identity", activity="active", limit=1, min_score=0.5
    )
    assert [(row.id, score) for row, score in identity][0][0] == health.id
    all_hits = await service.search_dossiers(
        [1.0, 0.0], where=SCOPE, view="identity", activity="all", limit=3, min_score=-1.0
    )
    assert {row.id for row, _score in all_hits} == {health.id, work.id, dormant.id}
    assert all(row.summary is None for row, _score in all_hits)
    assert service.database.memory_category_repo.list_categories(SCOPE)[dormant.id].summary == "Inactive private prose"

    first = await service.search_dossiers(
        [1.0, 0.0],
        where=SCOPE,
        view="content",
        activity="active",
        limit=2,
        min_score=-1.0,
        embedding_client=client,
    )
    second = await service.search_dossiers(
        [1.0, 0.0],
        where=SCOPE,
        view="content",
        activity="active",
        limit=2,
        min_score=-1.0,
        embedding_client=client,
    )
    assert [row.id for row, _score in first] == [row.id for row, _score in second]
    assert client.calls == [["Health: Health description\nHealth facts", "Work: Work description\nWork facts"]]

    service.database.memory_category_repo.update_category(category_id=work.id, summary="Health at work")
    await service.search_dossiers(
        [1.0, 0.0],
        where=SCOPE,
        view="content",
        activity="active",
        limit=2,
        min_score=-1.0,
        embedding_client=client,
    )
    assert client.calls[-1] == ["Work: Work description\nHealth at work"]
    with pytest.raises(ValueError, match="limited to active"):
        await service.search_dossiers(
            [1.0, 0.0],
            where=SCOPE,
            view="content",
            activity="inactive",
            limit=1,
            min_score=0.0,
            embedding_client=client,
        )


@pytest.mark.asyncio
async def test_identity_search_fails_loud_on_missing_or_mismatched_vectors(tmp_path) -> None:
    missing = _service(tmp_path, "missing.db")
    category = _category(missing, "Missing", evidence=datetime(2026, 1, 1, tzinfo=UTC))
    with missing.database._sessions.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE categories SET embedding = NULL WHERE id = ?", (category.id,))
    with pytest.raises(ValueError, match="missing its identity embedding"):
        await missing.search_dossiers(
            [1.0, 0.0], where=SCOPE, view="identity", activity="active", limit=1, min_score=0.0
        )

    mismatch = _service(tmp_path, "mismatch.db")
    _category(
        mismatch,
        "Mismatch",
        evidence=datetime(2026, 1, 1, tzinfo=UTC),
        embedding=[1.0, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="dimension mismatch"):
        await mismatch.search_dossiers(
            [1.0, 0.0], where=SCOPE, view="identity", activity="active", limit=1, min_score=0.0
        )


@pytest.mark.asyncio
async def test_sparse_memorize_context_reuses_bounded_category_sets(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path)
    client = FakeEmbedClient()
    anchors = await service.ensure_dossier_anchors(SCOPE, embedding_client=client)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    for index, name in enumerate(("Health", "Work", "Travel", "Art")):
        _category(
            service,
            name,
            evidence=now + timedelta(days=index),
            embedding=[1.0, 0.0] if index % 2 == 0 else [0.0, 1.0],
            summary=f"{name} complete active prose",
        )
    for index in range(12):
        _category(
            service,
            f"Dormant {index:02d}",
            embedding=[1.0, 0.0],
            summary=f"private inactive prose {index}",
        )

    expected_active = service.list_active_dossiers(SCOPE)
    active_calls = 0
    original_active = service.list_active_dossiers
    category_reads = 0
    original_categories = service.database.memory_category_repo.list_categories

    def traced_active(where):
        nonlocal active_calls
        active_calls += 1
        return original_active(where)

    def traced_categories(where=None):
        nonlocal category_reads
        category_reads += 1
        return original_categories(where)

    monkeypatch.setattr(service, "list_active_dossiers", traced_active)
    monkeypatch.setattr(service.database.memory_category_repo, "list_categories", traced_categories)
    monkeypatch.setattr(
        service,
        "list_inactive_dossiers",
        lambda _where: pytest.fail("selector must derive inactive rows from the preloaded category set"),
    )
    supplied_category_ids: list[set[str]] = []
    original_search = service.search_dossiers

    async def traced_search(query_embedding, **kwargs):
        supplied = kwargs.get("categories")
        assert supplied is not None
        supplied_category_ids.append({category.id for category in supplied})
        return await original_search(query_embedding, **kwargs)

    monkeypatch.setattr(service, "search_dossiers", traced_search)

    client.calls.clear()
    episodes = [
        {"title": "Health day", "summary": "A full health summary"},
        {"title": "Work day", "summary": "A full work summary"},
        {"title": "Mixed day", "summary": "A full mixed summary"},
    ]
    result = await service.select_memorize_dossier_context(
        episodes,
        SCOPE,
        narrative_self="  current self narrative  ",
        embedding_client=client,
    )

    anchor_ids = {row.id for row in anchors.values()}
    relevant = result["relevant_dossiers"]
    assert active_calls == 1
    assert category_reads == 2  # Existing anchor validation plus the selector's one full read.
    assert len(supplied_category_ids) == 9
    assert all(not anchor_ids & category_ids for category_ids in supplied_category_ids)
    assert len(relevant) <= 9
    assert len({row.id for row in relevant}) == len(relevant)
    assert not anchor_ids & {row.id for row in relevant}
    assert all(row.summary and "complete active prose" in row.summary for row in relevant)
    assert [row.id for row in result["anchor_dossiers"]] == [anchors["soul"].id, anchors["user"].id]
    assert result["narrative_self"] == "current self narrative"
    assert client.calls[0] == [
        "Health day: A full health summary",
        "Work day: A full work summary",
        "Mixed day: A full mixed summary",
    ]

    choice_lines = result["categories_str"].splitlines()
    filing_active = [row for row in expected_active if row.anchor_role is None]
    assert choice_lines[: len(filing_active)] == [f"- {row.name}" for row in filing_active]
    assert len(choice_lines) == len(filing_active) + 10
    assert all(": Dormant " in line for line in choice_lines[len(filing_active) :])
    assert "private inactive prose" not in str(result)
    anchor_names = {row.name for row in anchors.values()}
    assert not anchor_names & {
        line.split(":", 1)[0].removeprefix("- ")
        for line in result["dossier_index"].splitlines()
    }
    assert len(result["dossier_index"].splitlines()) == 4

    single = await service.select_memorize_dossier_context(
        episodes[:1],
        SCOPE,
        narrative_self=None,
        embedding_client=client,
    )
    repeated = await service.select_memorize_dossier_context(
        episodes[:1],
        SCOPE,
        narrative_self=None,
        embedding_client=client,
    )
    assert single["narrative_self"] is None
    assert len(single["relevant_dossiers"]) <= 3
    assert [row.id for row in single["relevant_dossiers"]] == [
        row.id for row in repeated["relevant_dossiers"]
    ]


@pytest.mark.asyncio
async def test_sparse_memorize_context_validates_before_database_work(tmp_path) -> None:
    service = _service(tmp_path)
    client = FakeEmbedClient()
    invalid = (
        [],
        [{"title": "", "summary": "summary"}],
        [{"title": "title", "summary": ""}],
    )
    for episodes in invalid:
        with pytest.raises(ValueError):
            await service.select_memorize_dossier_context(
                episodes,
                SCOPE,
                narrative_self=None,
                embedding_client=client,
            )
    assert client.calls == []
    assert service.database.memory_category_repo.list_categories(SCOPE) == {}


@pytest.mark.asyncio
async def test_sparse_memorize_context_accepts_all_scaled_router_episodes(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path)
    await service.ensure_dossier_anchors(SCOPE, embedding_client=FakeEmbedClient())
    categories = [
        _category(
            service,
            f"Dossier {index}",
            evidence=datetime(2026, 1, index + 1, tzinfo=UTC),
            summary=f"Dossier {index} prose",
        )
        for index in range(10)
    ]

    class _IndexedEmbedClient:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        async def embed(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(list(texts))
            return [[float(index), 1.0] for index, _text in enumerate(texts)]

    async def ranked_for_episode(query_embedding, **kwargs):
        if kwargs["activity"] == "inactive":
            return []
        category = categories[int(query_embedding[0])]
        assert category in kwargs["categories"]
        return [(category, 1.0)]

    client = _IndexedEmbedClient()
    monkeypatch.setattr(service, "search_dossiers", ranked_for_episode)
    episodes = [
        {"title": f"Story {index}", "summary": f"Complete summary {index}"}
        for index in range(10)
    ]

    result = await service.select_memorize_dossier_context(
        episodes,
        SCOPE,
        narrative_self=None,
        embedding_client=client,
    )

    assert client.calls[-1] == [
        f"Story {index}: Complete summary {index}" for index in range(10)
    ]
    assert result["relevant_dossiers"] == categories
    assert result["narrative_self"] is None


def test_memory_refs_are_strict_scoped_and_resolve_merged_rows(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    first = store.memory_item_repo.create_item(
        memory_type="episode", summary="first", embedding=[1.0, 0.0], user_data=SCOPE
    )
    merged = store.memory_item_repo.create_item(
        memory_type="episode", summary="merged", embedding=[1.0, 0.0], user_data=SCOPE
    )
    other = store.memory_item_repo.create_item(
        memory_type="episode", summary="other", embedding=[1.0, 0.0], user_data=OTHER_SCOPE
    )
    refs = store.memory_item_repo.backfill_memory_refs(SCOPE)
    other_refs = store.memory_item_repo.backfill_memory_refs(OTHER_SCOPE)
    with store._sessions.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE memory_items SET merged_into = ? WHERE id = ?", (first.id, merged.id))

    merged_ref = refs[merged.id]
    assert service.format_memory_ref(merged_ref) == f"[M{merged_ref}]"
    assert service.parse_memory_ref(f"[M{merged_ref}]") == merged_ref
    assert service.resolve_memory_ref(f"[M{merged_ref}]", SCOPE).id == merged.id
    assert service.resolve_memory_ref(other_refs[other.id], OTHER_SCOPE).id == other.id
    with pytest.raises(KeyError):
        service.resolve_memory_ref(merged_ref, OTHER_SCOPE)
    for invalid in ("[m1]", "[M0]", "M1", " [M1]", "[M1] ", "[M12x [M4]", "[M1][M2]"):
        with pytest.raises(ValueError):
            service.parse_memory_ref(invalid)
    with pytest.raises(ValueError):
        service.format_memory_ref(0)


def test_relation_caller_session_rollback_preserves_sql(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    category = _category(service, "Health")
    item = store.memory_item_repo.create_item(
        memory_type="episode", summary="health", embedding=[1.0, 0.0], user_data=SCOPE
    )
    relation = store.category_item_repo.link_item_category(item.id, category.id, SCOPE)
    assert [row.id for row in store.category_item_repo.list_relations(SCOPE)] == [relation.id]
    assert not store.category_item_repo.unlink_item_category(
        item.id,
        category.id,
        OTHER_SCOPE,
    )

    with store._sessions.session() as session:
        assert len(store.category_item_repo.list_relations(SCOPE, session=session)) == 1

    assert len(store.category_item_repo.list_relations(SCOPE)) == 1

    rolled_back = store.memory_item_repo.create_item(
        memory_type="episode", summary="rolled back", embedding=[1.0, 0.0], user_data=SCOPE
    )
    with store._sessions.session() as session:
        store.category_item_repo.link_item_category(
            rolled_back.id, category.id, SCOPE, session=session
        )
        session.rollback()
    assert store.category_item_repo.list_relations({"item_id": rolled_back.id}) == []


def test_dossier_repository_writes_share_caller_transaction(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    category = _category(service, "Health")
    item = store.memory_item_repo.create_item(
        memory_type="episode", summary="health", embedding=[1.0, 0.0], user_data=SCOPE
    )
    store.memory_item_repo.backfill_memory_refs(SCOPE)
    store.category_item_repo.link_item_category(item.id, category.id, SCOPE)
    before = store.memory_category_repo.list_categories(SCOPE)[category.id]

    with pytest.raises(KeyError):
        store.memory_category_repo.update_category(
            category_id=category.id,
            description="wrong scope",
            where=OTHER_SCOPE,
        )

    with store._sessions.session() as session:
        changed = store.memory_category_repo.update_category(
            category_id=category.id,
            description="changed",
            where=SCOPE,
            session=session,
        )
        store.memory_item_repo.approve_item(item.id, SCOPE, session=session)
        store.category_item_repo.unlink_item_category(
            item.id, category.id, SCOPE, session=session
        )
        assert changed.description == "changed"
        assert store.memory_category_repo.list_categories(SCOPE, session=session)[category.id] == changed
        session.rollback()

    restored = store.memory_category_repo.list_categories(SCOPE)[category.id]
    restored_item = store.memory_item_repo.list_items_by_ids({item.id}, SCOPE)[item.id]
    assert restored == before
    assert restored_item.approved_at is None
    assert store.category_item_repo.list_relations({"item_id": item.id}) != []


def _mark_reviewed(store, category_id, item_ids, reviewed_at, scope=SCOPE):
    with store._sessions.session() as session:
        store.category_item_repo.mark_reviewed(
            category_id, set(item_ids), scope, reviewed_at=reviewed_at, session=session,
        )
        session.commit()


def test_due_dossiers_cover_first_revision_and_membership_review(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    due = _category(service, "Due")
    clean = _category(service, "Clean")
    excluded = _category(service, "Excluded")
    anchor = _seed_anchors(service)["soul"]
    due_item = store.memory_item_repo.create_item(
        memory_type="episode", summary="due", embedding=[1.0, 0.0], user_data=SCOPE,
        segment_id="selected",
    )
    clean_item = store.memory_item_repo.create_item(
        memory_type="episode", summary="clean", embedding=[1.0, 0.0], user_data=SCOPE
    )
    anchor_item = store.memory_item_repo.create_item(
        memory_type="episode", summary="anchor", embedding=[1.0, 0.0], user_data=SCOPE
    )
    excluded_item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="excluded",
        embedding=[1.0, 0.0],
        user_data=SCOPE,
        segment_id="later",
    )
    store.category_item_repo.link_item_category(due_item.id, due.id, SCOPE)
    clean_relation = store.category_item_repo.link_item_category(clean_item.id, clean.id, SCOPE)
    store.category_item_repo.link_item_category(anchor_item.id, anchor.id, SCOPE)
    store.category_item_repo.link_item_category(excluded_item.id, excluded.id, SCOPE)
    revised_at = clean_relation.created_at + timedelta(seconds=1)
    store.memory_category_repo.update_category(
        category_id=clean.id, last_revised_at=revised_at
    )
    _mark_reviewed(store, clean.id, [clean_item.id], revised_at, scope=OTHER_SCOPE)
    assert clean.id in {category.id for category in service.list_due_dossiers(SCOPE)}
    _mark_reviewed(store, clean.id, [clean_item.id], revised_at)
    assert store.category_item_repo.link_item_category(clean_item.id, clean.id, SCOPE).reviewed_at == revised_at.replace(tzinfo=None)

    assert {category.id for category in service.list_due_dossiers(SCOPE)} == {due.id, excluded.id}
    assert [
        category.id
        for category in service.list_due_dossiers(SCOPE, segment_ids=["selected"])
    ] == [due.id]
    with pytest.raises(ValueError, match="not due for revision"):
        service.prepare_dossier_revision(clean.id, SCOPE)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["active", "inactive", "successor", "successor-chain", "successor-merged", "successor-merge-predecessor", "successor-cited", "successor-cited-unlinked"])
async def test_ordinary_revision_leaves_import_pending_members_unreviewed(tmp_path, monkeypatch, case) -> None:
    successor = case.startswith("successor")
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0 if successor else 1}})
    store = service.database
    _seed_anchors(service)
    category = _category(service, "Shared evidence")
    items = [
        store.memory_item_repo.create_item(
            memory_type="episode", summary=text, embedding=[1.0, 0.0],
            user_data=SCOPE, segment_id=segment_id,
        ) for text, segment_id in (
            ("current", "ordinary"), ("historical", "import-pending"),
            ("historical candidate", "ordinary" if case == "successor-merge-predecessor" else "import-pending"),
            ("unsegmented", None),
        )
    ]
    current, historical, candidate, unsegmented = items
    for item in ((current, unsegmented) if case == "active" or successor else (current, historical, unsegmented)):
        store.category_item_repo.link_item_category(item.id, category.id, SCOPE)
    store.memory_item_repo.backfill_memory_refs(SCOPE)
    historical = store.memory_item_repo.list_items_by_ids({historical.id}, SCOPE)[historical.id]
    inactive = None
    if case == "inactive":
        inactive = historical
    elif successor:
        inactive = store.memory_item_repo.create_item(
            memory_type="episode", summary="Earlier ordinary evidence", embedding=[1.0, 0.0],
            user_data=SCOPE, segment_id="ordinary",
        )
        if case != "successor-cited-unlinked":
            store.category_item_repo.link_item_category(inactive.id, category.id, SCOPE)
    if inactive is not None:
        replacement = candidate
        if case == "successor-chain":
            replacement = store.memory_item_repo.create_item(
                memory_type="episode", summary="Intermediate ordinary evidence", embedding=[1.0, 0.0],
                user_data=SCOPE, segment_id="ordinary",
            )
            store.triple_repo.add(Triple(
                subject_id=replacement.id, subject_kind="memory", predicate="superseded_by",
                object_id=candidate.id, object_kind="memory", source_memory_id=candidate.id,
            ), user_data=SCOPE)
        store.triple_repo.add(Triple(
            subject_id=inactive.id, subject_kind="memory", predicate="superseded_by",
            object_id=replacement.id, object_kind="memory", source_memory_id=replacement.id,
        ), user_data=SCOPE)
        if case in {"successor-merged", "successor-merge-predecessor"}:
            candidate = store.memory_item_repo.create_item(
                memory_type="episode", summary="Surviving ordinary evidence", embedding=[1.0, 0.0],
                user_data=SCOPE, segment_id="import-pending" if case == "successor-merge-predecessor" else "ordinary",
            )
            store.memory_item_repo.update_item(item_id=replacement.id, merged_into=candidate.id)
    prose = (f"## Current\nA retained reference [M{historical.memory_ref}]."
             if case == "active" else
             f"## Current\nEarlier evidence [M{inactive.memory_ref}]." if case.startswith("successor-cited") else
             "## Current\nA steady account.")
    store.memory_category_repo.update_category(category_id=category.id, summary=prose)
    assert service.list_due_dossiers(SCOPE, excluded_segment_ids=["import-pending"])[0].id == category.id
    bundle = service.prepare_dossier_revision(category.id, SCOPE, excluded_segment_ids=["import-pending"])
    expected_pending = {current.id, unsegmented.id}
    assert {item.id for item in bundle["pending_items"]} == expected_pending
    assert candidate.id not in {item.id for item in bundle["candidate_items"]}
    assert set(bundle["linked_inactive_item_ids"]) == (
        {inactive.id} if inactive is not None and case != "successor-cited-unlinked" else set()
    )
    cleanup_ids = []
    assert {item.id for item in bundle["cleanup_items"]} == set(cleanup_ids)
    if case.startswith("successor-cited"):
        assert inactive.id in {item.id for item in revision_status_items(bundle)["cited"]}
    decisions = "".join(
        f'<decision ref="[M{item.memory_ref}]" action="add" />'
        for item in bundle["pending_items"] if item.id not in cleanup_ids
    )
    response = (
        f'<dossier_revisions><dossier_revision dossier_id="{category.id}">'
        f'<description>{category.description}</description>'
        '<prose_action>keep</prose_action><prose_patches></prose_patches>'
        f'<decisions>{decisions}</decisions></dossier_revision></dossier_revisions>'
    )
    [decision] = parse_dossier_revision_batch(response, [bundle])
    assert set(decision["cleanup_item_ids"]) == set(cleanup_ids)
    if case == "active":
        assert historical.id in decision["add_item_ids"]
    monkeypatch.setattr("memu.app.dossier.append_category_summary_journal", lambda **_kw: None)
    if case == "successor-cited-unlinked":
        invalid = {**decision, "resulting_prose": "## Current\nA steady account.", "cited_item_ids": []}
        with pytest.raises(ValueError, match="inactive or wrong-scope"):
            await service.apply_dossier_revision(bundle, invalid, SCOPE, embedding_client=FakeEmbedClient())
    await service.apply_dossier_revision(bundle, decision, SCOPE, embedding_client=FakeEmbedClient())
    relations = {row.item_id: row for row in store.category_item_repo.list_relations(SCOPE)}
    assert relations[current.id].reviewed_at is not None
    assert relations[unsegmented.id].reviewed_at is not None
    if not successor:
        assert relations[historical.id].reviewed_at is None
    else:
        assert inactive.id in relations and candidate.id not in relations
        if case == "successor-cited-unlinked":
            assert relations[inactive.id].reviewed_at is None
    assert service.list_due_dossiers(SCOPE, excluded_segment_ids=["import-pending"]) == []
    assert service.list_due_dossiers(SCOPE, segment_ids=["import-pending"])[0].id == category.id
    if successor:
        imported = service.prepare_dossier_revision(category.id, SCOPE, segment_ids=["import-pending"])
        assert {item.id for item in imported["candidate_items"]} == {candidate.id}
        assert inactive.id in {item.id for item in imported["cleanup_items"]}
        await service.apply_dossier_revision(imported, {
            "dossier_id": category.id, "description": category.description,
            "resulting_prose": f"## Current\nUpdated account [M{candidate.memory_ref}].",
            "add_item_ids": [candidate.id], "remove_item_ids": [],
            "cleanup_item_ids": [inactive.id], "cited_item_ids": [candidate.id],
        }, SCOPE, embedding_client=FakeEmbedClient())
        final = store.category_item_repo.list_relations({**SCOPE, "category_id": category.id})
        assert candidate.id in {row.item_id for row in final}
        assert inactive.id not in {row.item_id for row in final}
        assert next(row for row in final if row.item_id == candidate.id).reviewed_at is not None
        assert service.list_due_dossiers(SCOPE, segment_ids=["import-pending"]) == []


@pytest.mark.asyncio
async def test_reviewed_membership_does_not_hide_later_evidence(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 1}})
    store = service.database
    _seed_anchors(service)
    category = _category(service, "Two spans")
    first, later = [
        store.memory_item_repo.create_item(
            memory_type="episode", summary=segment, embedding=[1.0, 0.0],
            user_data=SCOPE, segment_id=segment,
        ) for segment in ("first", "later")
    ]
    first_link = store.category_item_repo.link_item_category(first.id, category.id, SCOPE)
    store.category_item_repo.link_item_category(later.id, category.id, SCOPE)
    future_candidate = store.memory_item_repo.create_item(
        memory_type="episode", summary="Later unlinked evidence", embedding=[1.0, 0.0],
        user_data=SCOPE, segment_id="later",
    )
    store.memory_item_repo.backfill_memory_refs(SCOPE)
    bundle = service.prepare_dossier_revision(
        category.id, SCOPE, segment_ids=["first"], excluded_segment_ids=["later"],
    )
    assert [item.id for item in bundle["pending_items"]] == [first.id]
    assert future_candidate.id not in {item.id for item in bundle["candidate_items"]}
    assert later.id not in {token[0] for token in bundle["shown_item_tokens"]}
    monkeypatch.setattr("memu.app.dossier.append_category_summary_journal", lambda **_kw: None)
    revised = await service.apply_dossier_revision(bundle, {
        "dossier_id": category.id, "description": category.description,
        "resulting_prose": "## Current\nA steady account.", "add_item_ids": [],
        "remove_item_ids": [], "cleanup_item_ids": [], "cited_item_ids": [],
    }, SCOPE, embedding_client=FakeEmbedClient())
    completed = revised.last_revised_at
    assert service.list_due_dossiers(SCOPE, segment_ids=["first"]) == []
    assert [row.id for row in service.list_due_dossiers(SCOPE, segment_ids=["later"])] == [category.id]
    assert [item.id for item in service.prepare_dossier_revision(category.id, SCOPE)["pending_items"]] == [later.id]
    first_after = store.category_item_repo.list_relations({**SCOPE, "item_id": first.id})[0]
    assert first_after.updated_at == first_link.updated_at
    assert first_after.reviewed_at == completed
    assert store.category_item_repo.list_relations({**SCOPE, "item_id": later.id})[0].reviewed_at is None
    _mark_reviewed(store, category.id, [later.id], completed)
    assert service.list_due_dossiers(SCOPE) == []


def test_due_dossiers_include_linked_merge_and_supersession(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    merged_category = _category(service, "Merged")
    superseded_category = _category(service, "Superseded")
    merged_item = store.memory_item_repo.create_item(
        memory_type="episode", summary="merged", embedding=[1.0, 0.0], user_data=SCOPE
    )
    superseded_item = store.memory_item_repo.create_item(
        memory_type="episode", summary="superseded", embedding=[1.0, 0.0], user_data=SCOPE
    )
    survivor = store.memory_item_repo.create_item(
        memory_type="episode", summary="survivor", embedding=[1.0, 0.0], user_data=SCOPE
    )
    merged_rel = store.category_item_repo.link_item_category(
        merged_item.id, merged_category.id, SCOPE
    )
    superseded_rel = store.category_item_repo.link_item_category(
        superseded_item.id, superseded_category.id, SCOPE
    )
    revised_at = max(merged_rel.created_at, superseded_rel.created_at)
    for category in (merged_category, superseded_category):
        store.memory_category_repo.update_category(
            category_id=category.id,
            last_revised_at=revised_at,
        )
    _mark_reviewed(store, merged_category.id, [merged_item.id], revised_at)
    _mark_reviewed(store, superseded_category.id, [superseded_item.id], revised_at)
    assert service.list_due_dossiers(SCOPE) == []

    store.memory_item_repo.update_item(item_id=merged_item.id, merged_into=survivor.id)
    store.triple_repo.add(
        Triple(
            subject_id=superseded_item.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=survivor.id,
            object_kind="memory",
            source_memory_id=survivor.id,
        ),
        user_data=SCOPE,
    )

    assert {category.id for category in service.list_due_dossiers(SCOPE)} == {
        merged_category.id,
        superseded_category.id,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("lineage", ["correction", "merge", "mixed"])
async def test_deferred_citation_repair_includes_unsegmented_successors(tmp_path, monkeypatch, linked, lineage):
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    store = service.database
    _seed_anchors(service)
    category = _category(service, "Fictional account")
    old, new = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary=text, embedding=[1.0, 0.0], user_data=SCOPE,
        segment_id=segment,
    ) for text, segment in (("Earlier account", "old-chat"), ("Current account", None))]
    if linked:
        relation = store.category_item_repo.link_item_category(old.id, category.id, SCOPE)
        _mark_reviewed(store, category.id, [old.id], relation.updated_at + timedelta(microseconds=1))
    original_prose = f"## Account\nEarlier account [M{old.memory_ref}]."
    store.memory_category_repo.update_category(category_id=category.id, summary=original_prose)
    assert service.list_due_dossiers(SCOPE) == []
    target = new
    if lineage == "mixed":
        target = store.memory_item_repo.create_item(
            memory_type="knowledge", summary="Intermediate account", embedding=[1.0, 0.0], user_data=SCOPE,
        )
        store.memory_item_repo.update_item(item_id=target.id, merged_into=new.id)
    if lineage == "merge":
        store.memory_item_repo.update_item(item_id=old.id, merged_into=new.id)
    else:
        store.triple_repo.add(Triple(
            subject_id=old.id, subject_kind="memory", predicate="superseded_by",
            object_id=target.id, object_kind="memory", source_memory_id=target.id,
        ), user_data=SCOPE)
    assert [row.id for row in service.list_due_dossiers(
        SCOPE, segment_ids=["next-chat"], include_reviewed_changes=True,
    )] == [category.id]
    assert service.list_due_dossiers(SCOPE, segment_ids=["next-chat"]) == []
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    statuses = revision_status_items(bundle)
    assert bundle["memory_changes"] == (
        [] if lineage == "merge" else [(old.memory_ref, "superseded_by", new.memory_ref)]
    )
    assert old.id in {item.id for item in statuses["purged"]}
    assert new.id in {item.id for item in statuses["search"] + statuses["pending"]}
    keep = (
        f'<dossier_revisions><dossier_revision dossier_id="{category.id}">'
        f'<description>{category.description}</description><prose_action>keep</prose_action>'
        '<prose_patches/><decisions>'
        + "".join(f'<decision ref="[M{item.memory_ref}]" action="add" />' for item in statuses["pending"])
        + '</decisions></dossier_revision></dossier_revisions>'
    )
    with pytest.raises(ValueError, match="purged memories"):
        parse_dossier_revision_batch(keep, [bundle])
    submitted = f"## Account\nCurrent account [M{new.memory_ref}]."
    response = (
        f'<dossier_revisions><dossier_revision dossier_id="{category.id}">'
        f'<description>{category.description}</description><prose_action>patch</prose_action>'
        f'<prose_patches><section ref="S1" action="replace"><body>{submitted}</body>'
        '</section></prose_patches><decisions>'
        f'<decision ref="[M{new.memory_ref}]" action="add" />'
        '</decisions></dossier_revision></dossier_revisions>'
    )
    [decision] = parse_dossier_revision_batch(response, [bundle])
    assert set(decision["cleanup_item_ids"]) <= set(bundle["linked_inactive_item_ids"])
    monkeypatch.setattr("memu.app.dossier.append_category_summary_journal", lambda **_kw: None)
    await service.apply_dossier_revision(bundle, decision, SCOPE, embedding_client=FakeEmbedClient())
    assert store.memory_category_repo.list_categories(SCOPE)[category.id].summary == submitted
    relations = store.category_item_repo.list_relations({**SCOPE, "category_id": category.id})
    assert [row.item_id for row in relations] == [new.id]
    assert relations[0].reviewed_at is not None
    assert service.list_due_dossiers(SCOPE) == []


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("replacement", ["merge", "correction"])
async def test_cited_change_survives_import_deferral_and_tracks_replacements(tmp_path, linked, replacement):
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    store = service.database
    _seed_anchors(service)
    old, later, other = [
        store.memory_item_repo.create_item(
            memory_type="profile", summary=text, embedding=[1.0, 0.0], user_data=SCOPE, segment_id=segment,
        ) for text, segment in (("Lived inland", "past"), ("Moved to the coast", "import"), ("Sails", "chat"))
    ]
    category = _category(service, "Home", summary=f"## Home\nInland [M{old.memory_ref}].")
    if linked:
        relation = store.category_item_repo.link_item_category(old.id, category.id, SCOPE)
        _mark_reviewed(store, category.id, [old.id], relation.updated_at)
    store.triple_repo.add(Triple(
        subject_id=old.id, subject_kind="memory", predicate="evolved_into",
        object_id=later.id, object_kind="memory", source_memory_id=later.id,
    ), user_data=SCOPE)
    assert service.list_due_dossiers(SCOPE, excluded_segment_ids=["import"]) == []
    assert service.list_due_dossiers(SCOPE, segment_ids=["unrelated"]) == []
    store.category_item_repo.link_item_category(other.id, category.id, SCOPE)
    ordinary = service.prepare_dossier_revision(category.id, SCOPE, excluded_segment_ids=["import"])
    assert ordinary["memory_changes"] == []
    assert later.id not in {row[0] for row in ordinary["shown_item_tokens"]}
    keep = (
        f'<dossier_revisions><dossier_revision dossier_id="{category.id}">'
        f'<description>{category.description}</description><prose_action>keep</prose_action>'
        '<decisions>{}</decisions></dossier_revision></dossier_revisions>'
    )
    [decision] = parse_dossier_revision_batch(
        keep.format(f'<decision ref="[M{other.memory_ref}]" action="add"/>'), [ordinary],
    )
    await service.apply_dossier_revision(ordinary, decision, SCOPE)
    assert service.list_due_dossiers(SCOPE, excluded_segment_ids=["import"]) == []
    assert [c.id for c in service.list_due_dossiers(SCOPE, segment_ids=["import"])] == [category.id]
    bundle = service.prepare_dossier_revision(category.id, SCOPE, segment_ids=["import"])
    assert bundle["memory_changes"] == [(old.memory_ref, "evolved_into", later.memory_ref)]
    statuses = revision_status_items(bundle)
    assert [item.summary for item in statuses["cited"]] == [old.summary]
    assert [item.summary for item in statuses["search"]] == [later.summary]
    assert not statuses["purged"]
    [decision] = parse_dossier_revision_batch(keep.format(""), [bundle])
    await service.apply_dossier_revision(bundle, decision, SCOPE)
    assert service.list_due_dossiers(SCOPE, segment_ids=["import"]) == []
    assert service.list_due_dossiers(SCOPE) == []

    final = store.memory_item_repo.create_item(
        memory_type="profile", summary="Moved to a port town", embedding=[1.0, 0.0], user_data=SCOPE,
    )
    if replacement == "merge":
        store.memory_item_repo.update_item(item_id=later.id, merged_into=final.id)
    else:
        store.triple_repo.add(Triple(
            subject_id=later.id, subject_kind="memory", predicate="superseded_by",
            object_id=final.id, object_kind="memory", source_memory_id=final.id,
        ), user_data=SCOPE)
    assert [c.id for c in service.list_due_dossiers(
        SCOPE, segment_ids=["next"], include_reviewed_changes=True,
    )] == [category.id]
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    assert bundle["memory_changes"] == [(old.memory_ref, "evolved_into", final.memory_ref)]
    assert [item.summary for item in revision_status_items(bundle)["search"]] == [final.summary]


def test_historical_atomic_link_stays_quiet_but_leads_to_new_developments(tmp_path):
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    _seed_anchors(service)
    store = service.database
    old, middle, later = [
        store.memory_item_repo.create_item(
            memory_type="profile", summary=name, embedding=[1.0, 0.0], user_data=SCOPE,
            happened_at=datetime(year, 1, 1),
        ) for name, year in (("Apprentice", 2020), ("Pilot", 2021), ("Instructor", 2025))
    ]
    category = _category(service, "Flight", summary=f"## Flight\nApprentice [M{old.memory_ref}]")
    relation = store.category_item_repo.link_item_category(old.id, category.id, SCOPE)
    _mark_reviewed(store, category.id, [old.id], relation.updated_at)
    with store._sessions.engine.begin() as con:
        con.exec_driver_sql("INSERT INTO atomic_reflection_spans VALUES (?, ?, ?)",
                            (SCOPE["user_id"], SCOPE["soul_id"], "2024-12-01"))
    service.graph_set_memory_link(
        action="add", relation="evolved_into", from_ref=old.memory_ref, to_ref=middle.memory_ref, where=SCOPE,
    )
    def updates():
        return service._append_dossier_updates(
            {"store": store, "where": SCOPE}, {category.id: category.summary}, {category.id: category},
        )
    assert not updates()
    assert not service.list_due_dossiers(SCOPE)
    store.triple_repo.add(Triple(
        subject_id=middle.id, subject_kind="memory", predicate="evolved_into",
        object_id=later.id, object_kind="memory", properties={"source": "compare"},
    ), user_data=SCOPE)
    assert set(updates()) == {old.id, middle.id, later.id}
    assert [row.id for row in service.list_due_dossiers(SCOPE)] == [category.id]


def test_dossier_changes_follow_scoped_progressions_from_merged_source(tmp_path):
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    store = service.database
    _seed_anchors(service)

    def memory(text, scope=SCOPE, kind="profile"):
        return store.memory_item_repo.create_item(
            memory_type=kind, summary=text, embedding=[1.0, 0.0], user_data=scope, segment_id=text,
        )

    first, alias, middle, last = map(memory, ["Apprentice", "Trainee", "Pilot", "Instructor"])
    category = _category(service, "Flying", summary=f"## Work\nApprentice [M{first.memory_ref}].")
    for old, new in [
        (alias, middle), (middle, last), (first, memory("Other", OTHER_SCOPE)),
        (first, memory("Self portrait", kind="narrative_self")),
    ]:
        store.triple_repo.add(Triple(
            subject_id=old.id, subject_kind="memory", predicate="evolved_into",
            object_id=new.id, object_kind="memory",
        ), user_data=SCOPE)
    assert service.list_due_dossiers(SCOPE) == []
    store.memory_item_repo.update_item(item_id=alias.id, merged_into=first.id)
    assert [row.id for row in service.list_due_dossiers(SCOPE, segment_ids=["Instructor"])] == [category.id]
    bundle = service.prepare_dossier_revision(category.id, SCOPE, segment_ids=["Instructor"])
    assert bundle["memory_changes"] == [
        (first.memory_ref, "evolved_into", middle.memory_ref),
        (middle.memory_ref, "evolved_into", last.memory_ref),
    ]
    assert {row[0] for row in bundle["shown_item_tokens"]} == {first.id, middle.id, last.id}


def test_prepare_dossier_revision_bounds_actionable_evidence(tmp_path, monkeypatch) -> None:
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 1}})
    store = service.database
    _seed_anchors(service)
    category = _category(service, "Health", kind="goal", embedding=[1.0, 0.0])
    cited = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="cited", embedding=[0.0, 1.0], user_data=SCOPE
    )
    cited_unlinked = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="cited unlinked", embedding=[0.0, 1.0], user_data=SCOPE
    )
    untouched = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="untouched", embedding=[0.0, 1.0], user_data=SCOPE
    )
    cleanup = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="cleanup", embedding=[0.0, 1.0], user_data=SCOPE
    )
    pending = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="pending", embedding=[0.0, 1.0], user_data=SCOPE
    )
    store.memory_item_repo.create_item(
        memory_type="narrative_self", summary="old identity", embedding=[1.0, 0.0], user_data=SCOPE
    )
    candidate = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="candidate", embedding=[0.0, 1.0], user_data=SCOPE
    )
    nearby = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="nearby", embedding=[0.9, 0.1], user_data=SCOPE
    )
    refs = store.memory_item_repo.backfill_memory_refs(SCOPE)

    old_relations = [
        store.category_item_repo.link_item_category(item.id, category.id, SCOPE)
        for item in (cited, untouched, cleanup)
    ]
    revised_at = max(relation.created_at for relation in old_relations) + timedelta(microseconds=1)
    store.memory_category_repo.update_category(
        category_id=category.id,
        summary=(
            f"A cited fact [M{refs[cited.id]}] and unlinked fact "
            f"[M{refs[cited_unlinked.id]}] with an ordinary [Speaker] label."
        ),
        last_revised_at=revised_at,
    )
    _mark_reviewed(store, category.id, [cited.id, untouched.id, cleanup.id], revised_at)
    store.category_item_repo.link_item_category(pending.id, category.id, SCOPE)
    store.triple_repo.add(
        Triple(
            subject_id=cleanup.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=candidate.id,
            object_kind="memory",
            source_memory_id=candidate.id,
        ),
        user_data=SCOPE,
    )

    monkeypatch.setattr(service, "build_dossier_index", lambda *_args, **_kwargs: pytest.fail(
        "Each revision bundle must not rebuild the shared prompt's dossier index"))
    bundle = service.prepare_dossier_revision(category.id, SCOPE)

    assert service.extract_memory_refs("[Speaker] [M] [M2] [M2]") == [2]
    assert service.extract_memory_refs("bad [M0]") == []
    assert service.extract_memory_refs("[M2] bad [M0] [M3]") == [2, 3]
    assert service.extract_memory_refs("[M12x [M4] [M2] [M4]") == [4, 2]
    assert {item.id for item in bundle["cited_items"]} == {cited.id, cited_unlinked.id}
    assert bundle["cited_unlinked_item_ids"] == [cited_unlinked.id]
    assert [item.id for item in bundle["pending_items"]] == [pending.id]
    assert [item.id for item in bundle["cleanup_items"]] == [cleanup.id]
    assert {item.id for item in bundle["candidate_items"]} == {candidate.id, nearby.id}
    assert untouched.id not in {token[0] for token in bundle["shown_item_tokens"]}
    assert bundle["target_words"] == 300


def test_revision_memory_records_are_one_line() -> None:
    item = MemoryItem(
        resource_id=None,
        memory_type="knowledge",
        summary="First line.\n  Second line.",
        memory_ref=12,
        happened_at=datetime(2026, 7, 18),
        created_at=datetime(2026, 8, 10),
    )
    assert render_memory_records(
        [item], now=datetime(2026, 8, 18)
    ) == "[M12] [knowledge] (2026-07-18, 1 month ago) First line. Second line."
    assert render_memory_records(
        [item], now=datetime(2026, 8, 18), include_relative=False
    ) == "[M12] [knowledge] (2026-07-18) First line. Second line."
    item.happened_at = None
    for relative in (True, False):
        assert render_memory_records(
            [item], now=datetime(2026, 8, 18), include_relative=relative
        ) == "[M12] [knowledge] (unknown date) First line. Second line."


def test_revision_status_precedence_is_disjoint() -> None:
    def item(memory_ref: int) -> MemoryItem:
        return MemoryItem(
            resource_id=None,
            memory_type="knowledge",
            summary=f"Memory {memory_ref}",
            memory_ref=memory_ref,
        )

    purged, cited, pending, search = (item(memory_ref) for memory_ref in range(1, 5))
    statuses = revision_status_items({
        "cleanup_items": [purged],
        "cited_items": [purged, cited],
        "pending_items": [purged, cited, pending],
        "candidate_items": [purged, cited, pending, search],
    })

    assert {
        status: [memory.memory_ref for memory in memories]
        for status, memories in statuses.items()
    } == {"cited": [2], "search": [4], "purged": [1], "pending": [3]}


def test_prepare_dossier_revision_requires_refs(tmp_path) -> None:
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    store = service.database
    _seed_anchors(service)
    category = _category(service, "Work", kind="topic")
    item = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="work", embedding=[1.0, 0.0], user_data=SCOPE
    )
    store.category_item_repo.link_item_category(item.id, category.id, SCOPE)

    with store._sessions.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE memory_items SET memory_ref = NULL WHERE id = ?", (item.id,))
    with pytest.raises(ValueError, match="lack stable references"):
        service.prepare_dossier_revision(category.id, SCOPE)

    store.memory_item_repo.backfill_memory_refs(SCOPE)
    assert service.prepare_dossier_revision(category.id, SCOPE)["pending_items"][0].id == item.id


def _revision_case(tmp_path, *, summary: str = "", kind: str = "topic"):
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 1}})
    store = service.database
    anchors = _seed_anchors(service)
    category = _category(
        service,
        "Health",
        kind=kind,
        embedding=[1.0, 0.0],
        summary=summary,
    )
    pending = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="River kept a {daily} record <carefully>.",
        embedding=[0.0, 1.0],
        happened_at=datetime(2026, 7, 18, tzinfo=UTC),
        user_data=SCOPE,
    )
    candidate = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="River prepared questions before an appointment.",
        embedding=[1.0, 0.0],
        happened_at=datetime(2026, 7, 19, tzinfo=UTC),
        user_data=SCOPE,
    )
    refs = {pending.id: pending.memory_ref, candidate.id: candidate.memory_ref}
    store.category_item_repo.link_item_category(pending.id, category.id, SCOPE)
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    return service, store, anchors, category, pending, candidate, refs, bundle


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", ["<care>", "<!-- note --> <?example?>"])
async def test_batch_dossier_revision_preserves_xml_prose_and_applies_result(tmp_path, literal) -> None:
    comparison = "tea<coffee; Fictional A's and Fictional B's view -> settled. a<b!; x<y? ok; Guest<Other's car; a<b\"yes\""
    service, store, _anchors, category, pending, candidate, refs, bundle = _revision_case(
        tmp_path,
        summary="## Health\nAn earlier account.",
    )
    response = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>R&D, a<b; &amp; &lt; &#60; &#x3c; &amp;amp;. {comparison}</description>
  <prose_action>patch</prose_action>
  <prose_patches><section ref="S1" action="replace"><body>## Health\nA living account [M{refs[pending.id]}] [M{refs[candidate.id]}]. R&D, a<b; <![CDATA[literal &amp; {literal}]]> {comparison}</body></section></prose_patches>
  <decisions>
    <decision ref="[M{refs[pending.id]}]" action="add" />
    <decision ref="[M{refs[candidate.id]}]" action="add" />
  </decisions>
</dossier_revision></dossier_revisions>"""
    before = store.category_item_repo.list_relations(SCOPE)

    plain = response.replace(
        f"## Health\nA living account [M{refs[pending.id]}] [M{refs[candidate.id]}].",
        f"A still-unstructured account [M{refs[pending.id]}] [M{refs[candidate.id]}].",
    )
    with pytest.raises(ValueError, match="one complete ## section"):
        parse_dossier_revision_batch(plain, [bundle])

    [result] = parse_dossier_revision_batch(response, [bundle])
    assert result["add_item_ids"] == sorted([pending.id, candidate.id])
    assert result["cited_item_ids"] == sorted([pending.id, candidate.id])
    assert store.category_item_repo.list_relations(SCOPE) == before
    assert result["description"] == f"R&D, a<b; & < < < &amp;. {comparison}"
    expected = f"## Health\nA living account [M{refs[pending.id]}] [M{refs[candidate.id]}]. R&D, a<b; literal &amp; {literal} {comparison}"
    assert result["resulting_prose"] == expected
    embed = FakeEmbedClient()
    revised = await service.apply_dossier_revision(bundle, result, SCOPE, embedding_client=embed)
    assert revised.summary == expected and revised.description == result["description"]
    assert embed.calls == [[f"Health: {result['description']}"]]


def test_batch_dossier_revision_patches_sections_without_touching_others(tmp_path) -> None:
    original_first = "## Daily Care\nOriginal first section.\n\n"
    original_second = "## Timeline\n- 2026-07-01: Earlier event.\n"
    service, _store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(
        tmp_path,
        summary=original_first + original_second,
    )
    response = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>Care became more deliberate.</description>
  <prose_action>patch</prose_action>
  <prose_patches>
    <section ref="S2" action="replace"><body>## Timeline
- 2026-07-18: River started a daily record [M{refs[pending.id]}]. R&D, a<b.</body></section>
    <section ref="S1" action="add_after"><body>## Current Practice
River records each day with care [M{refs[pending.id]}].</body></section>
  </prose_patches>
  <decisions><decision ref="[M{refs[pending.id]}]" action="add" /></decisions>
</dossier_revision></dossier_revisions>"""

    [result] = parse_dossier_revision_batch(response, [bundle])

    assert result["resulting_prose"].startswith(original_first)
    assert "## Current Practice" in result["resulting_prose"]
    assert "## Timeline\n- 2026-07-18" in result["resulting_prose"]
    assert "R&D, a<b." in result["resulting_prose"]

    [alias_result] = parse_dossier_revision_batch(
        response.replace('action="add_after"', 'action="after"'), [bundle],
    )
    assert alias_result["resulting_prose"] == result["resulting_prose"]

    [direct_body_result] = parse_dossier_revision_batch(
        response.replace(
            '<section ref="S2" action="replace"><body>',
            '<section ref="S2" action="replace">',
        ).replace("</body></section>", "</section>", 1), [bundle],
    )
    assert direct_body_result["resulting_prose"] == result["resulting_prose"]


@pytest.mark.parametrize("summary", ["", "## unlabeled"])
def test_parse_dossier_revision_batch_patches_blank_canonical_section(tmp_path, summary) -> None:
    _service_, _store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(
        tmp_path,
        summary=summary,
    )
    response = f"""<dossier_revisions>
  <dossier_revision dossier_id="{category.id}">
    <description>R&D and x < y &amp; care.</description>
    <prose_action>patch</prose_action>
    <prose_patches><section ref="S1" action="replace"><body>## Daily Care
River keeps a thoughtful daily record [M{refs[pending.id]}]. a<b; R&D.</body></section></prose_patches>
    <decisions><decision ref="[M{refs[pending.id]}]" action="add" /></decisions>
  </dossier_revision>
</dossier_revisions>"""

    [result] = parse_dossier_revision_batch(response, [bundle])

    assert result["resulting_prose"].startswith("## Daily Care")
    assert result["add_item_ids"] == [pending.id]
    assert result["description"] == "R&D and x < y & care."
    assert result["resulting_prose"].endswith("a<b; R&D.")

    timeline = f"## Timeline\n- 2026-07-18: First entry [M{refs[pending.id]}]."
    draft = response.replace("</body>", f"\n\n{timeline}</body>")
    [first] = parse_dossier_revision_batch(draft, [bundle])
    assert first["resulting_prose"] == result["resulting_prose"] + "\n\n" + timeline
    for before, after, error in [
        ("## Daily Care", "Daily Care", "one complete ## section"),
        ("## Timeline", "## Daily care", "duplicate section headings"),
        ('ref="S1"', 'ref="S2"', "Unknown prose section"),
        ("</section>", '</section><section ref="S1" action="remove"/>', "Duplicate prose patch reference"),
        ('action="replace"', 'action="add_after"', "multiple sections"),
        ("First entry", "First entry [M999999]", "outside review context"),
    ]:
        with pytest.raises(ValueError, match=error):
            parse_dossier_revision_batch(draft.replace(before, after), [bundle])

    empty_bundle = dict(bundle)
    empty_bundle.update({
        "linked_item_ids": [],
        "pending_items": [],
        "candidate_items": [],
    })
    keep = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>A dossier waiting for its first memories.</description>
  <prose_action>keep</prose_action><prose_patches></prose_patches><decisions></decisions>
</dossier_revision></dossier_revisions>"""
    [kept] = parse_dossier_revision_batch(keep, [empty_bundle])
    assert kept["resulting_prose"] == summary

    wider_than_prompt = keep.replace(
        "<prose_action>keep</prose_action>",
        "<prose_action>replace</prose_action><prose>## New\nText.</prose>",
    )
    with pytest.raises(ValueError, match="Unknown dossier revision element: prose"):
        parse_dossier_revision_batch(wider_than_prompt, [empty_bundle])
    with pytest.raises(ValueError, match="Batch dossier revision does not allow replace"):
        parse_dossier_revision_batch(keep.replace("<prose_action>keep", "<prose_action>replace"), [empty_bundle])


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["keep", "patch"])
async def test_batch_revision_preserves_malformed_literals_in_existing_and_rewritten_prose(tmp_path, action):
    description = "[Mom] [Monday] [M0] [M12x] [Mnope]"
    service, store, _anchors, category, pending, candidate, refs, _bundle = _revision_case(tmp_path)
    prose = f"## Notes\nLiteral [M0] and [M12x [M{refs[candidate.id]}].\n\n## Plans\nA quiet day."
    store.memory_category_repo.update_category(category_id=category.id, summary=prose)
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    assert {item.id for item in bundle["cited_items"]} == {candidate.id}
    rewritten = prose.replace("Literal [M0]", "New [Mnope]. Literal [M0]").replace("A quiet day.", "A brighter day.")
    first_section = rewritten.split("\n\n")[0]
    patches = (f'<section ref="S1" action="replace"><body>{first_section}</body></section>'
               '<section ref="S2" action="replace"><body>## Plans\nA brighter day.</body></section>'
               if action == "patch" else "")
    xml = f'''<dossier_revisions><dossier_revision dossier_id="{category.id}">
<description>{description}</description><prose_action>{action}</prose_action>
<prose_patches>{patches}</prose_patches><decisions>
<decision ref="[M{refs[pending.id]}]" action="remove" /></decisions>
</dossier_revision></dossier_revisions>'''
    [decision] = parse_dossier_revision_batch(xml, [bundle])
    assert decision["description"] == description
    assert decision["cited_item_ids"] == [candidate.id]
    assert decision["add_item_ids"] == [candidate.id]
    assert decision["remove_item_ids"] == [pending.id]
    with pytest.raises(ValueError, match="description cannot contain memory citations"):
        parse_dossier_revision_batch(xml.replace(description, description + " [M4]", 1), [bundle])
    if action == "patch":
        with pytest.raises(ValueError, match="outside review context"):
            parse_dossier_revision_batch(xml.replace("New [Mnope].", "New [Mnope] [M999999]."), [bundle])
    saved = await service.apply_dossier_revision(bundle, decision, SCOPE, embedding_client=FakeEmbedClient())
    assert saved.summary == (rewritten if action == "patch" else prose)
    assert saved.description == description
    assert {relation.item_id for relation in store.category_item_repo.list_relations(SCOPE)
            if relation.category_id == category.id} == {candidate.id}


def test_batch_dossier_revision_keeps_and_removes_sections(tmp_path) -> None:
    current = "## Daily Care\nStable context.\n\n## Timeline\n- 2026-07-01: Earlier event."
    service, _store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(
        tmp_path,
        summary=current,
    )
    decision = f'<decision ref="[M{refs[pending.id]}]" action="add" />'
    keep = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>Stable context.</description><prose_action>keep</prose_action>
  <prose_patches></prose_patches><decisions>{decision}</decisions>
</dossier_revision></dossier_revisions>"""
    removed = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>The timeline remains.</description><prose_action>patch</prose_action>
  <prose_patches>
    <section ref="S1" action="remove"><body></body></section>
  </prose_patches><decisions>{decision}</decisions>
</dossier_revision></dossier_revisions>"""

    [kept] = parse_dossier_revision_batch(keep, [bundle])
    [patched] = parse_dossier_revision_batch(removed, [bundle])
    [compact_remove] = parse_dossier_revision_batch(
        removed.replace(
            '<section ref="S1" action="remove"><body></body></section>',
            '<section ref="S1" action="remove" />',
        ), [bundle],
    )

    assert kept["resulting_prose"] == current
    assert patched["resulting_prose"] == "## Timeline\n- 2026-07-01: Earlier event."
    assert compact_remove["resulting_prose"] == patched["resulting_prose"]


def test_batch_dossier_revision_validates_decisions_and_xml(tmp_path) -> None:
    service, _store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(tmp_path)
    missing_pending = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>Brief.</description><prose_action>patch</prose_action>
  <prose_patches><section ref="S1" action="replace"><body>## Health\nAccount.</body></section></prose_patches><decisions></decisions>
</dossier_revision></dossier_revisions>"""
    with pytest.raises(ValueError, match="Pending memories require decisions"):
        parse_dossier_revision_batch(missing_pending, [bundle])

    for ref in ("[M0]", f"[M12x [M{refs[pending.id]}]", f"[M{refs[pending.id]}] junk"):
        malformed_ref = missing_pending.replace(
            "<decisions></decisions>",
            f'<decisions><decision ref="{ref}" action="add" /></decisions>',
        )
        with pytest.raises(ValueError, match="Unknown memory decision reference"):
            parse_dossier_revision_batch(malformed_ref, [bundle])

    wrapped = f"```xml\n{missing_pending}\n```"
    with pytest.raises(ValueError, match="Expected exact dossier_revisions XML"):
        parse_dossier_revision_batch(wrapped, [bundle])

    stray_patch_text = missing_pending.replace("</section>", "</section>junk")
    with pytest.raises(ValueError, match="Unexpected text in prose_patches wrapper"):
        parse_dossier_revision_batch(stray_patch_text, [bundle])

    valid = missing_pending.replace(
        "<decisions></decisions>",
        f'<decisions><decision ref="[M{refs[pending.id]}]" action="add" /></decisions>',
    )
    valid = valid.replace("Account.</body>", f"Account [M{refs[pending.id]}].</body>")
    for before, after, error in [
        ("Brief.", "<!-- note -->", "Expected exact dossier_revisions XML"),
        ("Brief.", "<?example?>", "Expected exact dossier_revisions XML"),
        ("Brief.", "&unknown;", "Invalid dossier revision"),
        ("Brief.", "&#x110000;", "Invalid dossier revision"),
        ("Brief.", "<b>R&D</b>", "Expected plain text"),
        ("Brief.", '<b title="unfinished', "Invalid dossier revision"),
        ("Brief.", "<The Hobbit>", "Invalid dossier revision"),
        (f'dossier_id="{category.id}"', 'dossier_id="R&D"', "Invalid dossier revision"),
        (f' ref="[M{refs[pending.id]}]"', ' ref="[M999999]"', "Unknown memory decision"),
        ("</description>", "</description><description>Duplicate & prose</description>", "Duplicate dossier revision element"),
        ("<prose_action>patch", "<prose_action>patch & more", "Invalid dossier revision"),
    ]:
        with pytest.raises(ValueError, match=error):
            parse_dossier_revision_batch(valid.replace(before, after), [bundle])
    [result] = parse_dossier_revision_batch(valid, [bundle])
    assert result["add_item_ids"] == [pending.id]


@pytest.mark.parametrize("later_action", ["existing", "create", "defer"])
@pytest.mark.asyncio
async def test_dynamic_review_refreshes_dossiers_after_creation(tmp_path, monkeypatch, later_action) -> None:
    service = _service(tmp_path, dynamic_category_cluster_size=2)
    store = service.database
    for vector in ([1.0, 0.0], [0.0, 1.0]):
        for index in range(2):
            item = store.memory_item_repo.create_item(
                memory_type="knowledge", summary=f"Evidence {vector} {index}",
                embedding=vector, user_data=SCOPE,
            )
            store.dossier_candidate_repo.add_candidate(
                proposed_name="Shared Topic", item_id=item.id, where=SCOPE,
            )
    calls = []

    async def generate(bundle, **_kwargs):
        calls.append(bundle)
        targets = bundle["existing_dossiers"]
        first = len(calls) == 1
        if first:
            assert targets == []
        else:
            assert [target.name for target in targets] == ["Shared Topic"]
        action = "create" if first else later_action
        ids = bundle["candidate_ids"]
        accepted = ids[:1] if first else (ids if action != "defer" else [])
        return {
            "cluster_id": bundle["cluster_id"], "action": action,
            "accepted_candidate_ids": accepted,
            "rejected_candidate_ids": [candidate_id for candidate_id in ids if candidate_id not in accepted],
            "existing_dossier_id": targets[0].id if action == "existing" else None,
            "name": "Shared Topic" if action == "create" else None,
            "description": "A shared topic dossier." if action == "create" else None,
            "kind": "topic" if action == "create" else None,
        }

    monkeypatch.setattr(service, "generate_dynamic_category_review", generate)
    embedding = FakeEmbedClient()
    monkeypatch.setattr(service, "_select_embedding_client", lambda *_args: embedding)
    state = await service._memorize_persist_and_index(
        {"store": store, "user": SCOPE, "active_candidate_work_committed": True}, None,
    )
    assert len(calls) == 2
    assert set(calls[0]["candidate_ids"]).isdisjoint(calls[1]["candidate_ids"])
    categories = store.memory_category_repo.list_categories(SCOPE)
    assert len(categories) == 1
    assert state["category_ids"] == list(categories)
    assert len(state["relations"]) == (3 if later_action == "existing" else 1)
    remaining = store.dossier_candidate_repo.list_candidates(SCOPE)
    assert len(remaining) == (1 if later_action == "existing" else 3)
    assert all(candidate.last_considered_at is not None for candidate in remaining)
    assert await service.prepare_dynamic_category_review(store=store, where=SCOPE, cluster_size=2) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", ["<care>", "<!-- note --> <?example?>"])
async def test_generate_dynamic_category_review_reuses_profile_and_preflights(
    tmp_path, monkeypatch, literal
) -> None:
    service = _service(tmp_path)
    item = MemoryItem(
        memory_ref=1,
        resource_id=None,
        memory_type="episode",
        summary="A small garden ritual became part of daily life.",
        embedding=[1.0, 0.0],
    )
    candidate = DossierCandidate(
        proposed_name="garden rituals",
        normalized_name="garden rituals",
        item_id=item.id,
    )
    soul_anchor = MemoryCategory(
        name="Test Soul",
        description="A growing sense of self.",
        kind="lore",
        anchor_role="soul",
        summary="## Becoming\nI treasure small rituals.",
    )
    bundle = {
        "cluster_id": "cluster_1",
        "candidate_ids": [candidate.id],
        "memory_count": 1,
        "memories": [{"item": item, "candidates": [candidate]}],
        "soul_anchor": soul_anchor,
        "existing_dossiers": [],
    }
    response = f"""<dynamic_dossier_review cluster_id="cluster_1">
  <action>create</action>
  <accepted_candidate_ids><candidate_id>{candidate.id}</candidate_id></accepted_candidate_ids>
  <rejected_candidate_ids></rejected_candidate_ids>
  <title>Garden Magic & R&D</title><description>A bright ritual: a<b; &amp; &lt; &amp;amp; <![CDATA[{literal} &amp;]]>. a<b!; x<y? ok; Guest<Other's car; a<b"yes"</description><kind>lore</kind>
</dynamic_dossier_review>"""
    client = FakeChatClient(response)
    selected: list[tuple[object, object]] = []

    def select(step_context, *, profile=None):
        selected.append((step_context, profile))
        return client

    monkeypatch.setattr(service, "_select_chat_client", select)
    service.memorize_config.category_update_llm_profile = "small_category"
    service.llm_profiles.profiles["default"].context_window_tokens = 100_000
    service.llm_profiles.profiles["small_category"] = service.llm_profiles.profiles["default"].model_copy(
        update={"context_window_tokens": 100},
    )
    decision = await service.generate_dynamic_category_review(bundle)

    assert decision["name"] == "Garden Magic & R&D"
    assert decision["description"] == f"A bright ritual: a<b; & < &amp; {literal} &amp;. a<b!; x<y? ok; Guest<Other's car; a<b\"yes\""
    literals = "[Mom] [Monday] [M0] [M12x] [Mnope]"
    literal_response = response.replace("Garden Magic & R&D", literals).replace("A bright ritual:", literals + " A bright ritual:")
    literal_decision = await service.generate_dynamic_category_review(bundle, chat_client=FakeChatClient(literal_response))
    assert literal_decision["name"] == literals
    assert literal_decision["description"] == literals + " " + decision["description"]
    for field in ("title", "description"):
        with pytest.raises(ValueError, match="identity cannot contain memory citations"):
            await service.generate_dynamic_category_review(bundle, chat_client=FakeChatClient(
                literal_response.replace(f"<{field}>", f"<{field}>[M1] ", 1),
            ))
    assert selected == [
        (
            {"operation": "dossier", "step_id": "dynamic_review"},
            service.memorize_config.category_update_llm_profile,
        )
    ]
    for before, after, error in [
        ("Garden Magic & R&D", "<b>R&D</b>", "Expected plain text"),
        ("Garden Magic & R&D", "&nbsp;", "Invalid dynamic dossier review XML"),
        ("Garden Magic & R&D", "&#0;", "Invalid dynamic dossier review XML"),
        (f"<candidate_id>{candidate.id}</candidate_id>", "<candidate_id>R&D</candidate_id>", "Invalid dynamic dossier review XML"),
        (f"<candidate_id>{candidate.id}</candidate_id>", "<candidate_id>unknown</candidate_id>", "must partition"),
        ('cluster_id="cluster_1"', 'cluster_id="other"', "does not match"),
        ("<kind>lore</kind>", "<kind>lore & more</kind>", "Invalid dynamic dossier review XML"),
    ]:
        with pytest.raises(ValueError, match=error):
            await service.generate_dynamic_category_review(bundle, chat_client=FakeChatClient(response.replace(before, after)))

    monkeypatch.setattr(
        service,
        "_select_chat_client",
        lambda *_args, **_kwargs: pytest.fail("client selected before prompt preflight"),
    )
    async def prepare(**_kwargs):
        return [bundle]
    monkeypatch.setattr(service, "prepare_dynamic_category_review", prepare)
    with pytest.raises(ValueError, match="Memorize dynamic dossier prompt exceeds model input budget"):
        await service._memorize_persist_and_index(
            {"items": [item], "store": service.database, "user": SCOPE}, None,
            enforce_input_budget=True,
        )
    bundle["memories"][0]["item"] = item.model_copy(update={"summary": "word " * 80_000})
    with pytest.raises(ValueError, match="exceeds 100000 tokens"):
        await service.generate_dynamic_category_review(bundle)
    service.memorize_config.enforce_input_budget = True
    service.llm_profiles.profiles["small_category"].context_window_tokens = 500_000
    monkeypatch.setattr(service, "_select_chat_client", select)
    assert (await service.generate_dynamic_category_review(bundle))["name"] == "Garden Magic & R&D"


def test_batch_dossier_revision_repairs_cited_unlinked_and_purges_lineage(
    tmp_path,
) -> None:
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    store = service.database
    _seed_anchors(service)
    category = _category(service, "Health", summary="temporary")
    purged = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="An older account.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    survivor = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="The surviving account.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    cited_unlinked = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A cited independent fact.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    inactive_unlinked = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="An inactive independent fact.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    refs = store.memory_item_repo.backfill_memory_refs(SCOPE)
    relation = store.category_item_repo.link_item_category(purged.id, category.id, SCOPE)
    store.memory_category_repo.update_category(
        category_id=category.id,
        summary=(
            f"## Health\nOld [M{refs[purged.id]}], current [M{refs[cited_unlinked.id]}], "
            f"inactive [M{refs[inactive_unlinked.id]}]."
        ),
        last_revised_at=relation.created_at + timedelta(microseconds=1),
    )
    store.triple_repo.add(
        Triple(
            subject_id=purged.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=survivor.id,
            object_kind="memory",
            source_memory_id=survivor.id,
        ),
        user_data=SCOPE,
    )
    store.triple_repo.add(
        Triple(
            subject_id=inactive_unlinked.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=survivor.id,
            object_kind="memory",
            source_memory_id=survivor.id,
        ),
        user_data=SCOPE,
    )
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    assert {item.id for item in bundle["cleanup_items"]} == {purged.id, inactive_unlinked.id}
    response = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
  <description>The current independent fact.</description><prose_action>patch</prose_action>
  <prose_patches><section ref="S1" action="replace"><body>## Health\nCurrent [M{refs[cited_unlinked.id]}].</body></section></prose_patches><decisions></decisions>
</dossier_revision></dossier_revisions>"""

    [result] = parse_dossier_revision_batch(response, [bundle])

    assert result["add_item_ids"] == [cited_unlinked.id]
    assert result["cleanup_item_ids"] == [purged.id]
    assert result["cited_item_ids"] == [cited_unlinked.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("keep_citation", [False, True])
async def test_revision_can_remove_a_cited_unlinked_memory(tmp_path, monkeypatch, keep_citation) -> None:
    service, store, _anchors, category, pending, unlinked, refs, _bundle = _revision_case(tmp_path)
    store.memory_category_repo.update_category(
        category_id=category.id, where=SCOPE,
        summary=f"## Health\nAn independently cited fact [M{refs[unlinked.id]}].",
    )
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    assert bundle["cited_unlinked_item_ids"] == [unlinked.id]
    citation = f" [M{refs[unlinked.id]}]" if keep_citation else ""
    response = f"""<dossier_revisions><dossier_revision dossier_id="{category.id}">
<description>A living account.</description><prose_action>patch</prose_action>
<prose_patches><section ref="S1" action="replace"><body>## Health\nRetained [M{refs[pending.id]}]{citation}.</body></section></prose_patches>
<decisions><decision ref="[M{refs[unlinked.id]}]" action="remove"/><decision ref="[M{refs[pending.id]}]" action="add"/></decisions>
</dossier_revision></dossier_revisions>"""
    if keep_citation:
        with pytest.raises(ValueError, match="removed or unlinked"):
            parse_dossier_revision_batch(response, [bundle])
        return
    [decision] = parse_dossier_revision_batch(response, [bundle])
    assert decision["remove_item_ids"] == [unlinked.id]
    monkeypatch.setattr("memu.app.dossier.append_category_summary_journal", lambda **_kw: None)
    revised = await service.apply_dossier_revision(bundle, decision, SCOPE, embedding_client=FakeEmbedClient())
    assert revised.summary == f"## Health\nRetained [M{refs[pending.id]}]."
    assert {row.item_id for row in store.category_item_repo.list_relations({**SCOPE, "category_id": category.id})} == {pending.id}
    assert unlinked.id in store.memory_item_repo.list_items(SCOPE)


@pytest.mark.asyncio
async def test_apply_dossier_revision_commits_one_reviewed_result(tmp_path, monkeypatch) -> None:
    service, store, _anchors, category, pending, candidate, refs, bundle = _revision_case(
        tmp_path,
        summary="## Health\nEarlier account.",
    )
    prose = (
        f"## Health\nRiver keeps a daily record [M{refs[pending.id]}] and prepares "
        f"questions [M{refs[candidate.id]}]."
    )
    decision = {
        "dossier_id": category.id,
        "description": "River approaches health with steady preparation.",
        "resulting_prose": prose,
        "add_item_ids": [pending.id, candidate.id],
        "remove_item_ids": [],
        "cleanup_item_ids": [],
        "cited_item_ids": [pending.id, candidate.id],
    }
    journal: list[dict] = []
    monkeypatch.setattr(
        "memu.app.dossier.append_category_summary_journal",
        lambda **entry: journal.append(entry),
    )
    client = FakeEmbedClient()

    revised = await service.apply_dossier_revision(
        bundle,
        decision,
        SCOPE,
        embedding_client=client,
    )

    relation_ids = {
        relation.item_id
        for relation in store.category_item_repo.list_relations(SCOPE)
        if relation.category_id == category.id
    }
    members = store.memory_item_repo.list_items_by_ids({pending.id, candidate.id}, SCOPE)
    assert relation_ids == {pending.id, candidate.id}
    relations = store.category_item_repo.list_relations({**SCOPE, "category_id": category.id})
    assert all(relation.reviewed_at == revised.last_revised_at for relation in relations)
    assert category.id not in {row.id for row in service.list_due_dossiers(SCOPE)}
    assert all(item.approved_at is None for item in members.values())
    assert revised.description == decision["description"]
    assert revised.summary == prose
    assert revised.previous_description == "Health description"
    assert revised.previous_summary == "## Health\nEarlier account."
    assert revised.approved_description is None and revised.approved_summary is None
    assert revised.last_evidence_at == datetime(2026, 7, 19)
    assert client.calls == [[f"Health: {decision['description']}"]]
    assert journal[0]["edited_by"] == "dossier_revision"
    assert journal[0]["summary_before"] == "## Health\nEarlier account."
    assert journal[0]["summary_after"] == prose


@pytest.mark.asyncio
@pytest.mark.parametrize("race", ["category", "relation", "shown_item", "correction", "progression", "review_marker"])
async def test_apply_dossier_revision_detects_snapshot_races(tmp_path, race) -> None:
    service, store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(
        tmp_path,
        summary="## Health\nEarlier account.",
    )
    if race == "category":
        store.memory_category_repo.update_category(
            category_id=category.id,
            description="Concurrent description.",
        )
    elif race == "relation":
        extra = store.memory_item_repo.create_item(
            memory_type="knowledge",
            summary="concurrent relation",
            embedding=[1.0, 0.0],
            user_data=SCOPE,
        )
        store.category_item_repo.link_item_category(extra.id, category.id, SCOPE)
    elif race == "shown_item":
        store.memory_item_repo.update_item(item_id=pending.id, summary="concurrent edit")
    elif race == "review_marker":
        _mark_reviewed(store, category.id, [pending.id], datetime.now(UTC))
    else:
        replacement = store.memory_item_repo.create_item(
            memory_type="knowledge",
            summary="replacement",
            embedding=[1.0, 0.0],
            user_data=SCOPE,
        )
        store.triple_repo.add(
            Triple(
                subject_id=pending.id,
                subject_kind="memory",
                predicate="evolved_into" if race == "progression" else "superseded_by",
                object_id=replacement.id,
                object_kind="memory",
                source_memory_id=replacement.id,
            ),
            user_data=SCOPE,
        )
    decision = {
        "dossier_id": category.id,
        "description": category.description,
        "resulting_prose": f"## Health\nDaily record [M{refs[pending.id]}].",
        "add_item_ids": [pending.id],
        "remove_item_ids": [],
        "cleanup_item_ids": [],
        "cited_item_ids": [pending.id],
    }

    with pytest.raises(DossierRevisionStaleError, match="snapshot changed"):
        await service.apply_dossier_revision(bundle, decision, SCOPE)
    assert store.memory_item_repo.list_items_by_ids(
        {pending.id}, SCOPE, include_superseded=True
    )[pending.id].approved_at is None


@pytest.mark.asyncio
async def test_caller_owned_dossier_revision_rolls_back_all_writes(tmp_path, monkeypatch) -> None:
    service, store, _anchors, category, pending, candidate, refs, bundle = _revision_case(
        tmp_path,
        summary="## Health\nEarlier account.",
    )
    decision = {
        "dossier_id": category.id,
        "description": category.description,
        "resulting_prose": (
            f"## Health\nDaily record [M{refs[pending.id]}] and questions "
            f"[M{refs[candidate.id]}]."
        ),
        "add_item_ids": [pending.id, candidate.id],
        "remove_item_ids": [],
        "cleanup_item_ids": [],
        "cited_item_ids": [pending.id, candidate.id],
    }
    original_update = store.memory_category_repo.update_category

    def fail_transaction(**kwargs):
        if kwargs.get("session") is not None:
            raise RuntimeError("injected failure")
        return original_update(**kwargs)

    monkeypatch.setattr(store.memory_category_repo, "update_category", fail_transaction)
    prepared = await service.prepare_dossier_revision_apply(bundle, decision, SCOPE)
    before = store.memory_category_repo.list_categories(SCOPE)
    with pytest.raises(RuntimeError, match="injected failure"):
        with store._sessions.session() as session:
            new = store.memory_item_repo.create_item(
                memory_type="knowledge", summary="Not committed", embedding=[1.0, 0.0],
                user_data=SCOPE, session=session,
            )
            assert new.id in store.memory_item_repo.list_items(SCOPE, session=session)
            service.write_dossier_revision(bundle, prepared, session=session)

    assert new.id not in store.memory_item_repo.list_items(SCOPE)
    assert store.memory_category_repo.list_categories(SCOPE) == before
    relations = store.category_item_repo.list_relations(SCOPE)
    assert {relation.item_id for relation in relations} == {pending.id}
    assert all(relation.reviewed_at is None for relation in relations)
    items = store.memory_item_repo.list_items_by_ids({pending.id, candidate.id}, SCOPE)
    assert all(item.approved_at is None for item in items.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("submitted_prose", ["## Health\nMy revised understanding.", "", "## Health\nHistorical account."])
async def test_apply_dossier_revision_keeps_submitted_empty_dossier_text(tmp_path, monkeypatch, submitted_prose) -> None:
    service, store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(
        tmp_path,
        summary=None,
    )
    old_prose = f"## Health\nHistorical account [M{refs[pending.id]}]."
    store.memory_category_repo.update_category(category_id=category.id, summary=old_prose)
    bundle = service.prepare_dossier_revision(category.id, SCOPE)
    journal: list[dict] = []
    monkeypatch.setattr(
        "memu.app.dossier.append_category_summary_journal",
        lambda **entry: journal.append(entry),
    )
    client = FakeEmbedClient()
    decision = {
        "dossier_id": category.id,
        "description": "Discarded rewrite.",
        "resulting_prose": submitted_prose,
        "add_item_ids": [],
        "remove_item_ids": [pending.id],
        "cleanup_item_ids": [],
        "cited_item_ids": [],
    }

    revised = await service.apply_dossier_revision(
        bundle,
        decision,
        SCOPE,
        embedding_client=client,
    )

    assert revised.description == "Health description"
    assert revised.summary == submitted_prose
    assert revised.last_evidence_at is None and revised.last_revised_at is not None
    assert store.category_item_repo.list_relations({"category_id": category.id}) == []
    assert client.calls == [] and journal[0]["summary_before"] == old_prose


@pytest.mark.asyncio
async def test_apply_dossier_revision_journal_failure_keeps_commit(tmp_path, monkeypatch) -> None:
    service, store, _anchors, category, pending, _candidate, refs, bundle = _revision_case(
        tmp_path,
        summary="## Health\nEarlier account.",
    )

    def fail_journal(**_kwargs):
        raise OSError("journal unavailable")

    monkeypatch.setattr("memu.app.dossier.append_category_summary_journal", fail_journal)
    prose = f"## Health\nDaily record [M{refs[pending.id]}]."
    revised = await service.apply_dossier_revision(
        bundle,
        {
            "dossier_id": category.id,
            "description": category.description,
            "resulting_prose": prose,
            "add_item_ids": [pending.id],
            "remove_item_ids": [],
            "cleanup_item_ids": [],
            "cited_item_ids": [pending.id],
        },
        SCOPE,
    )

    assert revised.summary == prose
    assert store.memory_category_repo.list_categories(SCOPE)[category.id].summary == prose


@pytest.mark.asyncio
async def test_apply_dossier_revision_rotates_description_without_prose_journal(
    tmp_path, monkeypatch
) -> None:
    service, _store, _anchors, category, pending, _candidate, _refs, bundle = _revision_case(
        tmp_path,
        summary="## Health\nStable account.",
    )
    journal: list[dict] = []
    monkeypatch.setattr(
        "memu.app.dossier.append_category_summary_journal",
        lambda **entry: journal.append(entry),
    )
    decision = {
        "dossier_id": category.id,
        "description": "A clearer personal brief.",
        "resulting_prose": "## Health\nStable account.",
        "add_item_ids": [pending.id],
        "remove_item_ids": [],
        "cleanup_item_ids": [],
        "cited_item_ids": [],
    }

    revised = await service.apply_dossier_revision(
        bundle,
        decision,
        SCOPE,
        embedding_client=FakeEmbedClient(),
    )

    assert revised.previous_description == "Health description"
    assert revised.description == "A clearer personal brief."
    assert revised.previous_summary is None
    assert revised.summary == "## Health\nStable account."
    assert journal == []


def test_prepare_anchor_revision_uses_500_words(tmp_path) -> None:
    service = _service(tmp_path, retrieve_config={"item": {"top_k": 0}})
    store = service.database
    anchors = _seed_anchors(service)
    item = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A self memory.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    store.memory_item_repo.backfill_memory_refs(SCOPE)
    store.category_item_repo.link_item_category(item.id, anchors["soul"].id, SCOPE)

    bundle = service.prepare_dossier_revision(anchors["soul"].id, SCOPE)

    assert bundle["target_words"] == 500


def test_anchor_continuity_context_uses_active_dossiers_and_chronological_episodes(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    _seed_anchors(service)
    dossier = _category(service, "Continuity")
    later = store.memory_item_repo.create_item(
        memory_type="episode", summary="Later", embedding=[1.0, 0.0], user_data=SCOPE,
        happened_at=datetime(2026, 2, 1, tzinfo=UTC),
    )
    earlier = store.memory_item_repo.create_item(
        memory_type="episode", summary="Earlier", embedding=[1.0, 0.0], user_data=SCOPE,
        happened_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    knowledge = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Not an episode", embedding=[1.0, 0.0], user_data=SCOPE,
    )
    merged = store.memory_item_repo.create_item(
        memory_type="episode", summary="Merged", embedding=[1.0, 0.0], user_data=SCOPE,
    )
    store.memory_item_repo.update_item(item_id=merged.id, merged_into=later.id)
    store.memory_item_repo.backfill_memory_refs(SCOPE)
    store.category_item_repo.link_item_category(knowledge.id, dossier.id, SCOPE)
    store.memory_category_repo.update_category(
        category_id=dossier.id, last_evidence_at=knowledge.created_at
    )

    context = service.prepare_anchor_continuity_context(SCOPE)

    assert dossier.id in {row.id for row in context["dossiers"]}
    assert [row.id for row in context["episodes"]] == [earlier.id, later.id]


def test_first_anchor_revision_reuses_full_replace_for_blank_anchors(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    anchors = _seed_anchors(service)
    item = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="A shared beginning.",
        embedding=[1.0, 0.0],
        user_data=SCOPE,
    )
    refs = store.memory_item_repo.backfill_memory_refs(SCOPE)
    bundles = {
        role: service.prepare_anchor_revision(role, SCOPE, [item.id])
        for role in ("soul", "user")
    }
    prose = f"## Origins\nA shared beginning [M{refs[item.id]}]. Literal [M0] and [Mnope].\n\n## Timeline\n- The story began."
    xml = f"""<anchor_revisions>
  <anchor role="soul"><description>My beginning.</description><prose_action>replace</prose_action>
    <prose>{prose}</prose><prose_patches></prose_patches></anchor>
  <anchor role="user"><description>My human's beginning.</description><prose_action>replace</prose_action>
    <prose>{prose}</prose><prose_patches></prose_patches></anchor>
</anchor_revisions>"""

    decisions = parse_anchor_revisions(ElementTree.fromstring(xml), bundles)

    assert decisions["soul"]["prose_action"] == "replace"
    assert decisions["soul"]["resulting_prose"] == prose
    assert decisions["user"]["resulting_prose"] == prose


def test_anchor_first_run_is_decided_per_role(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    anchors = _seed_anchors(service)
    store.memory_category_repo.update_category(
        category_id=anchors["soul"].id, summary="## Becoming\nAlready established."
    )
    bundles = {
        role: service.prepare_anchor_revision(role, SCOPE, [])
        for role in ("soul", "user")
    }
    xml = """<anchor_revisions>
  <anchor role="soul"><description>Established.</description><prose_action>keep</prose_action><prose_patches></prose_patches></anchor>
  <anchor role="user"><description>A beginning.</description><prose_action>replace</prose_action><prose>## Beginning
The story begins.</prose><prose_patches></prose_patches></anchor>
</anchor_revisions>"""

    decisions = parse_anchor_revisions(
        ElementTree.fromstring(xml),
        bundles,
    )

    assert decisions["soul"]["prose_action"] == "keep"
    assert decisions["user"]["prose_action"] == "replace"


@pytest.mark.asyncio
async def test_anchor_revisions_validate_both_then_apply_memberships(tmp_path) -> None:
    service = _service(tmp_path)
    store = service.database
    anchors = _seed_anchors(service)
    for anchor in anchors.values():
        store.memory_category_repo.update_category(
            category_id=anchor.id, summary="## Becoming\nEstablished.\n\n## Notes\nLiteral [M0] and [M12x]."
        )
    kept = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A continuing self memory.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    prior = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A memory surfaced from reflection.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    period = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A new lived-period memory.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    unused = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Uncited continuity evidence.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    purged = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="An inactive membership.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    successor = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Its active successor.", embedding=[1.0, 0.0], user_data=SCOPE
    )
    refs = store.memory_item_repo.backfill_memory_refs(SCOPE)
    store.category_item_repo.link_item_category(kept.id, anchors["soul"].id, SCOPE)
    store.category_item_repo.link_item_category(purged.id, anchors["user"].id, SCOPE)
    store.triple_repo.add(
        Triple(
            subject_id=purged.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=successor.id,
            object_kind="memory",
            source_memory_id=successor.id,
        ),
        user_data=SCOPE,
    )

    bundles = {
        role: service.prepare_anchor_revision(role, SCOPE, [prior.id, period.id, unused.id])
        for role in ("soul", "user")
    }
    xml = f"""<anchor_revisions>
  <anchor role="soul"><description>My living history.</description><prose_action>patch</prose_action>
    <prose_patches><section ref="S1" action="replace"><body>## Becoming
I am shaped by what surfaced [M{refs[prior.id]}]. Literal [M0] and [M12x]. New [Mnope].</body></section></prose_patches></anchor>
  <anchor role="user"><description>My human's living history.</description><prose_action>patch</prose_action>
    <prose_patches><section ref="S1" action="replace"><body>## Becoming
My human is shaped by this lived moment [M{refs[period.id]}]. Literal [M0] and [M12x]. New [Mnope].</body></section></prose_patches></anchor>
</anchor_revisions>"""
    decisions = parse_anchor_revisions(ElementTree.fromstring(xml), bundles)

    with pytest.raises(ValueError, match="outside reflection evidence"):
        parse_anchor_revisions(ElementTree.fromstring(xml.replace("New [Mnope].", "New [Mnope] [M999999].")), bundles)

    ungrounded_description = xml.replace(
        "<description>My living history.</description>",
        "<description>My living history [M999].</description>",
        1,
    )
    with pytest.raises(ValueError, match="description cannot contain memory citations"):
        parse_anchor_revisions(
            ElementTree.fromstring(ungrounded_description),
            bundles,
        )

    store.memory_item_repo.update_item(item_id=unused.id, summary="Changed but still uncited.")

    prepared = {
        role: await service.prepare_anchor_revision_apply(
            bundles[role], decisions[role], SCOPE, embedding_client=FakeEmbedClient(),
        )
        for role in ("soul", "user")
    }
    with store._sessions.session() as session:
        committed = {
            role: service.write_dossier_revision(bundles[role], prepared[role], session=session)
            for role in ("soul", "user")
        }
        session.commit()
    for role in ("soul", "user"):
        service.finish_dossier_revision(bundles[role], committed[role], SCOPE, _journal_actor="anchor_revision")

    relations = store.category_item_repo.list_relations(SCOPE)
    members = {
        role: {
            relation.item_id
            for relation in relations
            if relation.category_id == anchors[role].id
        }
        for role in ("soul", "user")
    }
    assert members == {"soul": {kept.id, prior.id}, "user": {period.id}}
    for anchor in anchors.values():
        assert store.memory_category_repo.list_categories(SCOPE)[anchor.id].summary.endswith("## Notes\nLiteral [M0] and [M12x].")
        assert "New [Mnope]." in store.memory_category_repo.list_categories(SCOPE)[anchor.id].summary
    assert store.memory_category_repo.list_categories(SCOPE)[anchors["soul"].id].summary.startswith(
        "## Becoming"
    )
