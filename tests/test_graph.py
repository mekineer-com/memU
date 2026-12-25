import asyncio
import base64
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from memu.app import category_summary_journal
from memu.app.dossier import DossierRevisionStaleError
from memu.app.graph import (
    DossierMembershipConflictError,
    EntityActionConflictError,
    EntityMergeConflictError,
    GraphMixin,
    MemoryCitationConflictError,
)
from memu.app.memorize import StructuredMemoryEntry
from memu.app.service import MemoryService
from memu.database.models import Triple


class GraphScope(BaseModel):
    user_id: str | None = None
    soul_id: str | None = None


async def _review_category_update(service, item_id, **kwargs):
    prepared = await service.prepare_graph_category_update(item_id, **kwargs)
    with service.database._sessions.session() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        category, journal = service.write_graph_category_update(prepared, kwargs["where"], session=session)
        session.commit()
    return service.finish_category_review(category, kwargs["where"], journal=journal)


def _review_category_membership(service, category_id, memory_id, **kwargs):
    with service.database._sessions.session() as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        category = service.graph_set_category_membership(category_id, memory_id, **kwargs, session=session)
        session.commit()
    return service.finish_category_review(category, kwargs["where"], refresh_memberships=True)


class _Repo:
    def __init__(self, value):
        self.value = value
        self.list_items_calls = 0
        self.list_items_embedding_args = []
        self.list_canvas_items_calls = 0
        self.list_items_by_ids_calls = 0
        self.list_all_calls = 0
        self.list_by_ids_calls = 0

    def list_items(
        self,
        where=None,
        *,
        include_superseded=False,
        include_merged=False,
        include_embeddings=True,
    ):
        self.list_items_calls += 1
        self.list_items_embedding_args.append(include_embeddings)
        return self.value

    def list_recent_items(self, where=None, *, limit, include_superseded=False):
        return dict(list(self.value.items())[:limit])

    def list_canvas_items(self, where=None, *, limit):
        self.list_canvas_items_calls += 1
        items = [item for item in self.value.values() if getattr(item, "embedding", None)]
        items.sort(key=lambda item: (item.updated_at, f"memory:{item.id}"), reverse=True)
        return {item.id: item for item in items[:limit]}, len(items)

    def list_items_by_ids(
        self,
        item_ids,
        where=None,
        *,
        include_superseded=False,
        include_merged=False,
        include_embeddings=False,
        session=None,
    ):
        self.list_items_by_ids_calls += 1
        return {item_id: self.value[item_id] for item_id in item_ids if item_id in self.value}

    def list_categories(self, where=None, *, session=None):
        return self.value

    def list_relations(self, where=None):
        return self.value

    def list_all(self, where=None):
        self.list_all_calls += 1
        return self.value

    def list_by_ids(self, entity_ids, where=None, *, session=None):
        self.list_by_ids_calls += 1
        if isinstance(self.value, dict):
            return [self.value[entity_id] for entity_id in entity_ids if entity_id in self.value]
        return [entity for entity in self.value if entity.id in entity_ids]


class _Triples:
    def resolved_memory_edges(self, predicates, where):
        return []

    def __init__(self):
        self.list_edges_for_memories_calls = 0

    def get_edges_from(self, subject_id, predicate=None, where=None):
        if subject_id == "m1" and predicate == "mentions":
            return [
                SimpleNamespace(
                    subject_id="m1",
                    subject_kind="memory",
                    predicate="mentions",
                    object_id="e1",
                    object_kind="entity",
                )
            ]
        if subject_id == "m1" and predicate == "causes":
            return [
                SimpleNamespace(
                    subject_id="m1",
                    subject_kind="memory",
                    predicate="causes",
                    object_id="m2",
                    object_kind="memory",
                )
            ]
        return []

    def get_edges_to(self, object_id, predicate=None, where=None):
        if object_id == "m2" and predicate == "causes":
            return [
                SimpleNamespace(
                    subject_id="m1",
                    subject_kind="memory",
                    predicate="causes",
                    object_id="m2",
                    object_kind="memory",
                )
            ]
        return []

    def list_edges_for_memories(self, memory_ids, predicates, where=None, *, current_only=True):
        self.list_edges_for_memories_calls += 1
        triples = []
        for memory_id in memory_ids:
            for predicate in predicates:
                triples.extend(self.get_edges_from(memory_id, predicate=predicate, where=where))
                triples.extend(self.get_edges_to(memory_id, predicate=predicate, where=where))
        return triples


class _Service(GraphMixin):
    def __init__(self, db):
        self.db = db

    def _get_database(self):
        return self.db

    def list_active_dossiers(self, where):
        return [
            category
            for category in self.db.memory_category_repo.list_categories(where).values()
            if getattr(category, "anchor_role", None) is not None
            or getattr(category, "last_evidence_at", None) is not None
        ]

    extract_memory_refs = staticmethod(MemoryService.extract_memory_refs)
    format_memory_ref = staticmethod(MemoryService.format_memory_ref)


def _item(id, summary, when):
    return SimpleNamespace(
        id=id,
        summary=summary,
        memory_type="episode",
        happened_at=when,
        source_role=None,
        speaker_id=None,
        speaker_label=None,
        created_at=when,
        updated_at=when,
        memory_ref=None,
        reflection_salience=None,
        emotional_intensity=None,
    )


def test_graph_recent_returns_bounded_memory_graph():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m1": _item("m1", "First memory", now),
            "m2": _item("m2", "Linked memory", now - timedelta(days=1)),
        }),
        memory_category_repo=_Repo({"c1": SimpleNamespace(id="c1", name="People", description="", summary=None, created_at=now, updated_at=now)}),
        category_item_repo=_Repo([SimpleNamespace(item_id="m1", category_id="c1")]),
        entity_repo=_Repo([SimpleNamespace(id="e1", name="Annie", entity_type="person", created_at=now, updated_at=now)]),
        triple_repo=_Triples(),
    )

    graph = _Service(db).graph_recent(where={"user_id": "u", "soul_id": "s"}, limit=1)

    node_ids = {node["id"] for node in graph["nodes"]}
    edge_ids = {edge["id"] for edge in graph["edges"]}
    assert {"memory:m1", "memory:m2", "category:c1", "entity:e1"} <= node_ids
    assert "semantic:m1:causes:m2" in edge_ids
    assert "category:m1:c1" in edge_ids
    assert "mentions:m1:e1" in edge_ids


def test_graph_memory_includes_current_entity_mentions():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    item = _item("m1", "First memory", now)
    item.memory_ref = 42
    db = SimpleNamespace(
        memory_item_repo=_Repo({"m1": item}),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        entity_repo=_Repo([SimpleNamespace(id="e1", name="Annie")]),
        triple_repo=_Triples(),
    )

    memory = _Service(db).graph_memory("memory:m1", where={"user_id": "u", "soul_id": "s"})

    assert memory is not None
    assert memory["memory_ref"] == 42
    assert memory["entity_ids"] == ["entity:e1"]
    assert memory["entity_names"] == ["Annie"]


def test_graph_recent_uses_real_bounded_sqlite_reads():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_sql", "soul_id": "s"}
    older = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="older linked memory",
        embedding=[0.1],
        user_data=scope,
    )
    newer = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="newer visible memory",
        embedding=[0.2],
        user_data=scope,
    )
    store.triple_repo.add(
        Triple(
            subject_id=newer.id,
            subject_kind="memory",
            predicate="causes",
            object_id=older.id,
            object_kind="memory",
        ),
        user_data=scope,
    )

    graph = service.graph_recent(where=scope, limit=1)

    edge_ids = {edge["id"] for edge in graph["edges"]}
    assert f"semantic:{newer.id}:causes:{older.id}" in edge_ids


def test_growth_keeps_earlier_memory_and_identity_snapshots_stay_out_of_atomic():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old, new, snapshot = [store.memory_item_repo.create_item(
        memory_type=kind, summary=text, embedding=[1.0], user_data=scope,
    ) for kind, text in [
        ("profile", "I live inland"), ("profile", "I moved to the coast"),
        ("narrative_self", "Earlier character card"),
    ]]
    store.triple_repo.add(Triple(
        subject_id=old.id, subject_kind="memory", predicate="evolved_into",
        object_id=new.id, object_kind="memory",
    ), user_data=scope)
    assert set(store.memory_item_repo.list_recent_items(scope, limit=2)) == {old.id, new.id}
    assert store.memory_item_repo.list_canvas_items(scope, limit=2)[1] == 2
    assert service.graph_memory(snapshot.id, where=scope) is None
    assert len(service.graph_list_pending(where=scope)["items"]) == 2
    service.graph_delete_memory(new.id, where=scope)
    assert store.memory_item_repo.get_item(old.id) is not None


def test_graph_atomic_atoms_pages_with_cursor():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m1": _item("m1", "First memory", now),
            "m2": _item("m2", "Second memory", now - timedelta(minutes=1)),
            "m3": _item("m3", "Third memory", now - timedelta(minutes=2)),
        }),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
    )
    service = _Service(db)

    page1 = service.graph_atomic_atoms(limit=2)
    page2 = service.graph_atomic_atoms(
        limit=2,
        cursor=page1["next_cursor"],
        cursor_id=page1["next_cursor_id"],
    )

    assert [atom["id"] for atom in page1["atoms"]] == ["memory:m1", "memory:m2"]
    assert page1["next_cursor_id"] == "memory:m2"
    assert [atom["id"] for atom in page2["atoms"]] == ["memory:m3"]
    assert page2["next_cursor"] is None
    assert db.memory_item_repo.list_items_embedding_args == [False, False, False, False]


def test_graph_atomic_entities_returns_scoped_counts_and_chronological_detail():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "entity_reader", "soul_id": "s"}
    linked_entity = store.entity_repo.get_or_create("Annie Gottlieb", "person", scope)
    orphan = store.entity_repo.get_or_create("Chiclayo", "place", scope)
    stale = store.entity_repo.create(
        "Legacy ordinary",
        "topic",
        scope,
        properties={"origin": "extracted", "relationship": "stale Slice-A text"},
    )
    inactive_relationship = store.entity_repo.create(
        "Legacy relationship",
        "person",
        scope,
        properties={"origin": "user_declared", "active": False, "relationship": "friend"},
    )
    store.entity_repo.get_or_create("Other soul", "person", {"user_id": "other", "soul_id": "s"})
    later = store.memory_item_repo.create_item(
        memory_type="social",
        summary="A later memory",
        embedding=[0.2],
        happened_at=datetime(2026, 7, 2, tzinfo=UTC),
        user_data=scope,
    )
    earlier = store.memory_item_repo.create_item(
        memory_type="social",
        summary="An earlier memory",
        embedding=[0.1],
        happened_at=datetime(2026, 7, 1, tzinfo=UTC),
        user_data=scope,
    )
    for item in (later, earlier):
        store.triple_repo.add(
            Triple(
                subject_id=item.id,
                subject_kind="memory",
                predicate="mentions",
                object_id=linked_entity.id,
                object_kind="entity",
            ),
            user_data=scope,
        )

    listing = service.graph_atomic_entities(where=scope)
    detail = service.graph_atomic_entity(linked_entity.id, where=scope)

    assert listing["total_count"] == 4
    by_id = {entity["id"]: entity for entity in listing["entities"]}
    assert by_id[linked_entity.id]["linked_memory_count"] == 2
    assert by_id[linked_entity.id]["last_mentioned_at"].startswith("2026-07-02")
    assert by_id[orphan.id]["orphan"] is True
    assert "relationship" not in by_id[stale.id]["properties"]
    assert by_id[inactive_relationship.id]["is_relationship"] is True
    assert by_id[inactive_relationship.id]["properties"]["active"] is False
    assert detail is not None
    assert [memory["summary"] for memory in detail["memories"]] == ["An earlier memory", "A later memory"]
    assert all(memory["memory_ref"].startswith("[M") for memory in detail["memories"])
    assert service.graph_atomic_entity("missing", where=scope) is None


def test_graph_entity_free_type_and_relationship_route_guard(monkeypatch):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "entity_description", "soul_id": "s"}
    entity = store.entity_repo.create(
        "Baileys",
        "project",
        scope,
        properties={"origin": "extracted", "active": True, "aliases": ["Baileys library"]},
    )
    memory = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Baileys connects to WhatsApp.",
        embedding=[0.1],
        user_data=scope,
    )
    service.graph_attach_entity(memory.id, entity.id, where=scope)

    sessions = []
    original_list_by_ids = store.entity_repo.list_by_ids
    original_update = store.entity_repo.update

    def record_list_by_ids(*args, session=None, **kwargs):
        sessions.append(session)
        return original_list_by_ids(*args, session=session, **kwargs)

    def record_update(*args, session=None, **kwargs):
        sessions.append(session)
        return original_update(*args, session=session, **kwargs)

    monkeypatch.setattr(store.entity_repo, "list_by_ids", record_list_by_ids)
    monkeypatch.setattr(store.entity_repo, "update", record_update)

    updated = service.graph_update_entity(
        entity.id,
        entity_type="  WhatsApp integration library  ",
        where=scope,
    )
    assert updated is not None
    assert updated["properties"] == {
        "origin": "extracted",
        "aliases": ["Baileys library"],
    }
    assert updated["name"] == "Baileys"
    assert updated["entity_type"] == "WhatsApp integration library"
    assert updated["linked_memory_count"] == 1
    assert sessions[0] is not None and sessions[0] is sessions[1]

    created = service.graph_create_entity("Baileys successor", "  Custom Library  ", where=scope)
    assert created["entity_type"] == "Custom Library"

    with pytest.raises(ValueError, match="entity_type is required"):
        service.graph_update_entity(entity.id, entity_type=" ", where=scope)

    relationship = store.entity_repo.create(
        "Friend",
        "person",
        scope,
        properties={"origin": "user_declared", "active": True, "relationship": "friend"},
    )
    changed = service.graph_update_entity(
        relationship.id,
        name="Changed",
        entity_type="Close friend",
        where=scope,
    )
    assert changed is not None
    assert changed["name"] == "Changed"
    assert changed["entity_type"] == "Close friend"
    assert changed["properties"]["relationship"] == "friend"


def test_graph_merge_entities_moves_references_and_preserves_alias_identity():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "merge_user", "soul_id": "s"}
    canonical = store.entity_repo.create(
        "Annie Glisson", "person", scope, properties={"aliases": ["Annie G"], "source_refs": ["phone:1"]}
    )
    duplicate = store.entity_repo.create(
        "Annie",
        "person",
        scope,
        properties={"origin": "user_declared", "active": True, "relationship": "friend", "source_refs": ["lid:1"]},
    )
    item = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Annie brought tea.",
        embedding=[0.1],
        user_data=scope,
        speaker_id=f"entity:{duplicate.id}",
        speaker_label="Annie",
    )
    for entity_id in (canonical.id, duplicate.id):
        store.triple_repo.add(
            Triple(
                subject_id=item.id,
                subject_kind="memory",
                predicate="mentions",
                object_id=entity_id,
                object_kind="entity",
                source_memory_id=item.id,
            ),
            user_data=scope,
        )
    category = store.memory_category_repo.get_or_create_category(
        name="Annie", description="", embedding=[0.1], user_data=scope, entity_id=duplicate.id
    )

    preview = service.graph_preview_entity_merge(canonical.id, duplicate.id, where=scope)
    merged = service.graph_merge_entities(canonical.id, duplicate.id, where=scope)

    assert preview["can_merge"] is True
    assert merged["id"] == canonical.id
    assert merged["properties"]["origin"] == "user_declared"
    assert merged["properties"]["source_refs"] == ["phone:1", "lid:1"]
    assert store.entity_repo.list_by_ids({duplicate.id}, scope) == []
    assert store.entity_repo.get_or_create("Annie", "person", scope).id == canonical.id
    assert store.memory_category_repo.list_categories(scope)[category.id].entity_id == canonical.id
    saved_item = store.memory_item_repo.list_items(
        scope, include_superseded=True, include_merged=True, include_embeddings=False
    )[item.id]
    assert saved_item.speaker_id == f"entity:{canonical.id}"
    all_mentions = store.triple_repo.get_edges_from(item.id, "mentions", current_only=False, where=scope)
    assert sum(edge.valid_to is None for edge in all_mentions) == 1
    assert {edge.object_id for edge in all_mentions} == {canonical.id}
    assert all(edge.source_memory_id == item.id for edge in all_mentions)

    same_name_place = store.entity_repo.get_or_create("Annie", "place", scope)
    assert same_name_place.id != canonical.id


def test_cross_type_merge_preserves_exact_pairs_through_later_merges():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    repo = service.database.entity_repo
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    keep = repo.create("Paper Cove", "place", scope, properties={"aliases": ["Quiet Inlet"]})
    duplicate = repo.create("Paper Cove", "city/location", scope, properties={"aliases": ["East Cove"]})
    service.graph_preview_entity_merge(keep.id, duplicate.id, where=scope)
    assert len(repo.list_all(scope)) == 2 and not repo.list_by_ids({keep.id}, scope)[0].properties.get("merged_name_types")
    service.graph_merge_entities(keep.id, duplicate.id, where=scope)
    assert repo.get_or_create("Paper Cove", "CITY/LOCATION", scope).id == keep.id
    assert repo.get_or_create("East Cove", "city/location", scope).id == keep.id
    assert repo.get_or_create("Quiet Inlet", "city/location", scope).id != keep.id

    newer = repo.create("Bay One", "harbor", scope)
    service.graph_merge_entities(newer.id, keep.id, where=scope)
    assert repo.get_or_create("east cove", "City/Location", scope).id == newer.id
    other_scope = {**scope, "soul_id": "OtherSoul"}
    assert repo.get_or_create("East Cove", "city/location", other_scope).id != newer.id
    service.graph_set_entity_ignored(newer.id, ignored=True, where=scope)
    assert repo.get_or_create("East Cove", "city/location", scope).properties["ignored"] is True
    east = repo.create("East Cove", "city/location", scope)
    count = len(repo.list_all(scope))
    assert repo.get_or_create("East Cove", "city/location", scope) is None
    assert len(repo.list_all(scope)) == count
    keeper = repo.list_by_ids({newer.id}, scope)[0]
    repo.update(keeper.id, where=scope, aliases=[a for a in keeper.properties["aliases"] if a != "East Cove"])
    assert repo.get_or_create("East Cove", "city/location", scope).id == east.id
    assert repo.get_or_create("Paper Cove", "city/location", scope).id == keeper.id
    district = repo.create("East Cove", "district", scope)
    service.graph_set_entity_ignored(keeper.id, ignored=False, where=scope)
    service.graph_merge_entities(district.id, keeper.id, where=scope)
    assert repo.get_or_create("East Cove", "city/location", scope).id == east.id
    assert repo.get_or_create("Paper Cove", "city/location", scope).id == district.id


def test_primary_name_matching_with_empty_or_null_properties():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    db = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    boat, place = [db.entity_repo.create("Paper Cove", kind, scope) for kind in ("boat", "place")]
    with db._sessions.session() as session:
        session.connection().exec_driver_sql("UPDATE entities SET properties = NULL WHERE id = ?", (place.id,))
        session.commit()
    for entity in (boat, place):
        assert db.entity_repo.get_or_create(entity.name, entity.entity_type, scope).id == entity.id


def test_graph_merge_entities_blocks_inactive_relationship_without_writes():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "merge_inactive", "soul_id": "s"}
    canonical = store.entity_repo.create("Alice", "person", scope)
    duplicate = store.entity_repo.create(
        "Alice old", "person", scope, properties={"origin": "user_declared", "active": False}
    )

    with pytest.raises(EntityMergeConflictError):
        service.graph_merge_entities(canonical.id, duplicate.id, where=scope)

    assert {entity.id for entity in store.entity_repo.list_all(scope)} == {canonical.id, duplicate.id}


def test_graph_merge_entities_requires_matching_ignore_state():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "merge_ignored", "soul_id": "s"}
    canonical = store.entity_repo.create("First name", "person", scope, properties={"ignored": True})
    duplicate = store.entity_repo.create("Second name", "person", scope)

    with pytest.raises(EntityMergeConflictError, match="Ignore states differ"):
        service.graph_merge_entities(canonical.id, duplicate.id, where=scope)
    assert {entity.id for entity in store.entity_repo.list_all(scope)} == {canonical.id, duplicate.id}

    store.entity_repo.update(duplicate.id, where=scope, property_updates={"ignored": True})
    merged = service.graph_merge_entities(canonical.id, duplicate.id, where=scope)

    assert merged["ignored"] is True
    assert {entity.id for entity in store.entity_repo.list_all(scope)} == {canonical.id}


def test_graph_merge_entities_rolls_back_all_rewrites(monkeypatch: pytest.MonkeyPatch):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "merge_rollback", "soul_id": "s"}
    canonical = store.entity_repo.create("Alice", "person", scope)
    duplicate = store.entity_repo.create("Alice old", "person", scope)
    item = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Alice spoke.",
        embedding=[0.1],
        user_data=scope,
        speaker_id=f"entity:{duplicate.id}",
    )
    store.triple_repo.add(
        Triple(
            subject_id=item.id,
            subject_kind="memory",
            predicate="mentions",
            object_id=duplicate.id,
            object_kind="entity",
        ),
        user_data=scope,
    )
    category = store.memory_category_repo.get_or_create_category(
        name="Alice", description="", embedding=[0.1], user_data=scope, entity_id=duplicate.id
    )
    def fail_delete(*_args, **_kwargs):
        raise RuntimeError("stop")

    monkeypatch.setattr(store.entity_repo, "delete", fail_delete)

    with pytest.raises(RuntimeError, match="stop"):
        service.graph_merge_entities(canonical.id, duplicate.id, where=scope)

    saved_entities = {entity.id: entity for entity in store.entity_repo.list_all(scope)}
    assert set(saved_entities) == {canonical.id, duplicate.id}
    assert saved_entities[canonical.id].properties == canonical.properties
    assert store.memory_category_repo.list_categories(scope)[category.id].entity_id == duplicate.id
    assert store.memory_item_repo.list_items(scope, include_embeddings=False)[item.id].speaker_id == f"entity:{duplicate.id}"
    assert store.triple_repo.get_edges_from(item.id, "mentions", where=scope)[0].object_id == duplicate.id


def test_entity_create_update_and_mentions_are_uuid_scoped(monkeypatch: pytest.MonkeyPatch):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "entity_editor", "soul_id": "s"}
    first = store.entity_repo.create("Same Name", "person", scope)
    second = store.entity_repo.create("Same Name", "person", scope)
    assert first.id != second.id
    same_name_place = store.entity_repo.get_or_create("Same Name", "place", scope)
    assert same_name_place.id not in {first.id, second.id}

    supplied_aliases = ["Short Name"]
    renamed = store.entity_repo.update(
        first.id,
        where=scope,
        name="New Name",
        aliases=supplied_aliases,
    )
    assert renamed.normalized == "new_name"
    assert renamed.properties["aliases"] == ["Short Name", "Same Name"]
    assert supplied_aliases == ["Short Name"]

    memory = store.memory_item_repo.create_item(
        memory_type="social",
        summary="A linked memory",
        embedding=[0.1],
        user_data=scope,
    )
    service.graph_attach_entity(memory.id, first.id, where=scope)
    assert [
        edge.object_id
        for edge in store.triple_repo.get_edges_from(memory.id, "mentions", where=scope)
    ] == [first.id]
    service.graph_detach_entity(memory.id, first.id, where=scope)
    assert store.triple_repo.get_edges_from(memory.id, "mentions", where=scope) == []

    original_add = store.triple_repo.add

    def fail_after_add(*args, **kwargs):
        original_add(*args, **kwargs)
        raise RuntimeError("forced rollback")

    monkeypatch.setattr(store.triple_repo, "add", fail_after_add)
    with pytest.raises(RuntimeError, match="forced rollback"):
        service.graph_attach_entity(memory.id, second.id, where=scope)
    assert store.triple_repo.get_edges_from(memory.id, "mentions", where=scope) == []


def test_ignored_entity_is_preserved_but_suppressed_until_restore():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "ignore_user", "soul_id": "s"}
    entity = store.entity_repo.create("Noisy Topic", "topic", scope)
    linked = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Existing link", embedding=[0.1], user_data=scope
    )
    fresh = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Fresh link", embedding=[0.1], user_data=scope
    )
    service.graph_attach_entity(linked.id, entity.id, where=scope)

    ignored = service.graph_set_entity_ignored(entity.id, ignored=True, where=scope)

    assert ignored["ignored"] is True
    assert store.entity_repo.get_or_create("Noisy Topic", "topic", scope).id == entity.id
    with pytest.raises(EntityActionConflictError, match="ignored"):
        service.graph_attach_entity(fresh.id, entity.id, where=scope)
    for key in (f"memory:{linked.id}", f"memory-ref:M{linked.memory_ref}"):
        default_detail = service.graph_memory(key, where=scope)
        assert "ignored_entity_mentions" not in default_detail
        detail = service.graph_memory(key, where=scope, include_ignored_mentions=True)
        assert detail["entity_ids"] == detail["entity_names"] == []
        assert detail["ignored_entity_mentions"] == [{"id": f"entity:{entity.id}", "name": "Noisy Topic"}]
        assert default_detail == {key: value for key, value in detail.items() if key != "ignored_entity_mentions"}
    search = asyncio.run(service.graph_search(f"M{linked.memory_ref}", where=scope))["nodes"][0]
    assert search["entity_ids"] == []
    assert "ignored_entity_mentions" not in search
    assert service._find_entity_matches("Noisy Topic", store, scope) == []
    assert all(node["id"] != f"entity:{entity.id}" for node in service.graph_recent(where=scope)["nodes"])

    restored = service.graph_set_entity_ignored(entity.id, ignored=False, where=scope)
    assert restored["ignored"] is False
    detail = service.graph_memory(f"memory:{linked.id}", where=scope, include_ignored_mentions=True)
    assert detail["entity_ids"] == [f"entity:{entity.id}"]
    assert "ignored_entity_mentions" not in detail
    assert service._find_entity_matches("A noisy topic.", store, scope)[0].id == entity.id
    assert service._find_entity_matches("A noisy topical example.", store, scope) == []
    short_name = store.entity_repo.create("Zed", "person", scope)
    assert service._find_entity_matches("The idea was analyzed.", store, scope) == []
    assert service._find_entity_matches("ZED's idea.", store, scope)[0].id == short_name.id
    service.graph_attach_entity(fresh.id, entity.id, where=scope)
    assert service.graph_memory(f"memory:{fresh.id}", where=scope)["entity_ids"] == [f"entity:{entity.id}"]


@pytest.mark.parametrize("ambiguous", [False, True])
def test_memorize_skips_ignored_or_ambiguous_mentions(ambiguous):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "ignore_persist", "soul_id": "s"}
    entity = store.entity_repo.create("Recurring Noise", "topic", scope, properties={"ignored": not ambiguous})
    if ambiguous:
        store.entity_repo.create("Recurring Noise", "topic", scope)
    entry = SimpleNamespace(
        content="A memory that mentions recurring noise",
        confidence=0.8,
        categories=[],
        memory_type="knowledge",
        source_role=None,
        speaker_id=None,
        speaker_label=None,
        source_message_ids=[0],
        memory_date=None,
        reflection_salience=None,
        emotional_intensity=None,
        entities=[{"name": "Recurring Noise", "type": "topic"}],
    )

    class _Embed:
        async def embed(self, texts):
            return [[0.1] for _text in texts]

    service._llm_clients["embedding"] = _Embed()
    state = asyncio.run(service._memorize_categorize_items({
        "segment_plans": [{"resource_url": "memory://ignored", "entries": [entry], "segment_id": "segment-1"}],
        "modality": "conversation", "local_path": None,
        "store": store, "user": scope,
    }, {}))
    items = state["items"]

    assert len(items) == 1
    match = store.entity_repo.get_or_create("Recurring Noise", "topic", scope)
    assert (match is None) if ambiguous else (match.id == entity.id)
    assert len(store.entity_repo.list_all(scope)) == (2 if ambiguous else 1)
    assert store.triple_repo.get_edges_from(items[0].id, "mentions", where=scope) == []


def test_entity_delete_accepts_only_completely_unreferenced_extracted_rows():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "delete_user", "soul_id": "s"}
    orphan = store.entity_repo.create("Unused", "topic", scope)
    source = store.entity_repo.create("Source-bound", "person", scope, properties={"source_refs": ["source:1"]})
    relationship = store.entity_repo.create(
        "Declared", "person", scope, properties={"origin": "user_declared", "active": True}
    )
    mentioned = store.entity_repo.create("Mentioned", "place", scope)
    speaker = store.entity_repo.create("Speaker", "person", scope)
    dossier = store.entity_repo.create("Dossier", "topic", scope)
    item = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A memory", embedding=[0.1], user_data=scope
    )
    store.triple_repo.add(
        Triple(subject_id=item.id, subject_kind="memory", predicate="mentions", object_id=mentioned.id, object_kind="entity"),
        user_data=scope,
    )
    store.triple_repo.add(
        Triple(subject_id=mentioned.id, subject_kind="entity", predicate="evokes", object_id=orphan.id,
               object_kind="entity", valid_to=datetime.now(UTC)), user_data=scope,
    )
    store.memory_item_repo.create_item(
        memory_type="social",
        summary="Attributed",
        embedding=[0.1],
        user_data=scope,
        speaker_id=f"entity:{speaker.id}",
    )
    store.memory_category_repo.get_or_create_category(
        name="Anchored", description="", embedding=[0.1], user_data=scope, entity_id=dossier.id
    )

    for blocked in (source, relationship, mentioned, speaker, dossier):
        with pytest.raises(EntityActionConflictError):
            service.graph_delete_entity(blocked.id, where=scope)
    assert {entity.id for entity in store.entity_repo.list_all(scope)}.issuperset(
        {source.id, relationship.id, mentioned.id, speaker.id, dossier.id}
    )
    with store._sessions.session() as session:
        assert len(store.triple_repo.list_entity_references(mentioned.id, scope, session)) == 2

    service.graph_delete_entity(orphan.id, where=scope)
    assert store.entity_repo.list_by_ids({orphan.id}, scope) == []
    assert item.id in store.memory_item_repo.list_items(scope, include_embeddings=False)


@pytest.mark.parametrize("fail_delete", [False, True])
def test_entity_delete_cleans_hidden_links_atomically(monkeypatch, fail_delete):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    other_scope = {"user_id": "OtherOwner", "soul_id": "OtherSoul"}
    entity = store.entity_repo.create("Old association", "topic", scope)
    other = store.entity_repo.create("Other entity", "topic", scope)
    items = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary=f"Example {index}", embedding=[0.1], user_data=scope,
        speaker_id=f"entity:{entity.id}" if index in (1, 2) else None,
    ) for index in range(4)]
    for index in (0, 1, 2):
        store.triple_repo.add(Triple(
            subject_id=items[index].id, subject_kind="memory", predicate="mentions",
            object_id=entity.id, object_kind="entity",
            valid_to=datetime.now(UTC) if index == 0 else None,
        ), user_data=scope)
    store.triple_repo.add(Triple(
        subject_id=items[1].id, subject_kind="memory", predicate="superseded_by",
        object_id=items[3].id, object_kind="memory",
    ), user_data=scope)
    store.memory_item_repo.update_item(item_id=items[2].id, merged_into=items[3].id)
    assert service.graph_memory(items[3].id, where=scope)["entity_ids"] == [f"entity:{entity.id}"]
    with pytest.raises(EntityActionConflictError, match="Graph references"):
        service.graph_delete_entity(entity.id, where=scope)
    store.triple_repo.invalidate(items[3].id, "mentions", entity.id, scope)
    for subject, target in ((entity.id, other.id), (other.id, entity.id)):
        store.triple_repo.add(Triple(
            subject_id=subject, subject_kind="entity", predicate="evokes",
            object_id=target, object_kind="entity",
        ), user_data=scope)
    store.triple_repo.add(Triple(
        subject_id=entity.id, subject_kind="entity", predicate="mentions",
        object_id="foreign-memory", object_kind="memory",
    ), user_data=other_scope)
    with store._sessions.session() as session:
        before = store.triple_repo.list_entity_references(entity.id, scope, session)
    assert next(row for row in service.graph_atomic_entities(where=scope)["entities"] if row["id"] == entity.id)["orphan"]
    if fail_delete:
        def fail(*args, **kwargs):
            raise RuntimeError("delete failed")
        monkeypatch.setattr(store.entity_repo, "delete", fail)
        with pytest.raises(RuntimeError, match="delete failed"):
            service.graph_delete_entity(entity.id, where=scope)
    else:
        service.graph_delete_entity(entity.id, where=scope)
    assert bool(store.entity_repo.list_by_ids({entity.id}, scope)) == fail_delete
    with store._sessions.session() as session:
        remaining = store.triple_repo.list_entity_references(entity.id, scope, session)
        assert {edge.id for edge in remaining} == ({edge.id for edge in before} if fail_delete else set())
        assert len(store.triple_repo.list_entity_references(entity.id, other_scope, session)) == 1
    assert store.entity_repo.list_by_ids({other.id}, scope)
    assert len(store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)) == 4


@pytest.mark.parametrize("source_status, target_status, fail_merge, caller_session", [
    (source, target, False, False)
    for source in ("reviewed", "pending", "changed")
    for target in (None, "reviewed", "pending", "changed")
] + [("reviewed", "reviewed", True, False), ("reviewed", "reviewed", False, True), ("changed", "reviewed", False, True)])
def test_graph_merge_preserves_mentions_and_due_evidence(monkeypatch, source_status, target_status, fail_merge, caller_session):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    other_scope = {**scope, "soul_id": "OtherSoul"}
    source, target = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A fictional garden", embedding=[1.0], user_data=scope,
    ) for _ in range(2)]
    category = store.memory_category_repo.get_or_create_category(
        name="Garden", description="", embedding=[1.0], user_data=scope, kind="topic",
    )
    reviewed_at = datetime.now(UTC)
    for item, status in ((source, source_status), (target, target_status)):
        if status is None:
            continue
        relation = store.category_item_repo.link_item_category(item.id, category.id, scope)
        if status != "pending":
            with store._sessions.session() as session:
                store.category_item_repo.mark_reviewed(
                    category.id, {item.id}, scope, reviewed_at=reviewed_at + timedelta(seconds=1), session=session,
                )
                if status == "changed":
                    session.connection().exec_driver_sql(
                        "UPDATE category_items SET updated_at = ? WHERE id = ?",
                        ((reviewed_at + timedelta(seconds=2)).replace(tzinfo=None).isoformat(" "), relation.id),
                    )
                session.commit()
    before = {relation.item_id: relation for relation in store.category_item_repo.list_relations(scope)}
    entities = [store.entity_repo.create(name, "topic", scope) for name in ("Garden", "Meadow", "Past")]
    for item, entity, historical, edge_scope in (
        (source, entities[0], False, scope), (target, entities[0], False, scope),
        (source, entities[1], False, scope), (source, entities[2], True, scope),
        (source, entities[1], False, other_scope),
    ):
        store.triple_repo.add(Triple(
            subject_id=item.id, subject_kind="memory", predicate="mentions", object_id=entity.id,
            object_kind="entity", source_memory_id=item.id, valid_to=reviewed_at if historical else None,
        ), user_data=edge_scope)
    before_mentions = store.triple_repo.list_edges_for_memories({source.id, target.id}, ["mentions"], scope, current_only=False)
    monkeypatch.setattr(store.memory_item_repo, "_now", lambda: (reviewed_at + timedelta(seconds=3)).replace(tzinfo=None))
    if fail_merge:
        def fail(*args):
            raise RuntimeError("merge cleanup failed")
        monkeypatch.setattr(store.memory_item_repo, "_fts_delete", fail)
        with pytest.raises(RuntimeError, match="merge cleanup failed"):
            store.memory_item_repo.update_item(item_id=source.id, merged_into=target.id)
        assert store.memory_item_repo.get_item(source.id).merged_into is None
        assert {relation.item_id: relation for relation in store.category_item_repo.list_relations(scope)} == before
        assert store.triple_repo.list_edges_for_memories({source.id, target.id}, ["mentions"], scope, current_only=False) == before_mentions
        return
    if caller_session:
        with store._sessions.session() as session:
            model = store._sqla_models.CategoryItem
            held = session.exec(select(model).where(model.item_id == source.id)).first()
            store.category_item_repo.mark_reviewed(
                category.id, {source.id, target.id}, scope,
                reviewed_at=reviewed_at + timedelta(seconds=1), session=session,
            )
            assert held.updated_at.tzinfo is None and held.reviewed_at.tzinfo is UTC
            store.memory_item_repo.update_item(item_id=source.id, merged_into=target.id, session=session)
            session.commit()
    else:
        store.memory_item_repo.update_item(item_id=source.id, merged_into=target.id)

    relations = store.category_item_repo.list_relations(scope)
    assert [(relation.item_id, relation.category_id) for relation in relations] == [(target.id, category.id)]
    assert bool(service.list_due_dossiers(scope)) == (source_status != "reviewed" or target_status != "reviewed")
    if target_status is not None and source_status == "reviewed":
        assert relations[0].updated_at == before[target.id].updated_at
        assert relations[0].reviewed_at == before[target.id].reviewed_at
    assert set(service.graph_memory(target.id, where=scope)["entity_ids"]) == {f"entity:{entity.id}" for entity in entities[:2]}
    current = store.triple_repo.list_edges_for_memories({source.id, target.id}, ["mentions"], scope)
    assert {(edge.subject_id, edge.object_id) for edge in current} == {(target.id, entity.id) for entity in entities[:2]}
    assert len(current) == 2
    assert store.triple_repo.get_edges_from(source.id, "mentions", current_only=False, where=scope)[0].object_id == entities[2].id
    assert store.triple_repo.get_edges_from(source.id, "mentions", where=other_scope)[0].object_id == entities[1].id

    # Deleting merge history must not erase evidence now attached to the survivor.
    service.graph_delete_memory(source.id, where=scope)
    assert store.memory_item_repo.get_item(source.id) is None
    assert store.memory_item_repo.get_item(target.id) is not None
    assert store.triple_repo.get_edges_from(target.id, "mentions", where=scope) == current
    assert set(service.graph_memory(target.id, where=scope)["entity_ids"]) == {
        f"entity:{entity.id}" for entity in entities[:2]
    }
    seeds, _ = service._get_entity_seed_memory_ids([entities[1]], store, where=scope)
    assert seeds == [target.id]
    with pytest.raises(EntityActionConflictError, match="Graph references"):
        service.graph_delete_entity(entities[1].id, where=scope)
    assert store.triple_repo.get_edges_from(source.id, "mentions", where=other_scope)[0].object_id == entities[1].id
    service.graph_delete_memory(target.id, where=scope)
    assert store.triple_repo.list_edges_for_memories({source.id, target.id}, ["mentions"], scope, current_only=False) == []


def test_graph_atomic_canvas_source_includes_embeddings_and_category_tags():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m1": _item("m1", "First memory", now),
            "m2": _item("m2", "Linked memory", now),
        }),
        memory_category_repo=_Repo({
            "c1": SimpleNamespace(
                id="c1",
                name="Core",
                description="",
                summary="Core summary",
                embedding=[0.0, 1.0],
                created_at=now,
                updated_at=now,
            ),
            "c2": SimpleNamespace(
                id="c2",
                name="Alpha",
                description="",
                summary="Alpha summary",
                embedding=None,
                created_at=now,
                updated_at=now,
            ),
        }),
        category_item_repo=_Repo([
            SimpleNamespace(item_id="m1", category_id="c1"),
            SimpleNamespace(item_id="m1", category_id="c2"),
        ]),
        entity_repo=_Repo([SimpleNamespace(id="e1", name="Annie")]),
        triple_repo=_Triples(),
    )
    db.memory_item_repo.value["m1"].embedding = [1.0, 0.0]
    db.memory_item_repo.value["m2"].embedding = [0.9, 0.1]

    out = _Service(db).graph_atomic_canvas_source(limit=10)

    atoms = {atom["id"]: atom for atom in out["atoms"]}
    assert atoms["memory:m1"]["primary_tag"] == "Alpha"
    assert atoms["memory:m1"]["tag_ids"] == ["category:c2", "category:c1"]
    assert atoms["memory:m1"]["entity_ids"] == ["entity:e1"]
    assert atoms["memory:m1"]["entity_names"] == ["Annie"]
    assert "embedding" not in atoms["memory:m1"]
    assert np.frombuffer(
        base64.b64decode(atoms["memory:m1"]["embedding_f32_le_b64"]), dtype="<f4"
    ).tolist() == [1.0, 0.0]
    assert atoms["category:c1"]["primary_tag"] == "Core"
    assert atoms["category:c1"]["tag_ids"] == ["category:c1"]
    assert "embedding" not in atoms["category:c1"]
    assert np.frombuffer(
        base64.b64decode(atoms["category:c1"]["embedding_f32_le_b64"]), dtype="<f4"
    ).tolist() == [0.0, 1.0]
    assert atoms["category:c1"]["entity_ids"] == []
    assert atoms["category:c1"]["entity_names"] == []
    edges = {(edge["source"], edge["target"], edge["predicate"]): edge for edge in out["edges"]}
    assert edges[("memory:m1", "memory:m2", "causes")]["weight"] == 0.7
    assert edges[("memory:m1", "memory:m2", "similarity")]["weight"] == pytest.approx(0.9938837)
    assert db.memory_item_repo.list_canvas_items_calls == 1
    assert db.triple_repo.list_edges_for_memories_calls == 1
    assert set(out["timing_ms"]) == {"store", "taxonomy", "atoms", "graph", "similarity", "finalize", "total"}
    assert all(value >= 0 for value in out["timing_ms"].values())


def test_canvas_item_read_applies_scope_active_filter_order_and_limit():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "canvas_page", "soul_id": "s"}
    first = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="first",
        embedding=[1.0, 0.0],
        user_data=scope,
    )
    second = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="second",
        embedding=[0.0, 1.0],
        user_data=scope,
    )
    store.memory_item_repo.create_item(
        memory_type="episode",
        summary="other scope",
        embedding=[1.0, 1.0],
        user_data={"user_id": "canvas_page_other", "soul_id": "s"},
    )
    store.memory_item_repo.update_item(item_id=first.id, summary="first, updated")

    items, total = store.memory_item_repo.list_canvas_items(scope, limit=1)

    assert list(items) == [first.id]
    assert total == 2

    store.triple_repo.add(
        Triple(
            subject_id=first.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=second.id,
            object_kind="memory",
        ),
        user_data=scope,
    )
    items, total = store.memory_item_repo.list_canvas_items(scope, limit=1)
    assert list(items) == [second.id]
    assert total == 1


def test_graph_atomic_canvas_source_includes_category_similarity_edges():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({"m1": _item("m1", "First memory", now)}),
        memory_category_repo=_Repo({
            "c1": SimpleNamespace(
                id="c1",
                name="Core",
                description="",
                summary="Core summary",
                embedding=[0.99, 0.01],
                created_at=now,
                updated_at=now,
            ),
        }),
        category_item_repo=_Repo([]),
        entity_repo=_Repo([]),
        triple_repo=_Triples(),
    )
    db.memory_item_repo.value["m1"].embedding = [1.0, 0.0]

    out = _Service(db).graph_atomic_canvas_source(limit=10)

    assert any(
        {edge["source"], edge["target"]} == {"memory:m1", "category:c1"}
        and edge["predicate"] == "similarity"
        for edge in out["edges"]
    )


def test_graph_atomic_canvas_source_caps_similarity_edges_per_atom():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            f"m{i}": _item(f"m{i}", f"Memory {i}", now)
            for i in range(5)
        }),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        entity_repo=_Repo([]),
        triple_repo=_Triples(),
    )
    for i, item in enumerate(db.memory_item_repo.value.values()):
        item.embedding = [1.0, i / 100.0]

    out = _Service(db).graph_atomic_canvas_source(limit=10)

    counts: dict[str, int] = {}
    for edge in out["edges"]:
        if edge["predicate"] != "similarity":
            continue
        counts[edge["source"]] = counts.get(edge["source"], 0) + 1
        counts[edge["target"]] = counts.get(edge["target"], 0) + 1
    assert max(counts.values()) <= 3


def test_graph_atomic_canvas_source_filters_before_item_scan():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m1": _item("m1", "Visible memory", now),
            "m2": _item("m2", "Hidden memory", now),
            "m3": _item("m3", "Second visible memory", now),
        }),
        memory_category_repo=_Repo({
            "c1": SimpleNamespace(
                id="c1",
                name="Health",
                description="",
                summary="Health summary",
                embedding=[0.0, 1.0],
                created_at=now,
                updated_at=now,
            ),
            "c2": SimpleNamespace(
                id="c2",
                name="Hidden",
                description="",
                summary="Hidden summary",
                embedding=[1.0, 0.0],
                created_at=now,
                updated_at=now,
            ),
        }),
        category_item_repo=_Repo([
            SimpleNamespace(item_id="m1", category_id="c1"),
            SimpleNamespace(item_id="m2", category_id="c2"),
            SimpleNamespace(item_id="m3", category_id="c1"),
        ]),
        entity_repo=_Repo([]),
        triple_repo=_Triples(),
    )
    db.memory_item_repo.value["m1"].embedding = [1.0, 0.0]
    db.memory_item_repo.value["m2"].embedding = [0.9, 0.1]
    db.memory_item_repo.value["m3"].embedding = [0.95, 0.05]
    db.triple_repo.get_edges_from = lambda subject_id, predicate=None, where=None: [  # type: ignore[method-assign]
        SimpleNamespace(
            subject_id="m1",
            subject_kind="memory",
            predicate="mentions",
            object_kind="entity",
            object_id="e1",
        )
    ] if subject_id == "m1" and predicate == "mentions" else []
    db.entity_repo.value.append(SimpleNamespace(id="e1", name="Visible entity"))

    out = _Service(db).graph_atomic_canvas_source(
        limit=10,
        atom_ids={"memory:m1", "memory:m3", "category:c1", "memory:missing"},
    )

    assert {atom["id"] for atom in out["atoms"]} == {"memory:m1", "memory:m3", "category:c1"}
    assert all("memory:m2" not in {edge["source"], edge["target"]} for edge in out["edges"])
    assert any({edge["source"], edge["target"]} == {"memory:m1", "memory:m3"} for edge in out["edges"])
    assert db.memory_item_repo.list_items_calls == 0
    assert db.memory_item_repo.list_items_by_ids_calls == 1
    assert db.entity_repo.list_all_calls == 0
    assert db.entity_repo.list_by_ids_calls == 1
    assert next(atom for atom in out["atoms"] if atom["id"] == "memory:m1")["entity_names"] == ["Visible entity"]


def test_graph_atomic_canvas_source_rejects_cross_scope_atom_ids():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    own_scope = {"user_id": "canvas_scope_owner", "soul_id": "s"}
    other_scope = {"user_id": "canvas_scope_other", "soul_id": "s"}
    other = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="other scope memory",
        embedding=[1.0, 0.0],
        user_data=other_scope,
    )

    out = service.graph_atomic_canvas_source(
        where=own_scope,
        atom_ids={f"memory:{other.id}"},
    )

    assert out["atoms"] == []
    assert out["edges"] == []


def test_graph_atomic_neighborhood_is_seeded_by_memory():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m1": _item("m1", "First memory", now),
            "m2": _item("m2", "Linked memory", now),
        }),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        triple_repo=_Triples(),
    )

    graph = _Service(db).graph_atomic_neighborhood("memory:m1")

    assert graph is not None
    assert {node["id"] for node in graph["nodes"]} == {"memory:m1", "memory:m2"}
    assert graph["center_atom_id"] == "memory:m1"
    assert graph["edges"][0]["edge_type"] == "semantic"
    assert db.memory_item_repo.list_items_calls == 1
    assert db.memory_item_repo.list_items_by_ids_calls == 0


def test_graph_memory_fetches_single_memory_by_id():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({"m1": _item("m1", "First memory", now)}),
        memory_category_repo=_Repo({
            "c1": SimpleNamespace(id="c1", name="Core", description="", summary=None, created_at=now, updated_at=now),
        }),
        category_item_repo=_Repo([SimpleNamespace(item_id="m1", category_id="c1")]),
        entity_repo=_Repo([]),
        triple_repo=_Triples(),
    )

    node = _Service(db).graph_memory("memory:m1", where={"user_id": "u", "soul_id": "s"})

    assert node is not None
    assert node["id"] == "memory:m1"
    assert node["category_names"] == ["Core"]
    assert db.memory_item_repo.list_items_calls == 0
    assert db.memory_item_repo.list_items_by_ids_calls == 1


def test_graph_atomic_neighborhood_includes_similarity_neighbors():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m10": _item("m10", "First memory", now),
            "m11": _item("m11", "Similar memory", now),
            "m12": _item("m12", "Different memory", now),
        }),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        triple_repo=_Triples(),
    )
    db.memory_item_repo.value["m10"].embedding = [1.0, 0.0]
    db.memory_item_repo.value["m11"].embedding = [0.9, 0.1]
    db.memory_item_repo.value["m12"].embedding = [0.0, 1.0]

    graph = _Service(db).graph_atomic_neighborhood("memory:m10", min_similarity=0.7)

    assert graph is not None
    assert {node["id"] for node in graph["nodes"]} == {"memory:m10", "memory:m11"}
    assert graph["edges"] == [{
        "source_id": "memory:m10",
        "target_id": "memory:m11",
        "edge_type": "semantic",
        "strength": pytest.approx(0.9938837),
        "shared_tag_count": 0,
        "similarity_score": pytest.approx(0.9938837),
    }]
    assert db.memory_item_repo.list_items_calls == 1
    assert db.memory_item_repo.list_items_by_ids_calls == 0


def test_graph_atomic_neighborhood_honors_similarity_limit():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    items = {"m10": _item("m10", "Center memory", now)}
    items.update({f"m{idx}": _item(f"m{idx}", f"Similar memory {idx}", now) for idx in range(11, 18)})
    db = SimpleNamespace(
        memory_item_repo=_Repo(items),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        triple_repo=_Triples(),
    )
    for item in db.memory_item_repo.value.values():
        item.embedding = [1.0, 0.0]

    graph = _Service(db).graph_atomic_neighborhood("memory:m10", min_similarity=0.7, similarity_limit=6)

    assert graph is not None
    assert len(graph["nodes"]) == 7


def test_graph_atomic_similar_is_pure_similarity():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({
            "m1": _item("m1", "Center memory", now),
            "m2": _item("m2", "Triple only memory", now),
            "m3": _item("m3", "Similar memory", now),
            "m4": _item("m4", "Different memory", now),
        }),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        triple_repo=_Triples(),
    )
    db.memory_item_repo.value["m1"].embedding = [1.0, 0.0]
    db.memory_item_repo.value["m2"].embedding = [0.0, 1.0]
    db.memory_item_repo.value["m3"].embedding = [0.9, 0.1]
    db.memory_item_repo.value["m4"].embedding = [0.2, 0.8]

    nodes = _Service(db).graph_atomic_similar("memory:m1", min_similarity=0.7)

    assert nodes is not None
    assert [node["id"] for node in nodes] == ["memory:m3"]
    assert nodes[0]["similarity_score"] == pytest.approx(0.9938837)


def test_graph_atomic_similar_threads_scope_to_item_repo():
    now = datetime(2026, 7, 1, tzinfo=UTC)

    class _ScopedRepo(_Repo):
        def list_items(self, where=None, *, include_superseded=False, include_embeddings=True):
            self.list_items_calls += 1
            return {
                item_id: item
                for item_id, item in self.value.items()
                if item.user_id == where["user_id"] and item.soul_id == where["soul_id"]
            }

    items = {
        "m1": _item("m1", "Center memory", now),
        "m2": _item("m2", "In scope similar", now),
        "m3": _item("m3", "Out of scope similar", now),
    }
    for item in items.values():
        item.embedding = [1.0, 0.0]
        item.user_id = "u1"
        item.soul_id = "s1"
    items["m3"].user_id = "u2"
    db = SimpleNamespace(
        memory_item_repo=_ScopedRepo(items),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        triple_repo=_Triples(),
    )

    nodes = _Service(db).graph_atomic_similar("memory:m1", where={"user_id": "u1", "soul_id": "s1"})

    assert nodes is not None
    assert [node["id"] for node in nodes] == ["memory:m2"]


def test_graph_atomic_similar_handles_non_memory_and_missing():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    db = SimpleNamespace(
        memory_item_repo=_Repo({"m1": _item("m1", "Center memory", now)}),
        memory_category_repo=_Repo({}),
        category_item_repo=_Repo([]),
        triple_repo=_Triples(),
    )

    assert _Service(db).graph_atomic_similar("category:c1") == []
    assert _Service(db).graph_atomic_similar("entity:e1") == []
    assert _Service(db).graph_atomic_similar("memory:missing") is None


def test_graph_search_is_scoped_and_honors_since_days():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_search", "soul_id": "s"}
    store.memory_item_repo.create_item(
        memory_type="episode",
        summary="recent sushi memory",
        embedding=[1.0, 0.0],
        happened_at=datetime.now(UTC) - timedelta(days=1),
        user_data=scope,
    )
    old = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="old sushi memory",
        embedding=[1.0, 0.0],
        happened_at=datetime.now(UTC) - timedelta(days=30),
        user_data=scope,
    )
    other = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="other soul sushi memory",
        embedding=[1.0, 0.0],
        user_data={"user_id": "graph_search", "soul_id": "other"},
    )

    class _Embedder:
        async def embed(self, texts):
            assert texts == ["sushi"]
            return [[1.0, 0.0]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    out = asyncio.run(service.graph_search("sushi", where=scope, limit=10, since_days=7))
    ids = {node["memory_id"] for node in out["nodes"]}

    assert old.id not in ids
    assert other.id not in ids
    assert len(ids) == 1


def test_graph_search_requires_query():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )

    with pytest.raises(ValueError, match="query is required"):
        asyncio.run(service.graph_search(" ", where={"user_id": "u", "soul_id": "s"}))


@pytest.mark.parametrize("merged", [False, True])
def test_graph_search_exact_memory_reference_is_scoped_active_and_skips_embedding(merged):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "exact_ref", "soul_id": "s"}
    active = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Exact active memory",
        embedding=[1.0],
        user_data=scope,
    )
    inactive = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Old memory",
        embedding=[1.0],
        user_data=scope,
    )
    successor = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="New memory",
        embedding=[1.0],
        user_data=scope,
    )
    entity = store.entity_repo.create("Linked person", "person", scope)
    category = store.memory_category_repo.get_or_create_category(
        name="Linked dossier",
        description="Linked dossier",
        embedding=[1.0],
        user_data=scope,
    )
    service.graph_attach_entity(active.id, entity.id, where=scope)
    store.category_item_repo.link_item_category(active.id, category.id, scope)
    if merged:
        store.memory_item_repo.update_item(item_id=inactive.id, merged_into=successor.id)
    else:
        store.triple_repo.add(Triple(
            subject_id=inactive.id, subject_kind="memory", predicate="superseded_by",
            object_id=successor.id, object_kind="memory",
        ), user_data=scope)
    store.memory_item_repo.update_item(item_id=successor.id, merged_into=active.id)
    foreign = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Other scope", embedding=[1.0],
        user_data={**scope, "soul_id": "other"},
    )
    for target, valid_to in ((foreign, None), (active, datetime(2025, 1, 1, tzinfo=UTC))):
        store.triple_repo.add(Triple(
            subject_id=inactive.id, subject_kind="memory", predicate="superseded_by",
            object_id=target.id, object_kind="memory", valid_to=valid_to,
        ), user_data=scope)

    def _embedding_must_not_run(_ctx):
        raise AssertionError("exact memory-reference search must not embed")

    service._select_embedding_client = _embedding_must_not_run  # type: ignore[method-assign]
    service._get_database().memory_item_repo.list_items = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("exact memory-reference search must not scan the memory pool")
    )
    for query in (
        f"M{active.memory_ref}",
        f"m{active.memory_ref}",
        f"[M{active.memory_ref}]",
        f"[m{active.memory_ref}]",
    ):
        out = asyncio.run(service.graph_search(query, where=scope))
        assert [node["memory_id"] for node in out["nodes"]] == [active.id]
        assert "historical" not in out["nodes"][0]

    inactive_out = asyncio.run(service.graph_search(f"M{inactive.memory_ref}", where=scope))
    active_detail = service.graph_memory(f"memory:{active.id}", where=scope)
    assert active_detail["historical"] is False
    assert "successor_ids" not in active_detail
    for key in (inactive.id, f"memory:{inactive.id}", f"memory-ref:M{inactive.memory_ref}"):
        detail = service.graph_memory(key, where=scope)
        assert detail["id"] == f"memory:{inactive.id}"
        assert detail["memory_id"] == inactive.id
        assert detail["memory_ref"] == inactive.memory_ref
        assert detail["summary"] == inactive.summary
        assert detail["historical"] is True
        assert detail["successor_ids"] == [f"memory:{successor.id}"]
        assert detail["successor_refs"] == {f"memory:{successor.id}": f"[M{successor.memory_ref}]"}
    assert service.graph_memory(f"M{inactive.memory_ref}", where=scope) is None
    assert service.graph_memory(
        f"memory-ref:M{inactive.memory_ref}", where={"user_id": "empty_scope", "soul_id": "s"},
    ) is None
    assert service.graph_memory(
        f"memory:{inactive.id}", where={"user_id": "empty_scope", "soul_id": "s"},
    ) is None
    assert asyncio.run(service.graph_update_memory_summary(
        inactive.id, summary="Rewritten history", where=scope, expected_summary=inactive.summary,
    )) is None
    assert service.graph_approve_memory(inactive.id, where=scope, expected_summary=inactive.summary) is None
    assert service.graph_attach_entity(inactive.id, entity.id, where=scope) is None
    assert service.graph_detach_entity(inactive.id, entity.id, where=scope) is None
    entity_excluded_out = asyncio.run(
        service.graph_search(f"M{active.memory_ref}", where=scope, exclude_entity_id=entity.id)
    )
    store.entity_repo.update(entity.id, where=scope, property_updates={"ignored": True})
    ignored_entity_excluded_out = asyncio.run(
        service.graph_search(f"M{active.memory_ref}", where=scope, exclude_entity_id=entity.id)
    )
    category_excluded_out = asyncio.run(
        service.graph_search(f"M{active.memory_ref}", where=scope, exclude_category_id=category.id)
    )
    other_scope_out = asyncio.run(
        service.graph_search(f"M{active.memory_ref}", where={"user_id": "empty_scope", "soul_id": "s"})
    )
    assert inactive_out["nodes"] == []
    assert entity_excluded_out["nodes"] == []
    assert ignored_entity_excluded_out["nodes"] == []
    assert category_excluded_out["nodes"] == []
    assert other_scope_out["nodes"] == []


def test_graph_search_memory_only_excludes_linked_items_before_limit():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "curation_search", "soul_id": "s"}
    entity = store.entity_repo.create("Person", "person", scope)
    category = store.memory_category_repo.get_or_create_category(
        name="Needle dossier",
        description="Needle category",
        embedding=[1.0],
        user_data=scope,
    )
    linked = []
    # At limit=8, 40 concise exclusions fill the old 3x window; the longer visible row ranks last.
    for index in range(40):
        item = store.memory_item_repo.create_item(
            memory_type="knowledge",
            summary=f"Needle linked memory {index}",
            embedding=[1.0],
            user_data=scope,
        )
        service.graph_attach_entity(item.id, entity.id, where=scope)
        linked.append(item)
    dossier_member = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Needle dossier member",
        embedding=[1.0],
        user_data=scope,
    )
    store.category_item_repo.link_item_category(dossier_member.id, category.id, scope)
    visible = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Needle visible literal with enough extra words to rank below concise linked matches",
        embedding=[1.0],
        user_data=scope,
    )

    out = asyncio.run(
        service.graph_search(
            "needle",
            where=scope,
            mode="keyword",
            limit=8,
            memory_only=True,
            exclude_entity_id=entity.id,
            exclude_category_id=f"category:{category.id}",
        )
    )

    assert [node["memory_id"] for node in out["nodes"]] == [visible.id]
    assert all(node["kind"] == "memory" for node in out["nodes"])
    with pytest.raises(ValueError, match="excluded entity"):
        asyncio.run(service.graph_search("needle", where=scope, exclude_entity_id="missing"))
    with pytest.raises(ValueError, match="excluded category"):
        asyncio.run(service.graph_search("needle", where=scope, exclude_category_id="missing"))


def test_graph_search_drops_unrelated_vector_only_hits():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    scope = {"user_id": "graph_search", "soul_id": "s"}
    service._get_database().memory_item_repo.create_item(
        memory_type="episode",
        summary="totally unrelated",
        embedding=[-1.0, 0.0],
        user_data=scope,
    )

    class _Embedder:
        async def embed(self, texts):
            return [[1.0, 0.0]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    out = asyncio.run(service.graph_search("sushi", where=scope, limit=5))
    assert out["nodes"] == []


@pytest.mark.parametrize("mode", ["keyword", "semantic", "hybrid"])
def test_graph_search_threshold_filters_only_cosine_hits(mode):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "threshold_owner", "soul_id": "threshold_soul"}
    items = {
        name: store.memory_item_repo.create_item(
            memory_type="knowledge", summary=summary, embedding=embedding, user_data=scope,
        )
        for name, summary, embedding in [
            ("high", "Meaningful vector evidence", [0.8, 0.6]),
            ("low", "Weak vector evidence", [0.2, 0.98]),
            ("lexical", "needle", [-1.0, 0.0]),
            ("lexical_long", "needle with enough extra words to rank second", [-1.0, 0.0]),
        ]
    }
    categories = {
        name: store.memory_category_repo.get_or_create_category(
            name=title, description="", embedding=embedding, user_data=scope,
        )
        for name, title, embedding in [
            ("high", "Meaningful category", [0.8, 0.6]),
            ("low", "Weak category", [0.2, 0.98]),
            ("lexical", "needle category", [-1.0, 0.0]),
        ]
    }
    embed_calls = []

    class _Embedder:
        async def embed(self, texts):
            embed_calls.append(texts)
            return [[1.0, 0.0]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]
    baseline = asyncio.run(service.graph_search("needle", where=scope, mode=mode, limit=20))
    explicit_default = asyncio.run(
        service.graph_search("needle", where=scope, mode=mode, limit=20, threshold=None)
    )
    filtered = asyncio.run(
        service.graph_search("needle", where=scope, mode=mode, limit=20, threshold=0.75)
    )
    assert explicit_default == baseline
    expected = {
        "keyword": {"lexical", "lexical_long"},
        "semantic": {"high"},
        "hybrid": {"high", "lexical", "lexical_long"},
    }[mode]
    assert {node["id"] for node in filtered["nodes"]} == (
        {f"memory:{items[name].id}" for name in expected}
        | {f"category:{categories[name].id}" for name in expected if name in categories}
    )
    if mode == "keyword":
        assert filtered == baseline
        assert embed_calls == []
    else:
        assert f"memory:{items['low'].id}" in {node["id"] for node in baseline["nodes"]}
        assert f"category:{categories['low'].id}" in {node["id"] for node in baseline["nodes"]}
    if mode in {"keyword", "hybrid"}:
        lexical = next(node for node in filtered["nodes"] if node["id"] == f"memory:{items['lexical_long'].id}")
        assert lexical["score"] < 0.75

    calls_before_exact = len(embed_calls)
    exact = asyncio.run(service.graph_search(
        service.format_memory_ref(items["low"]), where=scope, mode=mode, threshold=1.0,
    ))
    assert [node["memory_id"] for node in exact["nodes"]] == [items["low"].id]
    assert len(embed_calls) == calls_before_exact


def test_graph_search_mode_controls_keyword_vs_semantic():
    now = datetime(2026, 7, 1, tzinfo=UTC)
    item = _item("m1", "sushi keyword", now)
    item.embedding = [-1.0, 0.0]

    class _MemoryRepo(_Repo):
        def fts_search_items(self, query, limit, pool_ids=None):
            return [("m1", 1.0)]

    service = _Service(
        SimpleNamespace(
            memory_item_repo=_MemoryRepo({"m1": item}),
            memory_category_repo=_Repo({}),
            category_item_repo=_Repo([]),
        )
    )

    embed_calls = []

    class _Embedder:
        async def embed(self, texts):
            embed_calls.append(texts)
            assert texts == ["sushi"]
            return [[1.0, 0.0]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    keyword = asyncio.run(service.graph_search("sushi", mode="keyword", limit=25))
    assert embed_calls == []
    semantic = asyncio.run(service.graph_search("sushi", mode="semantic", limit=25))

    assert [node["summary"] for node in keyword["nodes"]] == ["sushi keyword"]
    assert keyword["limit"] == 25
    assert semantic["nodes"] == []
    assert semantic["limit"] == 20
    assert embed_calls == [["sushi"]]


def test_fts_search_chunks_large_filtered_pool():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    rows = [(f"memory-{index}", "needle", "knowledge") for index in range(1100)]
    with store._sessions.engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO memory_items_fts(item_id, summary, memory_type) VALUES (?, ?, ?)",
            rows,
        )

    hits = store.memory_item_repo.fts_search_items(
        "needle",
        1100,
        pool_ids={row[0] for row in rows},
    )

    assert len(hits) == 1100


def test_graph_search_semantic_includes_categories():
    now = datetime(2026, 7, 1, tzinfo=UTC)

    class _MemoryRepo(_Repo):
        def fts_search_items(self, query, limit, pool_ids=None):
            return []

    service = _Service(
        SimpleNamespace(
            memory_item_repo=_MemoryRepo({}),
            memory_category_repo=_Repo({
                "c1": SimpleNamespace(
                    id="c1",
                    name="Sushi",
                    description="",
                    summary="fish rice",
                    embedding=[1.0, 0.0],
                    approved_summary="fish rice",
                    created_at=now,
                    updated_at=now,
                )
            }),
            category_item_repo=_Repo([]),
        )
    )

    class _Embedder:
        async def embed(self, texts):
            assert texts == ["sushi"]
            return [[1.0, 0.0]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    out = asyncio.run(service.graph_search("sushi", mode="semantic"))
    assert [node["id"] for node in out["nodes"]] == ["category:c1"]


def test_reclassify_profile_preserves_source_and_links():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "reader", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="profile", summary="The atlas describes a harbor.", embedding=[0.1], user_data=scope,
        source_role="user", speaker_id="user:reader", speaker_label="Reader", source_message_ids=[4],
    )
    entity = store.entity_repo.create("Harbor", "place", scope)
    service.graph_attach_entity(item.id, entity.id, where=scope)
    before = service.graph_memory(item.id, where=scope)
    after = asyncio.run(service.graph_update_memory_summary(item.id, memory_type="knowledge", where=scope))
    assert after["memory_type"] == "knowledge"
    assert after == {**before, "updated_at": after["updated_at"], "memory_type": "knowledge"}
    assert after["speaker_label"] == "Reader" and after["entity_ids"] == [f"entity:{entity.id}"]
    assert store.memory_item_repo.get_item(item.id).source_message_ids == [4]
    special = store.memory_item_repo.create_item(
        memory_type="reflection", summary="A reflection", embedding=[0.1], user_data=scope,
    )
    with pytest.raises(ValueError, match="only ordinary"):
        asyncio.run(service.graph_update_memory_summary(special.id, memory_type="knowledge", where=scope))
    with pytest.raises(ValueError, match="source edits"):
        asyncio.run(service.graph_update_memory_summary(special.id, source_role="user", where=scope))


def test_corrected_speaker_follows_merge_and_lost_target_cancels_combined_edit():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "reader", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A harbor fact", embedding=[0.1], user_data=scope,
    )
    guest = store.entity_repo.create("Guest", "person", scope)
    keeper = store.entity_repo.create("Guest Alias", "person", scope)
    source = f"entity:{guest.id}"
    named = asyncio.run(service.graph_update_memory_summary(
        item.id, source_role="entity", source_entity_id=source, where=scope,
    ))
    pending = service.graph_list_pending(where=scope)["items"][0]
    assert pending["speaker_label"] == "Guest" and pending["source_role"] == "entity"
    with pytest.raises(EntityActionConflictError, match="Speaker memories"):
        service.graph_delete_entity(guest.id, where=scope)
    service.graph_merge_entities(keeper.id, guest.id, where=scope)
    merged = service.graph_memory(item.id, where=scope)
    assert merged["updated_at"] != named["updated_at"]
    assert merged["speaker_id"] == f"entity:{keeper.id}" and merged["speaker_label"] == "Guest"
    with pytest.raises(ValueError, match="missing or ignored"):
        asyncio.run(service.graph_update_memory_summary(
            item.id, source_role="peer", source_entity_id=source, memory_type="social", approved=True, where=scope,
        ))
    assert service.graph_memory(item.id, where=scope) == merged


@pytest.mark.parametrize("current", [True, False])
def test_graph_update_memory_summary_embeds_before_history_update(monkeypatch, tmp_path, current):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_edit", "soul_id": "s"}
    if not current:
        with store._sessions.engine.begin() as conn:
            conn.exec_driver_sql("INSERT INTO atomic_reflection_spans VALUES ('graph_edit','s','2025-01-01')")
    item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="old summary",
        embedding=[0.1],
        user_data=scope,
        segment_id="old-segment",
        extra={"episode_summary": "Original reflection text", "episode_item_title": "Routine"},
    )
    dossier = store.memory_category_repo.get_or_create_category(
        name="Routine", description="A routine",
        embedding=[0.1], user_data=scope, kind="topic",
    )
    dossier = store.memory_category_repo.update_category(
        category_id=dossier.id, summary=f"## Routine\nOld fact [M{item.memory_ref}].",
    )
    relation = store.category_item_repo.link_item_category(item.id, dossier.id, scope)
    with store._sessions.session() as session:
        store.category_item_repo.mark_reviewed(
            dossier.id, {item.id}, scope, reviewed_at=relation.updated_at, session=session,
        )
        session.commit()
    assert service.list_due_dossiers(scope) == []

    class _Embedder:
        async def embed(self, texts):
            assert texts == ["new summary"]
            return [[0.9, 0.8]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    dated = asyncio.run(service.graph_update_memory_summary(
        item.id, day=datetime(2024, 2, 29).date(), where=scope, expected_summary=item.summary,
    ))
    assert dated["happened_at"][:10] == "2024-02-29"
    assert dated["dossier_usages"][0]["cited"] and dated["memory_ref"] == item.memory_ref
    assert store.memory_item_repo.get_item(item.id).embedding == pytest.approx([0.1])
    assert bool(service.list_due_dossiers(scope)) is current
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT count(*) FROM memory_item_edit_history").scalar() == 0

    retyped = asyncio.run(service.graph_update_memory_summary(item.id, memory_type="knowledge", where=scope))
    assert retyped["memory_type"] == "knowledge"
    assert retyped["dossier_usages"] == dated["dossier_usages"]
    assert bool(service.list_due_dossiers(scope)) is current
    assert store.memory_item_repo.get_item(item.id).extra["episode_summary"] == "Original reflection text"
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT memory_type FROM memory_items_fts WHERE item_id=?", (item.id,)).scalar() == "knowledge"

    updated = asyncio.run(
        service.graph_update_memory_summary(f"memory:{item.id}", summary=" new summary ", where=scope)
    )
    assert updated["happened_at"] == dated["happened_at"]
    saved = store.memory_item_repo.get_item(item.id)
    assert updated["summary"] == "new summary"
    assert "episode_summary" not in saved.extra
    assert saved.extra["episode_item_title"] == "Routine"
    assert saved.summary == "new summary"
    assert saved.embedding == pytest.approx([0.9, 0.8])
    assert [row.id for row in service.list_due_dossiers(scope)] == ([dossier.id] if current else [])
    assert service.list_due_dossiers(scope, segment_ids=["current-segment"]) == []
    assert [row.id for row in service.list_due_dossiers(
        scope, segment_ids=["current-segment"], include_reviewed_changes=True,
    )] == ([dossier.id] if current else [])
    assert service.list_due_dossiers(
        scope, segment_ids=["current-segment"], include_reviewed_changes=True,
        excluded_segment_ids=["old-segment"],
    ) == []
    assert store.memory_category_repo.list_categories(scope)[dossier.id].summary == dossier.summary
    corrected_relation = store.category_item_repo.list_relations({**scope, "item_id": item.id})[0]
    assert corrected_relation.atomic_pending is current
    assert corrected_relation.updated_at == relation.updated_at
    assert corrected_relation.reviewed_at == relation.updated_at
    with store._sessions.engine.connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT summary_before, summary_after, scope_json FROM memory_item_edit_history"
        ).fetchone()
    assert row == ("old summary", "new summary", '{"soul_id": "s", "user_id": "graph_edit"}')
    service._select_embedding_client = lambda _ctx: pytest.fail("unchanged text must not embed")
    asyncio.run(service.graph_update_memory_summary(item.id, memory_type="episode", where=scope))
    assert "episode_summary" not in store.memory_item_repo.get_item(item.id).extra
    asyncio.run(service.graph_update_memory_summary(item.id, summary="new summary", where=scope, approved=True))
    assert store.category_item_repo.list_relations({**scope, "item_id": item.id})[0] == corrected_relation
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("from_chat", "role"), [
    (False, "user"), (True, "user"), (True, "soul"), (True, None),
    (True, "peer"), (True, "entity"), (True, "environment"),
])
def test_graph_create_memory_preserves_exact_text_and_sets_review_state(from_chat, role):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "Manual--User", "soul_id": "Manual Soul"}
    exact_text = "  The user wrote this memory exactly.\n"

    calls = []

    class _Embedder:
        async def embed(self, texts):
            calls.append(texts)
            return [[0.4, 0.6] for _ in texts]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    if from_chat:
        node = asyncio.run(service.graph_create_chat_memory(
            exact_text, where=scope, memory_type="profile", source_role=role,
        ))
    else:
        node = asyncio.run(service.graph_create_manual_memory(exact_text, where=scope))
    item = store.memory_item_repo.list_items(scope)[node["memory_id"]]

    assert service.graph_memory(node["id"], where=scope, include_ignored_mentions=True) == node
    assert node["summary"] == exact_text
    assert item.memory_type == ("profile" if from_chat else "knowledge")
    assert item.source_role == role
    assert item.speaker_label == (scope[f"{role}_id"] if role in {"user", "soul"} else None)
    assert item.happened_at is None
    assert item.embedding == pytest.approx([0.4, 0.6])
    assert (item.approved_at is None) == from_chat
    assert calls[-1] == [exact_text]
    service.require_dossier_cutover_ready(scope)
    assert store.memory_item_repo.list_items({"user_id": "someone_else", "soul_id": "Manual Soul"}) == {}
    if role in {"user", "soul"}:
        messages = [{"role": "assistant" if role == "soul" else "user", "name": "Fictional Display Name"}]
        speaker_map = service._build_speaker_map(messages, scope)
        correction = StructuredMemoryEntry(
            item.memory_type, "A fictional correction.", [], role, None, [0], None,
        )
        correction = service._attribute_memory(correction, speaker_map)
        expected_id = {"user": "user:manual_user", "soul": "soul:manual_soul"}[role]
        assert item.speaker_id == correction.speaker_id == expected_id
    else:
        assert item.speaker_id is None


def test_graph_create_manual_memory_rolls_back_failed_approval_and_retries(monkeypatch):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "Fictional User", "soul_id": "Fictional Soul"}

    class _Embedder:
        async def embed(self, texts):
            return [[0.2, 0.8] for _ in texts]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]
    approve = store.memory_item_repo.approve_item
    monkeypatch.setattr(
        store.memory_item_repo,
        "approve_item",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("approval failed")),
    )

    with pytest.raises(RuntimeError, match="approval failed"):
        asyncio.run(service.graph_create_manual_memory("Exact memory", where=scope))

    assert store.memory_item_repo.list_items(scope) == {}
    service.require_dossier_cutover_ready(scope)
    monkeypatch.setattr(store.memory_item_repo, "approve_item", approve)
    node = asyncio.run(service.graph_create_manual_memory("Exact memory", where=scope))
    assert list(store.memory_item_repo.list_items(scope)) == [node["memory_id"]]


def test_graph_create_manual_memory_rejects_empty_text_without_embedding():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    service._select_embedding_client = lambda _ctx: pytest.fail("empty text must not embed")  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="text is required"):
        asyncio.run(service.graph_create_manual_memory(" \n ", where={"user_id": "u", "soul_id": "s"}))


def test_graph_update_memory_summary_embed_failure_leaves_memory_unchanged():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_edit_fail", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="old summary",
        embedding=[0.1],
        user_data=scope,
    )

    class _Embedder:
        async def embed(self, texts):
            raise RuntimeError("embed failed")

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    with pytest.raises(RuntimeError):
        asyncio.run(service.graph_update_memory_summary(item.id, summary="new summary", where=scope))

    saved = store.memory_item_repo.get_item(item.id)
    assert saved.summary == "old summary"
    assert saved.embedding == pytest.approx([0.1])
    with store._sessions.engine.connect() as conn:
        count = conn.exec_driver_sql("SELECT COUNT(*) FROM memory_item_edit_history").scalar()
    assert count == 0


def test_graph_update_memory_summary_stripped_noop_skips_embed_and_history():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_edit_noop", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="same summary ",
        embedding=[0.1],
        user_data=scope,
    )

    class _Embedder:
        async def embed(self, texts):
            raise AssertionError("noop edit should not embed")

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    updated = asyncio.run(service.graph_update_memory_summary(item.id, summary="same summary", where=scope))

    assert updated["summary"] == "same summary "
    with store._sessions.engine.connect() as conn:
        count = conn.exec_driver_sql("SELECT COUNT(*) FROM memory_item_edit_history").scalar()
    assert count == 0


def test_memory_mutations_reject_stale_summary_without_side_effects():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "stale_memory", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="episode", summary="current", embedding=[0.1], user_data=scope
    )
    service._select_embedding_client = lambda _ctx: pytest.fail("stale edit must not embed")  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="summary_snapshot_stale"):
        asyncio.run(
            service.graph_update_memory_summary(
                item.id,
                summary="replacement",
                where=scope,
                approved=True,
                expected_summary="old",
            )
        )
    with pytest.raises(ValueError, match="summary_snapshot_stale"):
        service.graph_approve_memory(item.id, where=scope, expected_summary="old")
    with pytest.raises(ValueError, match="summary_snapshot_stale"):
        service.graph_delete_memory(item.id, where=scope, expected_summary="old")

    saved = store.memory_item_repo.list_items_by_ids({item.id}, scope, include_embeddings=True)[item.id]
    assert saved.summary == "current"
    assert saved.embedding == pytest.approx([0.1])
    assert saved.approved_at is None
    assert saved.updated_at == item.updated_at
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM memory_item_edit_history").scalar() == 0


def test_graph_update_memory_summary_rechecks_baseline_after_embedding():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "racing_memory", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="episode", summary="original", embedding=[0.1], user_data=scope
    )

    class _Embedder:
        async def embed(self, _texts):
            with store._sessions.session() as session, session.begin():
                store.memory_item_repo.update_summary_with_history(
                    item_id=item.id, summary="external edit", embedding=[0.2], where=scope, session=session,
                )
            return [[0.9]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="summary_snapshot_stale"):
        asyncio.run(
            service.graph_update_memory_summary(
                item.id,
                summary="local edit",
                where=scope,
                expected_summary="original",
            )
        )

    saved = store.memory_item_repo.list_items_by_ids({item.id}, scope, include_embeddings=True)[item.id]
    assert saved.summary == "external edit"
    assert saved.embedding == pytest.approx([0.2])
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM memory_item_edit_history").scalar() == 1


def test_graph_pending_and_memory_approval_semantics():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "pending_memory", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="approved memory",
        embedding=[0.1],
        user_data=scope,
    )
    original_updated_at = item.updated_at
    store.memory_item_repo.approve_item(item.id, where=scope)

    assert service.graph_list_pending(where=scope)["items"] == []
    approved = store.memory_item_repo.list_items_by_ids({item.id}, scope)[item.id]
    assert approved.approved_at is not None
    assert approved.updated_at == original_updated_at
    approved_again = store.memory_item_repo.approve_item(item.id, where=scope)
    assert approved_again.approved_at == approved.approved_at

    class _Embedder:
        async def embed(self, texts):
            return [[0.2]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    # Soul edit (approved=False) re-opens approval.
    asyncio.run(service.graph_update_memory_summary(
        item.id, summary="soul edit", where=scope, edited_by="atomic:agent",
    ))
    pending = service.graph_list_pending(where=scope)["items"]
    assert [node["memory_id"] for node in pending] == [item.id]
    assert pending[0]["approved_at"] is None
    assert pending[0]["previous_summary"] == item.summary
    assert pending[0]["summary"] == "soul edit"

    service.graph_approve_memory(item.id, where=scope)
    assert service.graph_list_pending(where=scope)["items"] == []
    reapproved = store.memory_item_repo.list_items_by_ids({item.id}, scope)[item.id]
    assert reapproved.approved_at is not None

    # Human "Save" on an approved item keeps the original approval stamp.
    asyncio.run(
        service.graph_update_memory_summary(item.id, summary="human edit", where=scope, approved=True)
    )
    edited = store.memory_item_repo.list_items_by_ids({item.id}, scope)[item.id]
    assert edited.approved_at == reapproved.approved_at
    assert service.graph_list_pending(where=scope)["items"] == []

    # Human "Save + approve" on a pending item stamps it.
    asyncio.run(service.graph_update_memory_summary(item.id, summary="soul edit 2", where=scope))
    assert service.graph_list_pending(where=scope)["items"] != []
    asyncio.run(
        service.graph_update_memory_summary(item.id, summary="human fix", where=scope, approved=True)
    )
    fixed = store.memory_item_repo.list_items_by_ids({item.id}, scope)[item.id]
    assert fixed.approved_at is not None
    assert service.graph_list_pending(where=scope)["items"] == []


def test_category_approval_does_not_touch_updated_at():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "pending_category", "soul_id": "s"}
    category = store.memory_category_repo.get_or_create_category(
        name="Identity",
        description="",
        embedding=[0.1],
        user_data=scope,
        kind="topic",
    )
    category = store.memory_category_repo.update_category(category_id=category.id, summary="new summary")
    original_updated_at = category.updated_at

    approved = store.memory_category_repo.approve_category_summary(category.id, where=scope)

    assert approved.approved_summary == "new summary"
    assert approved.approved_description == ""
    assert approved.updated_at == original_updated_at


def test_pending_dossier_requires_prose_and_tracks_description():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "pending_pair", "soul_id": "s"}
    category = store.memory_category_repo.get_or_create_category(
        name="Daily Life",
        description="A personal brief.",
        embedding=[0.1],
        user_data=scope,
        kind="topic",
    )
    assert service.graph_list_pending(where=scope)["categories"] == []

    def detail():
        return service.graph_memory(f"category:{category.id}", where=scope)

    assert detail()["summary"] == "A personal brief."
    assert detail()["pending"] is False
    category = store.memory_category_repo.update_category(
        category_id=category.id,
        summary="A fuller account.",
    )
    pending = service.graph_list_pending(where=scope)["categories"]
    assert pending[0]["pending"] is detail()["pending"] is True
    assert pending[0]["description"] == "A personal brief."
    assert pending[0]["approved_description"] is None

    approved = store.memory_category_repo.approve_category_summary(category.id, where=scope)
    assert approved.approved_description == approved.description
    assert detail()["pending"] is False
    assert service.graph_list_pending(where=scope)["categories"] == []

    legacy = store.memory_category_repo.get_or_create_category(
        name="Legacy",
        description="Original brief.",
        embedding=[0.2],
        user_data=scope,
    )
    store.memory_category_repo.update_category(category_id=legacy.id, summary="Approved prose.")
    store.memory_category_repo.approve_category_summary(legacy.id, where=scope)
    store.memory_category_repo.update_category(
        category_id=legacy.id,
        description="Unapproved legacy brief.",
    )
    assert service.graph_list_pending(where=scope)["categories"] == []


def test_category_graph_projection_exposes_canonical_dossier_state():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "reader", "soul_id": "companion"}
    item = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="They built a tiny observatory together.",
        embedding=[0.1],
        user_data=scope,
    )
    active = store.memory_category_repo.get_or_create_category(
        name="Shared Wonder",
        description="How curiosity becomes a shared language.",
        embedding=[0.2],
        user_data=scope,
        kind="topic",
        last_evidence_at=item.created_at,
        last_revised_at=item.created_at,
    )
    active = store.memory_category_repo.update_category(
        category_id=active.id,
        summary=f"I treasure our little observatory {service.format_memory_ref(item)} and [M999].",
        where=scope,
    )
    store.category_item_repo.link_item_category(item.id, active.id, scope)
    inactive = store.memory_category_repo.get_or_create_category(
        name="Someday Adventures",
        description="Places we might wander next.",
        embedding=[0.3],
        user_data=scope,
        kind="goal",
    )
    soul_anchor = store.memory_category_repo.get_or_create_category(
        name="companion",
        description="The companion's unfolding self.",
        embedding=[0.4],
        user_data=scope,
        kind="lore",
        anchor_role="soul",
    )

    active_node = service.graph_memory(f"category:{active.id}", where=scope)
    inactive_node = service.graph_memory(f"category:{inactive.id}", where=scope)
    anchor_node = service.graph_memory(f"category:{soul_anchor.id}", where=scope)

    assert active_node is not None
    assert active_node["kind"] == "category"
    assert active_node["category_kind"] == "topic"
    assert active_node["active"] is True
    assert active_node["description"] == active.description
    assert datetime.fromisoformat(active_node["last_evidence_at"]).replace(tzinfo=UTC) == item.created_at
    assert active_node["citations"] == [{
        "ref": service.format_memory_ref(item),
        "memory_id": item.id,
        "summary": item.summary,
    }]
    assert active_node["members"] == [{
        "id": f"memory:{item.id}",
        "memory_id": item.id,
        "memory_ref": service.format_memory_ref(item),
        "summary": item.summary,
        "memory_type": "knowledge",
        "happened_at": None,
        "created_at": item.created_at.isoformat(),
        "status": "Active",
        "cited": True,
    }]
    assert inactive_node is not None and inactive_node["active"] is False
    assert anchor_node is not None
    assert anchor_node["category_kind"] == "lore"
    assert anchor_node["anchor_role"] == "soul"
    assert anchor_node["active"] is True

    tags = {tag["id"]: tag for tag in service.graph_atomic_tags(where=scope)}
    assert tags[f"category:{active.id}"]["category_kind"] == "topic"
    assert tags[f"category:{inactive.id}"]["active"] is False

    atoms = {atom["id"]: atom for atom in service.graph_atomic_atoms(where=scope, limit=20)["atoms"]}
    assert atoms[f"category:{active.id}"]["citations"] == active_node["citations"]
    assert atoms[f"category:{active.id}"]["active"] is True
    assert "members" not in atoms[f"category:{active.id}"]

    pending = {category["id"]: category for category in service.graph_list_pending(where=scope)["categories"]}
    assert pending[f"category:{active.id}"]["category_kind"] == "topic"


@pytest.mark.parametrize("segment", [None, "previous-segment"])
def test_atomic_filing_tracks_the_experience_day_not_save_time(segment):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service.database
    scope = {"user_id": "owner", "soul_id": "fictional"}
    category = store.memory_category_repo.get_or_create_category(
        name="Workshop", description="Workshop", embedding=[0.1], user_data=scope, kind="topic",
    )
    item = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="A new bench", embedding=[0.1], user_data=scope, segment_id=segment,
    )
    def file():
        _review_category_membership(service, category.id, item.id, attached=True,
                                    expected_displayed_summary="Workshop", where=scope)

    file()
    assert not service.list_due_dossiers(scope)
    with store._sessions.engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO atomic_reflection_spans VALUES ('owner','fictional','2025-01-02')")
    for day, due in [(1, False), (2, True), (3, True), (1, False)]:
        asyncio.run(service.graph_update_memory_summary(item.id, day=datetime(2025, 1, day).date(), where=scope))
        file()
        assert bool(service.list_due_dossiers(scope, segment_ids=["new"], include_reviewed_changes=True)) is due
        assert bool(store.memory_item_repo.get_item(item.id).extra.get("atomic_pending")) is due
    assert store.memory_item_repo.get_item(item.id).approved_at is None
    asyncio.run(service.graph_update_memory_summary(item.id, day=datetime(2025, 1, 2).date(), where=scope))
    _review_category_membership(service, category.id, item.id, attached=False,
                                expected_displayed_summary="Workshop", where=scope)
    file()
    assert service.list_due_dossiers(scope, segment_ids=["next"], include_reviewed_changes=True)


@pytest.mark.parametrize("pending", ["progression", "merge"])
def test_redating_does_not_consume_independent_review(pending):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service.database
    scope = {"user_id": "owner", "soul_id": "fictional"}
    first, later = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary=label, embedding=[0.1], user_data=scope,
        happened_at=datetime(2025, 1, 1),
    ) for label in ("Garden", "Orchard")]
    category = store.memory_category_repo.get_or_create_category(
        name="Plants", description="Plants", embedding=[0.1], user_data=scope, kind="topic",
    )
    store.memory_category_repo.update_category(category_id=category.id, summary=f"Garden [M{first.memory_ref}].")
    rel = store.category_item_repo.link_item_category(first.id, category.id, scope)
    with store._sessions.session() as session, session.begin():
        store.category_item_repo.mark_reviewed(category.id, {first.id}, scope,
                                               reviewed_at=rel.updated_at, session=session)
    if pending == "merge":
        store.category_item_repo.link_item_category(later.id, category.id, scope)
        store.memory_item_repo.update_item(item_id=later.id, merged_into=first.id)
    else:
        service.graph_set_memory_link(action="add", relation="evolved_into", from_ref=first.memory_ref,
                                      to_ref=later.memory_ref, where=scope)
    assert service.list_due_dossiers(scope)
    asyncio.run(service.graph_update_memory_summary(first.id, day=None, where=scope))
    assert service.list_due_dossiers(scope)
    assert store.category_item_repo.list_relations(scope)[0].reviewed_at == rel.updated_at


def test_graph_category_membership_is_atomic_idempotent_and_citation_guarded():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "dossier_membership", "soul_id": "companion"}
    cited = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Cited memory",
        embedding=[0.1],
        happened_at=datetime(2026, 1, 1, tzinfo=UTC),
        user_data=scope,
    )
    target = store.memory_item_repo.create_item(
        memory_type="social",
        summary="Newer uncited memory",
        embedding=[0.2],
        happened_at=datetime(2026, 2, 1, tzinfo=UTC),
        user_data=scope,
    )
    inactive = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Inactive memory",
        embedding=[0.3],
        user_data=scope,
    )
    successor = store.memory_item_repo.create_item(
        memory_type="knowledge",
        summary="Successor memory",
        embedding=[0.4],
        user_data=scope,
    )
    store.triple_repo.add(
        Triple(
            subject_id=inactive.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=successor.id,
            object_kind="memory",
        ),
        user_data=scope,
    )
    category = store.memory_category_repo.get_or_create_category(
        name="People",
        description="People in my life.",
        embedding=[0.5],
        user_data=scope,
        kind="lore",
        last_revised_at=datetime(2025, 1, 1, tzinfo=UTC),
    )
    summary = f"Someone mattered {service.format_memory_ref(cited)}."
    store.memory_category_repo.update_category(category_id=category.id, summary=summary, where=scope)
    store.category_item_repo.link_item_category(cited.id, category.id, scope)
    store.category_item_repo.link_item_category(inactive.id, category.id, scope)
    service._graph_active_category_ids = lambda _where: {category.id}  # type: ignore[method-assign]

    detail = service.graph_memory(f"category:{category.id}", where=scope)
    assert detail is not None
    assert [(member["memory_id"], member["status"], member["cited"]) for member in detail["members"]] == [
        (cited.id, "Active", True),
        (inactive.id, "Inactive", False),
    ]

    attached = _review_category_membership(service,
        category.id,
        target.id,
        attached=True,
        expected_displayed_summary=summary,
        where=scope,
    )
    relation = next(member for member in attached["members"] if member["memory_id"] == target.id)
    assert relation["status"] == "Active"
    saved = store.memory_category_repo.list_categories(scope)[category.id]
    assert saved.last_evidence_at.replace(tzinfo=UTC) == target.happened_at
    assert saved.last_revised_at == category.last_revised_at
    updated_at = saved.updated_at

    _review_category_membership(service,
        category.id,
        target.id,
        attached=True,
        expected_displayed_summary=summary,
        where=scope,
    )
    assert store.memory_category_repo.list_categories(scope)[category.id].updated_at == updated_at

    archive = store.memory_category_repo.get_or_create_category(
        name="Archive", description="Trips", embedding=[0.5], user_data=scope,
        kind="topic", last_evidence_at=target.happened_at,
    )
    store.category_item_repo.link_item_category(target.id, archive.id, scope)
    assert [row.id for row in service.list_active_dossiers(scope)] == [archive.id, category.id]

    # Backdating leaves People with the cited memory, not its newer inactive member.
    earlier = datetime(2024, 2, 29)
    asyncio.run(service.graph_update_memory_summary(target.id, day=earlier.date(), where=scope))
    people, trips = service.list_active_dossiers(scope)
    assert (people.id, trips.id) == (category.id, archive.id)
    assert people.last_evidence_at.replace(tzinfo=UTC) == cited.happened_at
    assert trips.last_evidence_at.replace(tzinfo=UTC) == earlier.astimezone()
    assert (people.updated_at, trips.updated_at) == (updated_at, archive.updated_at)

    asyncio.run(service.graph_update_memory_summary(target.id, day=None, where=scope))
    cleared = service.list_active_dossiers(scope)
    assert [row.last_evidence_at.replace(tzinfo=UTC) for row in cleared] == [target.created_at] * 2
    assert [row.updated_at for row in cleared] == [archive.updated_at, updated_at]

    detached = _review_category_membership(service,
        category.id,
        target.id,
        attached=False,
        expected_displayed_summary=summary,
        where=scope,
    )
    assert target.id not in {member["memory_id"] for member in detached["members"]}
    with pytest.raises(DossierMembershipConflictError, match="remove .* from dossier text"):
        _review_category_membership(service,
            category.id,
            cited.id,
            attached=False,
            expected_displayed_summary=summary,
            where=scope,
        )
    with pytest.raises(DossierRevisionStaleError):
        _review_category_membership(service,
            category.id,
            target.id,
            attached=True,
            expected_displayed_summary="stale",
            where=scope,
        )
    with pytest.raises(ValueError, match="only active"):
        _review_category_membership(service,
            category.id, inactive.id, attached=True, expected_displayed_summary=summary, where=scope,
        )
    citing_inactive = f"{summary} Former evidence {service.format_memory_ref(inactive)}."
    store.memory_category_repo.update_category(category_id=category.id, summary=citing_inactive, where=scope)
    with pytest.raises(DossierMembershipConflictError, match="remove .* from dossier text"):
        _review_category_membership(service,
            category.id, inactive.id, attached=False, expected_displayed_summary=citing_inactive, where=scope,
        )
    store.memory_category_repo.update_category(category_id=category.id, summary=summary, where=scope)
    detached = _review_category_membership(service,
        category.id, inactive.id, attached=False, expected_displayed_summary=summary, where=scope,
    )
    assert inactive.id not in {member["memory_id"] for member in detached["members"]}
    assert service.graph_memory(f"memory:{inactive.id}", where=scope)["summary"] == inactive.summary
    anchor = store.memory_category_repo.get_or_create_category(
        name="companion",
        description="The companion anchor.",
        embedding=[0.6],
        user_data=scope,
        kind="lore",
        anchor_role="soul",
    )
    with pytest.raises(DossierMembershipConflictError, match="consolidation-owned"):
        _review_category_membership(service,
            anchor.id,
            target.id,
            attached=True,
            expected_displayed_summary=anchor.description,
            where=scope,
        )


def test_graph_category_membership_rolls_back_and_serializes_concurrent_writers(tmp_path, monkeypatch):
    db_path = tmp_path / "membership.db"
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": f"sqlite:///{db_path}"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "concurrent_membership", "soul_id": "companion"}
    category = store.memory_category_repo.get_or_create_category(
        name="Projects",
        description="Current projects.",
        embedding=[0.1],
        user_data=scope,
        kind="topic",
    )
    first = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="First", embedding=[0.2], user_data=scope
    )
    second = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Second", embedding=[0.3], user_data=scope
    )
    service._graph_active_category_ids = lambda _where: {category.id}  # type: ignore[method-assign]

    original_update = store.memory_category_repo.update_category
    before_failure = store.memory_category_repo.list_categories(scope)[category.id]

    def fail_update(**kwargs):
        original_update(**kwargs)
        raise RuntimeError("injected")

    monkeypatch.setattr(store.memory_category_repo, "update_category", fail_update)
    with pytest.raises(RuntimeError, match="injected"):
        _review_category_membership(service,
            category.id,
            first.id,
            attached=True,
            expected_displayed_summary=category.description,
            where=scope,
        )
    assert not any(
        relation.category_id == category.id and relation.item_id == first.id
        for relation in store.category_item_repo.list_relations(scope)
    )
    after_failure = store.memory_category_repo.list_categories(scope)[category.id]
    assert after_failure.updated_at == before_failure.updated_at
    assert after_failure.last_evidence_at == before_failure.last_evidence_at
    monkeypatch.setattr(store.memory_category_repo, "update_category", original_update)

    original_list_categories = store.memory_category_repo.list_categories
    first_inside = Event()
    second_started = Event()
    release_first = Event()
    overlap = Event()
    gate_lock = Lock()
    first_claimed = False
    inside = 0

    def gated_list_categories(where=None, *, session=None):
        nonlocal first_claimed, inside
        if session is None:
            return original_list_categories(where, session=session)
        with gate_lock:
            is_first = not first_claimed
            first_claimed = True
            inside += 1
            if inside > 1:
                overlap.set()
        try:
            if is_first:
                first_inside.set()
                assert release_first.wait(5), "timed out releasing first membership writer"
            return original_list_categories(where, session=session)
        finally:
            with gate_lock:
                inside -= 1

    monkeypatch.setattr(store.memory_category_repo, "list_categories", gated_list_categories)

    def attach(memory_id: str) -> None:
        _review_category_membership(service,
            category.id,
            memory_id,
            attached=True,
            expected_displayed_summary=category.description,
            where=scope,
        )

    def attach_second() -> None:
        second_started.set()
        attach(second.id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(attach, first.id)
        assert first_inside.wait(2), "first membership writer did not enter"
        second_future = executor.submit(attach_second)
        assert second_started.wait(2), "second membership writer did not start"
        entered_concurrently = overlap.wait(0.2)
        release_first.set()
        first_future.result()
        second_future.result()
    assert not entered_concurrently

    linked_ids = {
        relation.item_id
        for relation in store.category_item_repo.list_relations(scope)
        if relation.category_id == category.id
    }
    assert linked_ids == {first.id, second.id}


def test_graph_pending_excludes_superseded_memories():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "pending_superseded", "soul_id": "s"}
    old = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="old pending",
        embedding=[0.1],
        user_data=scope,
    )
    new = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="replacement",
        embedding=[0.2],
        user_data=scope,
    )
    store.triple_repo.add(
        Triple(
            subject_id=old.id,
            subject_kind="memory",
            predicate="superseded_by",
            object_id=new.id,
            object_kind="memory",
        ),
        user_data=scope,
    )

    pending_ids = {node["memory_id"] for node in service.graph_list_pending(where=scope)["items"]}
    assert old.id not in pending_ids
    assert service.graph_approve_memory(old.id, where=scope) is None
    assert service.graph_delete_memory(old.id, where=scope) is None
    assert store.memory_item_repo.get_item(old.id, include_superseded=True) is not None
    assert store.triple_repo.get_edges_from(old.id, predicate="superseded_by", where=scope)


def test_graph_pending_groups_near_duplicate_embeddings(monkeypatch):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "pending_dupe", "soul_id": "s"}
    dupe_a = store.memory_item_repo.create_item(
        memory_type="episode", summary="likes coffee in the morning", embedding=[1.0, 0.0], user_data=scope
    )
    dupe_b = store.memory_item_repo.create_item(
        memory_type="episode", summary="enjoys morning coffee", embedding=[0.99, 0.01], user_data=scope
    )
    distinct = store.memory_item_repo.create_item(
        memory_type="episode", summary="lives in Lisbon", embedding=[0.0, 1.0], user_data=scope
    )

    list_items = store.memory_item_repo.list_items
    list_items_by_ids = store.memory_item_repo.list_items_by_ids
    embedding_args = []

    def tracked_list_items(*args, **kwargs):
        embedding_args.append(("all", kwargs.get("include_embeddings", True)))
        return list_items(*args, **kwargs)

    def tracked_list_items_by_ids(*args, **kwargs):
        embedding_args.append(("pending", kwargs.get("include_embeddings", False)))
        return list_items_by_ids(*args, **kwargs)

    monkeypatch.setattr(store.memory_item_repo, "list_items", tracked_list_items)
    monkeypatch.setattr(store.memory_item_repo, "list_items_by_ids", tracked_list_items_by_ids)

    items = service.graph_list_pending(where=scope)["items"]
    by_id = {node["memory_id"]: node for node in items}

    assert by_id[dupe_a.id]["similar_to"] == [f"memory:{dupe_b.id}"]
    assert by_id[dupe_b.id]["similar_to"] == [f"memory:{dupe_a.id}"]
    assert by_id[dupe_a.id]["similarity"] > 0.99
    assert by_id[dupe_b.id]["similarity"] > 0.99
    assert "similar_to" not in by_id[distinct.id]
    assert "similarity" not in by_id[distinct.id]

    ids_in_order = [node["memory_id"] for node in items]
    assert abs(ids_in_order.index(dupe_a.id) - ids_in_order.index(dupe_b.id)) == 1
    assert ("pending", True) in embedding_args
    assert all(include is False for source, include in embedding_args if source == "all")


@pytest.mark.parametrize(
    ("profile", "threshold"),
    [
        ("text-embedding-3-large:3072", 0.76),
        ("gemini-embedding-2:3072", 0.88),
    ],
)
def test_graph_pending_dedupe_threshold_follows_database_profile(profile, threshold):
    service = MemoryService(
        database_config={
            "metadata_store": {
                "provider": "sqlite",
                "dsn": "sqlite:///:memory:",
                "embedding_profile": profile,
            }
        },
        user_config={"model": GraphScope},
    )

    assert service._approval_dupe_threshold() == threshold


def test_graph_delete_memory_removes_dependents():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "delete_memory", "soul_id": "s"}
    item = store.memory_item_repo.create_item(
        memory_type="episode",
        summary="delete me",
        embedding=[0.1],
        user_data=scope,
    )
    category = store.memory_category_repo.get_or_create_category(
        name="People",
        description="",
        embedding=[0.1],
        user_data=scope,
    )
    store.category_item_repo.link_item_category(item.id, category.id, scope)
    store.dossier_candidate_repo.add_candidate(
        proposed_name="Possible dossier",
        item_id=item.id,
        where=scope,
    )
    store.triple_repo.add(
        Triple(
            subject_id=item.id,
            subject_kind="memory",
            predicate="mentions",
            object_id="entity1",
            object_kind="entity",
            source_memory_id=item.id,
        ),
        user_data=scope,
    )

    class _Embedder:
        async def embed(self, texts):
            return [[0.2]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]
    asyncio.run(service.graph_update_memory_summary(item.id, summary="updated delete me", where=scope))

    deleted = service.graph_delete_memory(item.id, where=scope)

    assert deleted["memory_id"] == item.id
    assert store.memory_item_repo.get_item(item.id) is None
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM memory_items_fts WHERE item_id = ?", (item.id,)).scalar() == 0
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM memory_item_edit_history WHERE memory_item_id = ?", (item.id,)).scalar() == 0
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM category_items WHERE item_id = ?", (item.id,)).scalar() == 0
        assert conn.exec_driver_sql("SELECT COUNT(*) FROM dossier_candidates WHERE item_id = ?", (item.id,)).scalar() == 0
        assert conn.exec_driver_sql(
            "SELECT COUNT(*) FROM triples WHERE subject_id = ? OR object_id = ? OR source_memory_id = ?",
            (item.id, item.id, item.id),
        ).scalar() == 0


def test_graph_delete_memories_blocks_cited_group_atomically():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "Fictional User", "soul_id": "Fictional Soul"}
    cited = store.memory_item_repo.create_item(
        memory_type="episode", summary="Cited fact", embedding=[0.1], user_data=scope
    )
    uncited = store.memory_item_repo.create_item(
        memory_type="episode", summary="Uncited fact", embedding=[0.2], user_data=scope
    )
    dossier = store.memory_category_repo.get_or_create_category(
        name="Fictional dossier", description="", embedding=[0.1], user_data=scope, kind="topic"
    )
    store.memory_category_repo.update_category(
        category_id=dossier.id,
        summary=f"Typo [M#], current claim [M{cited.memory_ref}].",
        where=scope,
    )
    store.category_item_repo.link_item_category(cited.id, dossier.id, scope)
    store.category_item_repo.link_item_category(uncited.id, dossier.id, scope)

    pending = {item["memory_id"]: item for item in service.graph_list_pending(where=scope)["items"]}
    assert pending[cited.id]["dossier_usages"] == [{
        "id": f"category:{dossier.id}", "name": "Fictional dossier", "cited": True,
        "ref": f"[M{cited.memory_ref}]",
    }]
    assert pending[uncited.id]["dossier_usages"] == [{
        "id": f"category:{dossier.id}", "name": "Fictional dossier", "cited": False,
        "ref": f"[M{uncited.memory_ref}]",
    }]

    with pytest.raises(MemoryCitationConflictError) as exc_info:
        service.graph_delete_memories([uncited.id, cited.id], where=scope)
    assert exc_info.value.usages == [{
        "id": f"category:{dossier.id}", "name": "Fictional dossier", "cited": True,
        "ref": f"[M{cited.memory_ref}]",
    }]
    assert set(store.memory_item_repo.list_items(scope)) == {cited.id, uncited.id}

    with pytest.raises(KeyError, match="missing-memory"):
        service.graph_delete_memories([uncited.id, "missing-memory"], where=scope, require_all=True)
    assert set(store.memory_item_repo.list_items(scope)) == {cited.id, uncited.id}

    store.memory_category_repo.update_category(category_id=dossier.id, summary="Corrected claim.", where=scope)
    deleted = service.graph_delete_memories([uncited.id, cited.id], where=scope)
    assert {item["memory_id"] for item in deleted} == {cited.id, uncited.id}
    assert store.memory_item_repo.list_items(scope) == {}


def test_graph_delete_replacement_group_removes_hidden_versions_and_preserves_sources():
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    resource = store.resource_repo.create_resource(
        url="fictional-chat", modality="conversation", local_path="fictional-chat.json",
        caption=None, embedding=[1.0], user_data=scope,
    )
    versions = [store.memory_item_repo.create_item(
        memory_type=kind, summary=f"Version {index}", embedding=[1.0], user_data=scope, resource_id=resource.id,
    ) for index, kind in enumerate(("profile", "episode", "knowledge", "knowledge", "episode", "profile", "episode"))]
    keep = store.memory_item_repo.create_item(
        memory_type="episode", summary="Unrelated memory", embedding=[1.0], user_data=scope,
    )
    other = store.memory_item_repo.create_item(
        memory_type="episode", summary="Other Soul", embedding=[1.0],
        user_data={"user_id": "TestOwner", "soul_id": "OtherSoul"},
    )
    with store._sessions.session() as session, session.begin():
        store.memory_item_repo.update_summary_with_history(
            item_id=versions[0].id, summary="Corrected old version", embedding=[1.0], where=scope, session=session,
        )
    category = store.memory_category_repo.get_or_create_category(
        name="Sketches", description="", embedding=[1.0], user_data=scope,
    )
    store.category_item_repo.link_item_category(versions[0].id, category.id, scope)
    store.dossier_candidate_repo.add_candidate(proposed_name="Coastal sketches", item_id=versions[0].id, where=scope)
    store.memory_item_repo.update_item(item_id=versions[4].id, merged_into=versions[6].id)
    store.memory_item_repo.update_item(item_id=versions[6].id, merged_into=versions[0].id)
    for before, after in ((0, 1), (1, 2), (0, 3), (5, 4)):
        store.triple_repo.add(Triple(
            subject_id=versions[before].id, subject_kind="memory", predicate="superseded_by",
            object_id=versions[after].id, object_kind="memory",
        ), user_data=scope)
    store.memory_item_repo.update_item(item_id=versions[0].id, merged_into=versions[2].id)
    with pytest.raises(KeyError, match="not found"):
        service.graph_delete_memories([versions[6].id], where=scope, require_all=True)
    roots = [versions[3].id, versions[2].id]
    deleted = service.graph_delete_memories(
        roots, where={**scope, "memory_type": "knowledge"}, require_all=True,
        expected_summaries={root: store.memory_item_repo.get_item(root).summary for root in roots},
        record_atomic_removals=True,
    )
    assert [node["memory_id"] for node in deleted] == roots
    assert set(store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)) == {keep.id}
    assert store.memory_item_repo.get_item(other.id).summary == "Other Soul"
    removals = service.graph_list_pending(where=scope)["recent_removals"]
    assert {row["memory_id"]: row["memory_ref"] for row in removals} == {
        item.id: item.memory_ref for item in versions
    }
    assert "recent_removals" not in service.graph_list_pending(
        where={"user_id": "TestOwner", "soul_id": "OtherSoul"},
    )
    assert resource.id in store.resource_repo.list_resources(scope)
    assert service.graph_delete_memory(roots[0], where=scope) is None
    for item in versions:
        with pytest.raises(KeyError, match="not found"):
            service.resolve_memory_ref(item.memory_ref, scope)
        with store._sessions.engine.connect() as conn:
            for table, field in (("memory_items_fts", "item_id"), ("memory_item_edit_history", "memory_item_id"),
                                 ("category_items", "item_id"), ("dossier_candidates", "item_id")):
                assert conn.exec_driver_sql(f"SELECT COUNT(*) FROM {table} WHERE {field} = ?", (item.id,)).scalar() == 0


@pytest.mark.parametrize("anchor_role", [None, "soul"])
@pytest.mark.parametrize("merged", [False, True])
def test_graph_delete_replacement_protects_cited_old_versions(anchor_role, merged):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old, new, unrelated = [store.memory_item_repo.create_item(
        memory_type="episode", summary=summary, embedding=[1.0], user_data=scope,
    ) for summary in ("Old fact", "New fact", "Unrelated")]
    if merged:
        store.memory_item_repo.update_item(item_id=old.id, merged_into=new.id)
    else:
        store.triple_repo.add(Triple(
            subject_id=old.id, subject_kind="memory", predicate="superseded_by", object_id=new.id, object_kind="memory",
        ), user_data=scope)
    category = store.memory_category_repo.get_or_create_category(
        name="TestSoul" if anchor_role else "Sketches", description="", embedding=[1.0],
        user_data=scope, kind="lore" if anchor_role else "topic", anchor_role=anchor_role,
    )
    store.memory_category_repo.update_category(category_id=category.id, summary=f"Old evidence [M{old.memory_ref}].", where=scope)
    historical = service.graph_memory(f"memory-ref:M{old.memory_ref}", where=scope)
    assert historical["dossier_usages"] == [{
        "id": f"category:{category.id}", "name": category.name,
        "cited": True, "ref": f"[M{old.memory_ref}]",
    }]
    for record in (False, True):
        assert service.graph_delete_memory(
            old.id, where=scope, expected_summary=old.summary, record_atomic_removals=record,
        ) is None
    with pytest.raises(MemoryCitationConflictError) as failure:
        service.graph_delete_memories([unrelated.id, new.id], where=scope, record_atomic_removals=True)
    assert failure.value.usages[0]["ref"] == f"[M{old.memory_ref}]"
    assert "recent_removals" not in service.graph_list_pending(where=scope)
    assert set(store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)) == {old.id, new.id, unrelated.id}
    store.memory_category_repo.update_category(category_id=category.id, summary="Corrected prose.", where=scope)
    assert service.graph_delete_memory(old.id, where=scope) is None
    assert service.graph_delete_memory(new.id, where=scope)["memory_id"] == new.id
    assert set(store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)) == {unrelated.id}
    assert service.graph_memory(f"memory:{old.id}", where=scope) is None
    assert service.graph_memory(f"memory-ref:M{old.memory_ref}", where=scope) is None


@pytest.mark.parametrize("failure", ["cleanup", "snapshot", "record_removal"])
def test_graph_delete_replacement_group_preflight_and_rollback(monkeypatch, failure):
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old, new, duplicate = [store.memory_item_repo.create_item(
        memory_type="episode", summary=summary, embedding=[1.0], user_data=scope,
    ) for summary in ("Old fact", "New fact", "Duplicate")]
    store.memory_item_repo.update_item(item_id=duplicate.id, merged_into=old.id)
    store.triple_repo.add(Triple(
        subject_id=old.id, subject_kind="memory", predicate="superseded_by", object_id=new.id, object_kind="memory",
    ), user_data=scope)
    category = store.memory_category_repo.get_or_create_category(
        name="Sketches", description="", embedding=[1.0], user_data=scope,
    )
    for item in (old, new):
        store.category_item_repo.link_item_category(item.id, category.id, scope)
    with store._sessions.engine.connect() as conn:
        before_fts = conn.exec_driver_sql("SELECT item_id FROM memory_items_fts ORDER BY item_id").all()
    if failure == "cleanup":
        original = store.memory_item_repo.hard_delete_item
        calls = []

        def fail_second(item_id, **kwargs):
            calls.append(item_id)
            if len(calls) == 2:
                raise RuntimeError("injected delete failure")
            return original(item_id, **kwargs)

        monkeypatch.setattr(store.memory_item_repo, "hard_delete_item", fail_second)
    if failure == "record_removal":
        with store._sessions.engine.begin() as conn:
            conn.exec_driver_sql("""
                CREATE TRIGGER fail_removal_record BEFORE INSERT ON atomic_memory_removals
                BEGIN SELECT RAISE(ABORT, 'injected removal record failure'); END
            """)
    error = {"cleanup": RuntimeError, "snapshot": ValueError, "record_removal": IntegrityError}[failure]
    with pytest.raises(error):
        service.graph_delete_memory(
            new.id, where=scope,
            expected_summary="Stale text" if failure == "snapshot" else "New fact",
            record_atomic_removals=True,
        )
    assert "recent_removals" not in service.graph_list_pending(where=scope)
    assert set(store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)) == {old.id, new.id, duplicate.id}
    assert store.triple_repo.get_edges_from(old.id, "superseded_by", where=scope)
    assert {relation.item_id for relation in store.category_item_repo.list_relations(scope)} == {old.id, new.id}
    with store._sessions.engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT item_id FROM memory_items_fts ORDER BY item_id").all() == before_fts


@pytest.mark.parametrize("summary", ["new category summary", "Literal [M0] and [M12x] remain text."])
def test_graph_category_update_commits_identity_and_prose_then_journals(monkeypatch, tmp_path, summary):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_cat_edit", "soul_id": "s"}
    category = store.memory_category_repo.get_or_create_category(
        name="People",
        description="",
        embedding=[0.1],
        user_data=scope,
    )
    store.memory_category_repo.update_category(category_id=category.id, summary="old category summary")

    class _Embedder:
        async def embed(self, _texts):
            return [[0.2]]

    service._select_embedding_client = lambda _ctx: _Embedder()  # type: ignore[method-assign]

    updated = asyncio.run(
        _review_category_update(service, f"category:{category.id}",
            summary=f" {summary} ",
            title="Friends",
            description="People I care about",
            where=scope,
            edited_by="surfer",
        )
    )

    saved = store.memory_category_repo.list_categories(scope)[category.id]
    journal = (tmp_path / "s.summary_journal.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(journal[0])
    assert updated["summary"] == f"## unlabeled\n{summary}"
    assert updated["previous_summary"] == "old category summary"
    assert saved.summary == f"## unlabeled\n{summary}"
    assert saved.previous_summary == "old category summary"
    assert (saved.name, saved.description, saved.embedding) == (
        "Friends",
        "People I care about",
        pytest.approx([0.2]),
    )
    assert entry["summary_before"] == "old category summary"
    assert entry["summary_after"] == summary
    assert entry["edited_by"] == "surfer"
    assert entry["scope"] == scope


@pytest.mark.parametrize("case", ["unlinked", "merged", "missing", "deleted", "transaction_deleted", "anchor_unlinked", "anchor_linked"])
def test_graph_category_citations_resolve_in_the_write_transaction(tmp_path, monkeypatch, case):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    item = store.memory_item_repo.create_item(memory_type="knowledge", summary="A fictional fact.", embedding=[1.0], user_data=scope)
    anchor = case.startswith("anchor_")
    category = store.memory_category_repo.get_or_create_category(
        name="TestSoul" if anchor else "Sketches", description="", embedding=[1.0],
        user_data=scope, kind="lore" if anchor else "topic", anchor_role="soul" if anchor else None,
    )
    if case == "anchor_linked":
        store.category_item_repo.link_item_category(item.id, category.id, scope)
    if case == "merged":
        survivor = store.memory_item_repo.create_item(memory_type="knowledge", summary="Current fact.", embedding=[1.0], user_data=scope)
        store.memory_item_repo.update_item(item_id=item.id, merged_into=survivor.id)
    ref = 99999 if case == "missing" else item.memory_ref
    prepared = asyncio.run(service.prepare_graph_category_update(category.id, summary=f"## Facts\nEvidence [M{ref}].", where=scope))
    before = store.memory_category_repo.list_categories(scope)[category.id]
    if case == "deleted":
        store.memory_item_repo.hard_delete_item(item.id, scope)
    rejected = case in {"missing", "deleted", "transaction_deleted", "anchor_unlinked"}
    with store._sessions.session() as session:
        if case == "transaction_deleted":
            store.memory_item_repo.hard_delete_item(item.id, scope, session=session)
        if rejected:
            with pytest.raises(ValueError, match="(not found in scope|anchor memberships)"):
                service.write_graph_category_update(prepared, scope, session=session)
            session.rollback()
        else:
            service.write_graph_category_update(prepared, scope, session=session)
            session.commit()
    saved = store.memory_category_repo.list_categories(scope)[category.id]
    if rejected:
        assert saved == before
        assert not list(tmp_path.glob("*.summary_journal.jsonl"))
    else:
        assert saved.summary == f"## Facts\nEvidence [M{ref}]."
    if case == "transaction_deleted":
        assert store.memory_item_repo.get_item_by_memory_ref(ref, scope) is not None


def test_graph_category_update_approved_noop_blesses_without_journal(monkeypatch, tmp_path):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_cat_noop_approve", "soul_id": "s"}
    category = store.memory_category_repo.get_or_create_category(
        name="People",
        description="",
        embedding=[0.1],
        user_data=scope,
    )
    store.memory_category_repo.update_category(category_id=category.id, summary="same")

    updated = asyncio.run(
        _review_category_update(service, category.id,
            summary=" same ",
            where=scope,
            approved=True,
        )
    )

    saved = store.memory_category_repo.list_categories(scope)[category.id]
    assert updated["approved_summary"] == "same"
    assert saved.approved_summary == "same"
    assert list(tmp_path.iterdir()) == []


def test_graph_update_category_kind_does_not_revise_or_journal(monkeypatch, tmp_path):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_cat_kind", "soul_id": "s"}
    revised_at = datetime(2026, 1, 1, tzinfo=UTC)
    category = store.memory_category_repo.get_or_create_category(
        name="Coffee",
        description="A shared interest.",
        embedding=[0.1],
        user_data=scope,
        kind="lore",
        last_revised_at=revised_at,
    )
    revised_before = store.memory_category_repo.list_categories(scope)[category.id].last_revised_at

    updated = asyncio.run(
        _review_category_update(service, category.id,
            category_kind="topic",
            where=scope,
        )
    )

    saved = store.memory_category_repo.list_categories(scope)[category.id]
    assert updated["category_kind"] == "topic"
    assert saved.kind == "topic"
    assert saved.last_revised_at == revised_before
    assert list(tmp_path.iterdir()) == []


def test_graph_category_update_out_of_scope_does_not_journal(monkeypatch, tmp_path):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    category = store.memory_category_repo.get_or_create_category(
        name="People",
        description="",
        embedding=[0.1],
        user_data={"user_id": "right", "soul_id": "s"},
    )
    store.memory_category_repo.update_category(category_id=category.id, summary="old")

    with pytest.raises(KeyError):
        asyncio.run(
            _review_category_update(service, category.id,
                summary="new",
                where={"user_id": "wrong", "soul_id": "s"},
            )
        )

    assert store.memory_category_repo.list_categories({"user_id": "right", "soul_id": "s"})[category.id].summary == "old"
    assert list(tmp_path.iterdir()) == []


def test_graph_category_update_journal_failure_keeps_db_update(monkeypatch, tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("", encoding="utf-8")
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", blocked)
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": GraphScope},
    )
    store = service._get_database()
    scope = {"user_id": "graph_cat_fail", "soul_id": "s"}
    category = store.memory_category_repo.get_or_create_category(
        name="People",
        description="",
        embedding=[0.1],
        user_data=scope,
    )
    store.memory_category_repo.update_category(category_id=category.id, summary="old")

    asyncio.run(_review_category_update(service, category.id, summary="new", where=scope))

    saved = store.memory_category_repo.list_categories(scope)[category.id]
    assert saved.summary == "## unlabeled\nnew"
    assert saved.previous_summary == "old"


def test_append_soul_summary_journal(monkeypatch, tmp_path):
    monkeypatch.setattr(category_summary_journal, "JOURNAL_DIR", tmp_path)

    category_summary_journal.append_summary_journal(
        kind="narrative_self",
        summary_id="soul-summary:narrative_self",
        summary_before="before",
        summary_after="after",
        scope={"user_id": "u", "soul_id": "s"},
        edited_by="consolidation",
    )

    entry = json.loads((tmp_path / "s.summary_journal.jsonl").read_text(encoding="utf-8"))
    assert entry["kind"] == "narrative_self"
    assert entry["summary_id"] == "soul-summary:narrative_self"
    assert entry["summary_before"] == "before"
    assert entry["summary_after"] == "after"
