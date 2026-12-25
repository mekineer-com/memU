"""Triple dedup + symmetric-predicate canonicalization tests.

Mempalace dedups currently-valid identical triples on insert and treats
symmetric predicates (conflicts_with, parallels) as direction-independent.
Memu's triple_repo now does both.
"""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from memu.app.service import MemoryService
from memu.app.dossier import DossierMixin
from memu.app.retrieve import RetrieveMixin
from memu.app.settings import RetrieveConfig
from memu.database.models import MemoryCategory, Triple


class TripleDedupScope(BaseModel):
    user_id: str | None = None
    soul_id: str | None = None


@pytest.fixture(scope="module")
def store():
    # Constructed once per module so all tests share the same SQLAlchemy
    # metadata binding (constructing a MemoryService in multiple tests
    # collides in the declarative registry). Each test uses a unique scope
    # + memory ids so writes can't cross-contaminate.
    svc = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": TripleDedupScope},
    )
    return svc._get_database()


def _triple(subject_id: str, predicate: str, object_id: str) -> Triple:
    return Triple(
        subject_id=subject_id,
        subject_kind="memory",
        predicate=predicate,
        object_id=object_id,
        object_kind="memory",
        confidence=0.8,
        source_memory_id=subject_id,
    )


def test_connected_limit_counts_unique_nonseed_neighbors(store):
    scope = {"user_id": "quota-user", "soul_id": "TestSoul"}
    items = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary=f"Fictional row {index}", embedding=[1.0, 0.0], user_data=scope,
    ) for index in range(7)]
    seeds = [item.id for item in items[:4]]
    for item in items[1:]:
        store.triple_repo.add(_triple(seeds[0], "evokes", item.id), user_data=scope)
    store.triple_repo.add(_triple(items[4].id, "shapes", seeds[0]), user_data=scope)
    edges = store.triple_repo.get_connected_memory_edges(seeds, max_per_source=3, where=scope)
    assert {neighbor for neighbor, _predicate, _seed in edges} == {item.id for item in items[4:]}


def test_resolved_links_follow_both_endpoints_in_writer_session(store):
    scope = {"user_id": "fictional-keeper", "soul_id": "TestSoul"}
    repo = store.memory_item_repo
    old, keeper, wrong, correction, final = [
        repo.create_item(memory_type="profile", summary=place, embedding=[1., 0.], user_data=scope)
        for place in ("Lake", "Lake Village", "Grove", "Bay", "Bay Town")
    ]
    repo.update_item(item_id=old.id, merged_into=keeper.id)
    repo.update_item(item_id=correction.id, merged_into=final.id)
    triples = store.triple_repo
    triples.add(_triple(old.id, "evolved_into", wrong.id), user_data=scope)
    triples.add(_triple(old.id, "evokes", wrong.id), user_data=scope)
    triples.add(_triple(keeper.id, "evokes", final.id), user_data={**scope, "soul_id": "Elsewhere"})
    with triples._sessions.session() as session:
        triples.add(_triple(wrong.id, "superseded_by", correction.id), user_data=scope, session=session)
        assert triples.resolved_memory_edges(["evolved_into"], scope, session=session) == [
            (keeper.id, "evolved_into", final.id)
        ]
        session.commit()
    assert triples.get_connected_memory_edges([final.id], ["evokes"], where=scope) == [
        (keeper.id, "evokes", final.id)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("predicate,inverse", [
    ("causes", "caused_by"), ("shapes", "shaped_by"), ("evokes", "evoked_by"),
    ("conflicts_with", "conflicts_with"), ("parallels", "parallels"),
])
@pytest.mark.parametrize("seed_subject", [True, False])
async def test_connected_recall_relations_point_from_neighbor_to_seed(store, predicate, inverse, seed_subject):
    scope = {"user_id": f"direction_{predicate}_{seed_subject}", "soul_id": "TestSoul"}
    subject, obj = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary=summary, embedding=embedding, user_data=scope,
    ) for summary, embedding in [("Fictional garden discovery", [1.0, 0.0]),
                                  ("Fictional earlier observation", [0.0, 1.0])]]
    edge = store.triple_repo.add(_triple(subject.id, predicate, obj.id), user_data=scope)
    seed, neighbor = (subject, obj) if seed_subject else (obj, subject)
    # Symmetric triples can be stored in either endpoint order.
    expected = inverse if seed_subject else predicate
    assert store.triple_repo.get_connected_memory_edges(
        [seed.id], predicates=[predicate], where=scope,
    ) == [(neighbor.id, expected, seed.id)]

    mixin = RetrieveMixin()
    mixin.retrieve_config = SimpleNamespace(
        item=SimpleNamespace(top_k=1, ranking="similarity", recency_decay_days=30,
                             fts_enabled=False, fts_top_k=20, rrf_k=60),
        graph=SimpleNamespace(enabled=True, max_graph_results=3),
    )
    mixin._find_entity_matches = lambda *_args: []
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    state = await mixin._rag_recall_items({
        "needs_retrieval": True, "proceed_to_items": True, "new_message": "Fictional garden",
        "active_query": "Fictional garden", "query_vector": seed.embedding,
        "store": store, "where": scope,
    }, None)
    assert [mid for mid, _ in state["item_hits"]] == [seed.id, neighbor.id]
    assert state["item_hits"][0][1] > 0
    assert state["item_hits"][1][1] == 0
    response = mixin._rag_build_context(state, None)["response"]
    related = response["items"][1]["shaped_by"]
    assert (related["predicate"], related["id"], related["summary"]) == (expected, seed.id, seed.summary)
    assert [(row.subject_id, row.predicate, row.object_id) for row in
            store.triple_repo.get_edges_from(edge.subject_id, where=scope)] == [
                (edge.subject_id, predicate, edge.object_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_type,prompt_only", [
    ("narrative_self", True), ("subconscious", True), ("subconscious", False),
])
@pytest.mark.parametrize("fts_enabled,ranking,temporal", [
    (False, "similarity", False), (True, "similarity", False),
    (True, "salience", False), (False, "similarity", True),
])
async def test_vector_limit_counts_only_visible_memories(store, memory_type, prompt_only, fts_enabled, ranking, temporal):
    scope = {"user_id": f"vector_quota_{memory_type}_{prompt_only}_{fts_enabled}_{ranking}_{temporal}",
             "soul_id": "TestSoul"}
    first = store.memory_item_repo.create_item(
        memory_type=memory_type, summary="Fictional garden", embedding=[1.0, 0.0],
        extra={"apimw_subconscious_insight": prompt_only} if memory_type == "subconscious" else {},
        user_data=scope,
    )
    visible = store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Fictional garden discovery by the old stone wall",
        embedding=[0.8, 0.2], user_data=scope,
    )
    # Dedupe and dossier search share this repository and still see internal rows.
    assert store.memory_item_repo.vector_search_items([1.0, 0.0], 1, scope)[0][0] == first.id
    mixin = RetrieveMixin()
    mixin.retrieve_config = SimpleNamespace(
        item=SimpleNamespace(top_k=1, ranking=ranking, recency_decay_days=30,
                             fts_enabled=fts_enabled, fts_top_k=1, rrf_k=60),
        graph=SimpleNamespace(enabled=False),
    )
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    state = await mixin._rag_recall_items({
        "needs_retrieval": True, "proceed_to_items": True, "new_message": "Fictional garden",
        "active_query": "Fictional garden", "query_vector": [1.0, 0.0],
        "store": store, "where": scope,
        "temporal_start": datetime(2026, 1, 1).date() if temporal else None,
    }, None)
    response = mixin._rag_build_context(state, None)["response"]
    assert [item["id"] for item in response["items"]] == [visible.id if prompt_only else first.id]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,historical", [
    ("narrative_self", False), ("subconscious", False), ("merged", False),
    ("superseded", False), ("superseded", True), ("knowledge", False),
])
async def test_graph_limit_counts_only_visible_neighbors(store, kind, historical):
    scope = {"user_id": f"quota_{kind}_{historical}", "soul_id": "TestSoul"}
    seed, *hidden, visible = [store.memory_item_repo.create_item(
        memory_type=memory_type, summary=summary, embedding=embedding,
        extra={"apimw_subconscious_insight": True} if memory_type == "subconscious" else {},
        user_data=scope,
    ) for memory_type, summary, embedding in [
        ("knowledge", "Fictional garden discovery", [1.0, 0.0]),
        *[(kind if kind in {"narrative_self", "subconscious"} else "knowledge",
           f"Fictional hidden neighbor {index}", [0.0, 1.0]) for index in range(3)],
        ("knowledge", "Fictional visible neighbor", [0.0, 1.0]),
    ]]
    first = hidden[0]
    for subject, obj in [(seed, item) for item in hidden] + [(visible, seed)]:
        edge = _triple(subject.id, "evokes", obj.id)
        edge.valid_from = datetime(2026, 1, 1, tzinfo=UTC)
        store.triple_repo.add(edge, user_data=scope)
    if kind == "merged":
        for item in hidden:
            store.memory_item_repo.update_item(item_id=item.id, merged_into=visible.id)
    elif kind == "superseded":
        for item in hidden:
            edge = _triple(item.id, "superseded_by", visible.id)
            edge.valid_from = datetime(2026, 1, 2, tzinfo=UTC)
            store.triple_repo.add(edge, user_data=scope)

    mixin = RetrieveMixin()
    mixin.retrieve_config = SimpleNamespace(
        item=SimpleNamespace(top_k=1, ranking="similarity", recency_decay_days=30,
                             fts_enabled=False, fts_top_k=20, rrf_k=60),
        graph=SimpleNamespace(enabled=True, max_graph_results=1, min_entity_similarity=0.3),
    )
    mixin._find_entity_matches = lambda *_args: []
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    state = await mixin._rag_recall_items({
        "needs_retrieval": True, "proceed_to_items": True, "new_message": "Fictional garden",
        "active_query": "Fictional garden", "query_vector": seed.embedding,
        "store": store, "where": scope,
        "as_of": datetime(2026, 1, 1, 12, tzinfo=UTC) if historical else None,
    }, None)
    response = mixin._rag_build_context(state, None)["response"]
    expected = first if historical or kind == "knowledge" else visible
    assert [item["id"] for item in response["items"]] == [seed.id, expected.id]
    assert response["items"][1]["score"] == 0
    assert response["items"][1]["shaped_by"]["id"] == seed.id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["forward", "reverse", "both", "exact", "history"])
async def test_change_recall_prioritizes_latest_without_retiring_earlier(store, mode):
    scope = {"user_id": f"traveler-{mode}", "soul_id": "TestSoul"}
    repo = store.memory_item_repo
    old, wrong, middle, last, distraction = [
        repo.create_item(memory_type="profile", summary=name, embedding=vec, user_data=scope,
                         happened_at=datetime(2026, 1, day, tzinfo=UTC))
        for day, (name, vec) in enumerate([
            ("Orchard", [1., 0.]), ("Wrong city", [-1., 0.]), ("Bay", [0., -1.]),
            ("Vale", [0., 1.]), ("Rain", [-1., 0.]),
        ], 1)
    ]
    for source, predicate, target in [
        (old, "evokes", distraction), (old, "evolved_into", wrong),
        (wrong, "superseded_by", middle), (middle, "evolved_into", last),
    ]:
        edge = _triple(source.id, predicate, target.id)
        edge.valid_from = datetime(2026, 1, 5, tzinfo=UTC)
        store.triple_repo.add(edge, user_data=scope)
    mixin = RetrieveMixin()
    mixin.retrieve_config = RetrieveConfig(
        item={"top_k": 2 if mode == "both" else 1, "ranking": "similarity", "fts_enabled": False},
        graph={"max_graph_results": 1},
    )
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    state = await mixin._rag_recall_items({
        "needs_retrieval": True, "proceed_to_items": mode not in {"exact", "history"},
        "requested_memory_refs": [wrong.memory_ref] if mode in {"exact", "history"} else [],
        "new_message": "Fictional trip", "active_query": "Fictional trip",
        "query_vector": last.embedding if mode == "reverse" else [1., .2],
        "store": store, "where": scope,
        "as_of": datetime(2026, 1, 4, tzinfo=UTC) if mode == "history" else None,
    }, None)
    items = mixin._rag_build_context(state, None)["response"]["items"]
    if mode == "history":
        assert [it["id"] for it in items] == [wrong.id]
        assert items[0]["superseded_at"] == datetime(2026, 1, 5, tzinfo=UTC)
        return
    earlier = middle if mode in {"reverse", "exact"} else old
    by_id = {it["id"]: it for it in items}
    assert {earlier.id, last.id} <= by_id.keys()
    assert wrong.id not in by_id
    assert not any("superseded_at" in it for it in items)
    assert [it["id"] for it in by_id[earlier.id]["evolved_into"]] == [last.id]
    assert len(items) <= (3 if mode == "both" else 2)


@pytest.mark.asyncio
async def test_graph_quota_skips_trimmed_intermediate_not_latest_changes(store):
    scope = {"user_id": "fictional-route", "soul_id": "TestSoul"}
    start, next_stop, fork, east, west, old, new = [
        store.memory_item_repo.create_item(
            memory_type="profile", summary=name, user_data=scope,
            embedding=[1., 0.] if name in {"Start", "Old"} else [0., 1.],
        )
        for name in ("Start", "Next", "Fork", "East", "West", "Old", "New")
    ]
    for target in (next_stop, fork):
        store.triple_repo.add(_triple(start.id, "evokes", target.id), user_data=scope)
    for source, target in ((start, next_stop), (next_stop, fork), (fork, east), (fork, west), (old, new)):
        store.triple_repo.add(_triple(source.id, "evolved_into", target.id), user_data=scope)
    mixin = RetrieveMixin()
    mixin.retrieve_config = RetrieveConfig(
        item={"top_k": 2, "ranking": "similarity", "fts_enabled": False}, graph={"max_graph_results": 2},
    )
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    state = await mixin._rag_recall_items({
        "needs_retrieval": True, "proceed_to_items": True, "new_message": "trip",
        "active_query": "trip", "query_vector": [1., 0.], "store": store, "where": scope,
    }, None)
    items = mixin._rag_build_context(state, None)["response"]["items"]
    by_id = {item["id"]: item for item in items}
    assert set(by_id) == {start.id, next_stop.id, old.id, new.id}
    assert by_id[start.id]["evolved_into"][0]["id"] == next_stop.id
    assert by_id[old.id]["evolved_into"][0]["id"] == new.id
    assert {row["summary"] for row in by_id[next_stop.id]["evolved_into"]} == {east.summary, west.summary}


@pytest.mark.parametrize("merged_citation", [False, True])
def test_dossier_updates_follow_replaced_memory(store, merged_citation):
    scope = {"user_id": f"fictional-dossier-{merged_citation}", "soul_id": "TestSoul"}
    category = store.memory_category_repo.get_or_create_category(
        name="Travel", description="Trips", embedding=[1., 0.], user_data=scope,
    )
    original, keeper, latest = [
        store.memory_item_repo.create_item(memory_type="profile", summary=name, embedding=[1., 0.], user_data=scope)
        for name in ("Original claim", "Stayed in the hills", "Moved to the coast")
    ]
    if merged_citation:
        category.summary = f"Trip [M{original.memory_ref}]"
        store.memory_item_repo.update_item(item_id=original.id, merged_into=keeper.id)
    else:
        category.summary = "Trip"
        store.category_item_repo.link_item_category(original.id, category.id, scope)
        store.triple_repo.add(_triple(original.id, "superseded_by", keeper.id), user_data=scope)
    store.triple_repo.add(_triple(keeper.id, "evolved_into", latest.id), user_data=scope)
    mixin = RetrieveMixin()
    mixin.extract_memory_refs = DossierMixin.extract_memory_refs
    summaries = {category.id: category.summary}
    shown = mixin._append_dossier_updates({"store": store, "where": scope}, summaries, {category.id: category})
    text = summaries[category.id]
    assert f"[M{keeper.memory_ref}] evolved_into [M{latest.memory_ref}]" in text
    if merged_citation:
        assert "superseded_by" not in text
    else:
        assert f"[M{original.memory_ref}] superseded_by [M{keeper.memory_ref}]" in text
    assert original.summary not in text and keeper.summary in text and latest.summary in text
    assert shown == {keeper.id: keeper.memory_ref, latest.id: latest.memory_ref}


@pytest.mark.asyncio
async def test_cited_changes_reach_turn_even_when_dossier_seems_sufficient(store):
    scope = {"user_id": "garden-visitor", "soul_id": "TestSoul"}
    duplicate, wrong, old, new = [
        store.memory_item_repo.create_item(memory_type="profile", summary=text, embedding=[1., 0.], user_data=scope)
        for text in ("Castle", "Bought a castle", "Rented a cabin", "Moved to an island")
    ]
    store.memory_item_repo.update_item(item_id=duplicate.id, merged_into=wrong.id)
    store.triple_repo.add(_triple(wrong.id, "superseded_by", old.id), user_data=scope)
    store.triple_repo.add(_triple(old.id, "evolved_into", new.id), user_data=scope)
    category = MemoryCategory(name="Places", description="Travel",
                              summary=f"Bought a castle [M{duplicate.memory_ref}]. I love soup. Rented a cabin [M{old.memory_ref}].")
    mixin = RetrieveMixin()
    mixin.retrieve_config = RetrieveConfig()
    mixin.extract_memory_refs = DossierMixin.extract_memory_refs
    mixin._select_chat_client = lambda _ctx: object()
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})

    async def decide(*_args, **kwargs):
        text = kwargs["retrieved_content"]
        assert category.summary in text
        assert f"[M{duplicate.memory_ref}] superseded_by [M{old.memory_ref}]" in text
        assert f"[M{old.memory_ref}] evolved_into [M{new.memory_ref}]" in text
        assert new.summary in text
        return False, "travel", "<decision>NO_RETRIEVE</decision>"

    mixin._decide_if_retrieval_needed = decide
    state = await mixin._rag_category_sufficiency({
        "needs_retrieval": True, "new_message": "where?", "context_queries": [],
        "category_pool": {category.id: category}, "category_hits": [(category.id, .9)],
        "category_summary_lookup": {category.id: category.summary}, "store": store, "where": scope,
    }, None)
    assert not state["requested_memory_refs"]
    await mixin._rag_recall_items(state, None)
    result = mixin._rag_build_context(state, None)["response"]
    assert result["categories"][0]["summary"].startswith(category.summary)
    assert new.summary in result["categories"][0]["summary"]
    assert new.summary not in category.summary
    assert not result["items"]


@pytest.mark.asyncio
async def test_pending_dossier_memories_before_search_and_after_review(store):
    scope = {"user_id": "curator", "soul_id": "TestSoul"}
    category = store.memory_category_repo.get_or_create_category(
        name="Travel", description="Trips", embedding=[1., 0.], user_data=scope,
    )
    maps = store.memory_category_repo.get_or_create_category(
        name="Maps", description="Navigation", embedding=[0., 1.], user_data=scope,
    )
    old, later, pending, ordinary = [
        store.memory_item_repo.create_item(memory_type="knowledge", summary=text, embedding=vec, user_data=scope)
        for text, vec in [("First stop", [0., 1.]), ("Next stop", [1., 0.]),
                          ("Bought a map", [1., 0.]), ("Ferry hours", [.8, .2])]
    ]
    category.summary = f"The route [M{old.memory_ref}]"
    for item in (old, pending):
        store.category_item_repo.link_item_category(item.id, category.id, scope)
    store.category_item_repo.link_item_category(pending.id, maps.id, scope)
    store.triple_repo.add(_triple(old.id, "evolved_into", later.id), user_data=scope)
    mixin = RetrieveMixin()
    mixin.retrieve_config = RetrieveConfig(item={"top_k": 1, "fts_enabled": False})
    mixin._select_embedding_client = lambda _ctx: SimpleNamespace(embed=AsyncMock(return_value=[[1., 0.]]))
    mixin.extract_memory_refs = DossierMixin.extract_memory_refs
    mixin._select_chat_client = lambda _ctx: object()
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    prompts = []

    async def decide(*_args, **kwargs):
        prompts.append(kwargs["retrieved_content"])
        return True, "route", f"<memory_refs>[M{pending.memory_ref}]</memory_refs>"

    mixin._decide_if_retrieval_needed = decide
    pool = {category.id: category, maps.id: maps}

    async def retrieve():
        state = await mixin._rag_category_sufficiency({
            "needs_retrieval": True, "new_message": "route", "context_queries": [],
            "category_pool": pool, "category_hits": [(category.id, .9), (maps.id, .8)],
            "store": store, "where": scope,
        }, None)
        await mixin._rag_recall_items(state, None)
        return mixin._rag_build_context(state, None)["response"]

    response = await retrieve()
    assert "Memories since my last revision" in prompts[-1]
    for item in (old, pending, later):
        assert prompts[-1].count(item.summary) == 1
    assert [row["id"] for row in response["items"]] == [ordinary.id]
    assert pool[category.id] is category
    with store._sessions.session() as session, session.begin():
        store.category_item_repo.mark_reviewed(
            category.id, {old.id, pending.id}, scope, reviewed_at=datetime.now(UTC), session=session,
        )
    response = await retrieve()
    assert later.summary not in prompts[-1]
    assert pending.summary in response["categories"][1]["summary"]
    with store._sessions.session() as session, session.begin():
        store.category_item_repo.mark_reviewed(
            maps.id, {pending.id}, scope, reviewed_at=datetime.now(UTC), session=session,
        )
    await retrieve()
    assert "Memories since my last revision" not in prompts[-1]
    assert later.summary not in prompts[-1] and pending.summary not in prompts[-1]


@pytest.mark.asyncio
async def test_ordinary_hit_keeps_link_to_update_already_in_dossier(store):
    scope = {"user_id": "traveler", "soul_id": "TestSoul"}
    old, new = [store.memory_item_repo.create_item(
        memory_type="profile", summary=text, embedding=vec, user_data=scope,
    ) for text, vec in [("I live in Bay", [1., 0.]), ("I moved to Vale", [0., 1.])]]
    category = store.memory_category_repo.get_or_create_category(
        name="Home", description="Where I live", embedding=[1., 0.], user_data=scope,
    )
    store.category_item_repo.link_item_category(new.id, category.id, scope)
    store.triple_repo.add(_triple(old.id, "evolved_into", new.id), user_data=scope)
    mixin = RetrieveMixin()
    mixin.retrieve_config = RetrieveConfig(item={"top_k": 1, "fts_enabled": False})
    mixin.extract_memory_refs = DossierMixin.extract_memory_refs
    mixin._select_chat_client = lambda _ctx: object()
    mixin._select_embedding_client = lambda _ctx: SimpleNamespace(embed=AsyncMock(return_value=[old.embedding]))
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    mixin._decide_if_retrieval_needed = AsyncMock(return_value=(True, "home", ""))
    state = await mixin._rag_category_sufficiency({
        "needs_retrieval": True, "new_message": "home", "context_queries": [],
        "category_pool": {category.id: category}, "category_hits": [(category.id, .9)],
        "store": store, "where": scope,
    }, None)
    await mixin._rag_recall_items(state, None)
    response = mixin._rag_build_context(state, None)["response"]
    assert new.summary in response["categories"][0]["summary"]
    hit, = response["items"]
    assert hit["id"] == old.id
    assert hit["evolved_into"] == [{"id": new.id, "memory_ref": new.memory_ref}]


@pytest.mark.asyncio
async def test_relevant_earlier_self_supplements_ordinary_recall_once(store):
    scope = {"user_id": "fictional-artist", "soul_id": "TestSoul"}
    first, second, ordinary = [
        store.memory_item_repo.create_item(memory_type=kind, summary=name, embedding=vec, user_data=scope)
        for kind, name, vec in [("narrative_self", "I paint", [1., 0.]),
                                ("narrative_self", "I sculpt", [.9, .1]),
                                ("knowledge", "Canvas", [0., 1.])]
    ]
    store.triple_repo.add(_triple(first.id, "evolved_into", second.id), user_data=scope)
    mixin = RetrieveMixin()
    mixin.retrieve_config = RetrieveConfig(item={"top_k": 1, "ranking": "similarity", "fts_enabled": False})
    mixin._model_dump_without_embeddings = lambda row: row.model_dump(exclude={"embedding"})
    for query, expected in [([1., 0.], [ordinary.id, first.id]), ([0., 1.], [ordinary.id])]:
        state = await mixin._rag_recall_items({
            "needs_retrieval": True, "proceed_to_items": True, "query_vector": query,
            "active_query": "Art", "new_message": "Art", "store": store, "where": scope,
        }, None)
        items = mixin._rag_build_context(state, None)["response"]["items"]
        assert [item["id"] for item in items] == expected


def test_identical_triple_inserted_twice_dedups_to_one_row(store) -> None:
    scope = {"user_id": "tdu_identical", "soul_id": "s"}
    first = store.triple_repo.add(_triple("id_b", "shapes", "id_a"), user_data=scope)
    second = store.triple_repo.add(_triple("id_b", "shapes", "id_a"), user_data=scope)

    assert first.id == second.id
    edges = store.triple_repo.get_edges_from("id_b", predicate="shapes", where=scope)
    assert len(edges) == 1


def test_symmetric_predicate_dedups_across_endpoint_order(store) -> None:
    scope = {"user_id": "tdu_symmetric", "soul_id": "s"}
    store.triple_repo.add(_triple("sym_b", "parallels", "sym_a"), user_data=scope)
    store.triple_repo.add(_triple("sym_a", "parallels", "sym_b"), user_data=scope)

    # Canonical order is sorted; "sym_a" < "sym_b" → subject=sym_a, object=sym_b.
    from_a = store.triple_repo.get_edges_from("sym_a", predicate="parallels", where=scope)
    from_b = store.triple_repo.get_edges_from("sym_b", predicate="parallels", where=scope)
    assert len(from_a) == 1
    assert from_a[0].subject_id == "sym_a"
    assert from_a[0].object_id == "sym_b"
    assert len(from_b) == 0


def test_asymmetric_predicate_keeps_both_directions(store) -> None:
    scope = {"user_id": "tdu_asym", "soul_id": "s"}
    store.triple_repo.add(_triple("asym_a", "causes", "asym_b"), user_data=scope)
    store.triple_repo.add(_triple("asym_b", "causes", "asym_a"), user_data=scope)

    assert len(store.triple_repo.get_edges_from("asym_a", predicate="causes", where=scope)) == 1
    assert len(store.triple_repo.get_edges_from("asym_b", predicate="causes", where=scope)) == 1


def test_dedup_is_scoped_per_user(store) -> None:
    scope_a = {"user_id": "tdu_scope_alpha", "soul_id": "s"}
    scope_b = {"user_id": "tdu_scope_beta", "soul_id": "s"}

    store.triple_repo.add(_triple("sc_b", "shapes", "sc_a"), user_data=scope_a)
    store.triple_repo.add(_triple("sc_b", "shapes", "sc_a"), user_data=scope_b)

    assert len(store.triple_repo.get_edges_from("sc_b", predicate="shapes", where=scope_a)) == 1
    assert len(store.triple_repo.get_edges_from("sc_b", predicate="shapes", where=scope_b)) == 1


def test_invalidate_finds_canonicalized_row_regardless_of_argument_order(store) -> None:
    scope = {"user_id": "tdu_invalidate", "soul_id": "s"}
    store.triple_repo.add(_triple("inv_a", "conflicts_with", "inv_b"), user_data=scope)
    # Caller passes the reversed endpoint order — canonicalization should still find it.
    store.triple_repo.invalidate("inv_b", "conflicts_with", "inv_a", scope=scope)

    current = store.triple_repo.get_edges_from(
        "inv_a", predicate="conflicts_with", current_only=True, where=scope
    )
    assert current == []


def test_bulk_memory_edges_keep_scope_direction_predicate_and_current_filters(store) -> None:
    scope = {"user_id": "tdu_bulk", "soul_id": "s"}
    other_scope = {"user_id": "tdu_bulk_other", "soul_id": "s"}
    incoming = store.triple_repo.add(_triple("bulk_b", "causes", "bulk_a"), user_data=scope)
    outgoing = store.triple_repo.add(_triple("bulk_a", "shapes", "bulk_c"), user_data=scope)
    ignored_predicate = store.triple_repo.add(_triple("bulk_a", "unrelated", "bulk_d"), user_data=scope)
    other = store.triple_repo.add(_triple("bulk_e", "causes", "bulk_a"), user_data=other_scope)
    expired = store.triple_repo.add(_triple("bulk_a", "parallels", "bulk_f"), user_data=scope)
    store.triple_repo.invalidate("bulk_a", "parallels", "bulk_f", scope=scope)

    edges = store.triple_repo.list_edges_for_memories(
        {"bulk_a"},
        {"causes", "shapes", "parallels"},
        where=scope,
    )

    assert {edge.id for edge in edges} == {outgoing.id, incoming.id}
    assert ignored_predicate.id not in {edge.id for edge in edges}
    assert other.id not in {edge.id for edge in edges}
    assert expired.id not in {edge.id for edge in edges}
