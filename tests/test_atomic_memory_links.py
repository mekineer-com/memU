from datetime import datetime

import pytest
from pydantic import BaseModel

from memu.app.service import MemoryService
from memu.database.models import Triple


class Scope(BaseModel):
    user_id: str
    soul_id: str


SCOPE = {"user_id": "TestOwner", "soul_id": "TestSoul"}


@pytest.fixture
def service(tmp_path):
    svc = MemoryService(
        blob_config={"resources_dir": str(tmp_path)},
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": Scope},
    )
    yield svc
    svc.database.close()


def memory(service, kind="knowledge", day=None, scope=SCOPE):
    return service.database.memory_item_repo.create_item(
        memory_type=kind, summary="The orchard", embedding=[1, 0], user_data=scope,
        happened_at=datetime.fromisoformat(day).astimezone() if day else None,
    )


def link(service, relation, left, right, action="add"):
    return service.graph_set_memory_link(
        action=action, relation=relation, from_ref=left.memory_ref, to_ref=right.memory_ref, where=SCOPE,
    )


def stored(service, left, relation, right):
    service.database.triple_repo.add(Triple(
        subject_id=left.id, subject_kind="memory", predicate=relation, object_id=right.id, object_kind="memory",
    ), user_data=SCOPE)


@pytest.mark.parametrize("relation", [
    "causes", "shapes", "evokes", "parallels", "conflicts_with", "part_of", "evolved_into",
])
def test_round_trip_and_replay_from_both_ends(service, relation):
    left, right = memory(service), memory(service, "episode", "2025-05-10")
    symmetric = relation in {"parallels", "conflicts_with"}
    result = link(service, relation, left, right)
    pair = {key: result[key] for key in ("from", "relation", "to")}
    assert result == {**pair, "changed": True, "dossier_usages": []}
    assert pair["relation"] == relation and {pair["from"], pair["to"]} == {1, 2}
    if not symmetric:
        assert pair["from"] == 1
    assert not link(service, relation, left, right)["changed"]
    if symmetric:
        assert not link(service, relation, right, left)["changed"]
    assert service.graph_memory("memory-ref:M1", where=SCOPE, include_ignored_mentions=True)["memory_links"] == [
        {**pair, "day": "2025-05-10"},
    ]
    assert service.graph_memory(right.id, where=SCOPE)["memory_links"] == [{**pair, "day": None}]
    edge, = service.database.triple_repo.list_edges_for_memories([left.id], [relation], SCOPE)
    assert edge.properties == {"source": "atomic"}
    assert link(service, relation, right, left, "remove")["changed"] is symmetric
    assert link(service, relation, left, right, "remove")["changed"] is not symmetric
    assert not link(service, relation, left, right, "remove")["changed"]
    assert not service.graph_memory(left.id, where=SCOPE)["memory_links"]
    assert link(service, relation, left, right)["changed"]
    assert service.database.memory_item_repo.list_items(SCOPE) == {left.id: left, right.id: right}


def test_pending_and_detail_preview_both_directions_including_approved_neighbor(service):
    left, right = memory(service), memory(service)
    link(service, "causes", left, right)
    expected = {"id": f"memory:{right.id}", "memory_ref": 2, "summary": right.summary,
                "relation": "causes", "outgoing": True}
    assert service.graph_memory(left.id, where=SCOPE)["related_memories"] == [expected]
    assert service.graph_memory(right.id, where=SCOPE)["related_memories"] == [
        {**expected, "id": f"memory:{left.id}", "memory_ref": 1, "outgoing": False}
    ]
    service.graph_approve_memory(right.id, where=SCOPE)
    pending, = service.graph_list_pending(where=SCOPE)["items"]
    assert pending["related_memories"] == [expected]


async def test_search_includes_links_outside_the_page_without_the_other_text(service):
    left = memory(service, day="2025-05-10")
    right = service.database.memory_item_repo.create_item(
        memory_type="knowledge", summary="Another place", embedding=[1, 0], user_data=SCOPE,
        happened_at=datetime(2025, 6, 12),
    )
    link(service, "evolved_into", left, right)
    link(service, "evokes", right, left)
    for query, hit in [("orchard", left), ("place", right), ("[M1]", left)]:
        result = await service.graph_search(query, where=SCOPE, mode="keyword", limit=1)
        node, = result["nodes"]
        assert node["memory_ref"] == hit.memory_ref
        assert "related_memories" not in node
        assert node["memory_links"] == service.graph_memory(hit.id, where=SCOPE)["memory_links"]
        assert len(node["memory_links"]) == 2
        assert all(set(edge) == {"from", "relation", "to", "day"} for edge in node["memory_links"])


def test_progression_branches_cycles_and_historical_marker(service):
    first, later, other, end = [memory(service, day=day) for day in ("2025-05-10", "2025-05-10", None, "2025-06-02")]
    with service.database._sessions.session() as session, session.begin():
        session.connection().exec_driver_sql(
            "INSERT INTO atomic_reflection_spans (user_id, soul_id, through_day) VALUES (?, ?, ?)",
            (SCOPE["user_id"], SCOPE["soul_id"], "2025-06-02"),
        )
    for target in (later, other, end):
        link(service, "evolved_into", first, target)
    edges = service.database.triple_repo.get_edges_from(first.id, "evolved_into", where=SCOPE)
    assert {edge.object_id for edge in edges if edge.properties.get("historical")} == {later.id, other.id}
    assert all(edge.properties["source"] == "atomic" for edge in edges)
    stored(service, later, "evolved_into", end)
    link(service, "evolved_into", first, end, "remove")
    assert {row["to"] for row in service.graph_memory(first.id, where=SCOPE)["memory_links"]} == {2, 3}
    with pytest.raises(ValueError, match="cycle"):
        link(service, "evolved_into", end, first)
    assert service.graph_memory(end.id, where=SCOPE)["memory_links"] == [
        {"from": 2, "relation": "evolved_into", "to": 4, "day": "2025-05-10"},
    ]


def test_inherited_edges_remove_all_originals_only_in_requested_direction(service):
    old, left, wrong, right = [memory(service) for _ in range(4)]
    stored(service, old, "evokes", wrong)
    stored(service, left, "evokes", wrong)
    stored(service, wrong, "evokes", old)
    stored(service, old, "shapes", wrong)
    stored(service, wrong, "superseded_by", right)
    repo = service.database.memory_item_repo
    repo.update_item(item_id=old.id, merged_into=left.id)
    assert not link(service, "evokes", left, right)["changed"]
    assert len(service.graph_memory(left.id, where=SCOPE)["memory_links"]) == 3
    repo.update_item(item_id=right.id, summary="Edited while reading")
    assert link(service, "evokes", left, right, "remove")["changed"]
    assert not link(service, "evokes", left, right, "remove")["changed"]
    remaining = service.graph_memory(left.id, where=SCOPE)["memory_links"]
    assert {(row["from"], row["relation"], row["to"]) for row in remaining} == {(4, "evokes", 2), (2, "shapes", 4)}
    for retired, survivor in ((old, left), (wrong, right)):
        node = service.graph_memory(retired.id, where=SCOPE)
        assert node["historical"] and node["memory_links"] == []
        assert node["successor_ids"] == [f"memory:{survivor.id}"]
        assert link(service, "evokes", retired, right) is None


def test_rejects_invalid_endpoints_and_hidden_predicates(service):
    first, second = memory(service), memory(service)
    episode, snapshot = memory(service, "episode"), memory(service, "narrative_self")
    stored(service, first, "evolved_into", snapshot)
    assert service.graph_memory(first.id, where=SCOPE)["memory_links"] == []
    assert link(service, "evokes", first, snapshot) is None
    for relation, left, right in [
        ("superseded_by", first, second), ("merged_into", first, second), ("caused_by", first, second),
        ("evokes", first, first), ("part_of", episode, first), ("part_of", first, second),
        ("part_of", memory(service, "reflection"), episode),
    ]:
        with pytest.raises(ValueError):
            link(service, relation, left, right)
    for field in ("user_id", "soul_id"):
        other = {**SCOPE, field: "Other"}
        a, b = memory(service, scope=other), memory(service, scope=other)
        assert service.graph_set_memory_link(
            action="add", relation="evokes", from_ref=a.memory_ref, to_ref=episode.memory_ref, where=other,
        ) is None
        link(service, "evokes", first, second)
        assert service.graph_memory(b.id, where=other)["memory_links"] == []


def test_combines_dossier_usages_and_rolls_back_when_write_fails(service, monkeypatch):
    left, right = memory(service), memory(service)
    store = service.database
    cited, filed = [store.memory_category_repo.get_or_create_category(
        name=name, description=name, embedding=[1, 0], user_data=SCOPE,
    ) for name in ("Garden", "Plants")]
    store.memory_category_repo.update_category(category_id=cited.id, summary="Garden [M2].")
    store.category_item_repo.link_item_category(left.id, cited.id, SCOPE)
    store.category_item_repo.link_item_category(right.id, filed.id, SCOPE)
    original = store.triple_repo.add

    def fail_after_add(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("failed")

    with monkeypatch.context() as patch:
        patch.setattr(store.triple_repo, "add", fail_after_add)
        with pytest.raises(RuntimeError, match="failed"):
            link(service, "evokes", left, right)
    result = link(service, "evokes", left, right)
    assert result["changed"]
    assert result["dossier_usages"] == []
    result = link(service, "evolved_into", left, right)
    assert result["changed"]
    assert result["dossier_usages"] == [
        {"id": f"category:{cited.id}", "name": "Garden", "cited": True},
        {"id": f"category:{filed.id}", "name": "Plants", "cited": False},
    ]
    assert link(service, "evolved_into", left, right)["dossier_usages"] == []
