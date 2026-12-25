from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from memu.app import memorize_persistence
from memu.app.memorize_dedupe import _memorize_dedupe_merge
from memu.app.service import MemoryService
from memu.database.models import Triple
from memu.database.sqlite.sqlite import SQLiteStore


class Scope(BaseModel):
    user_id: str
    soul_id: str


SCOPE = {"user_id": "TestOwner", "soul_id": "TestSoul"}


@pytest.fixture
def store():
    db = SQLiteStore(dsn="sqlite:///:memory:", scope_model=Scope)
    yield db
    db.close()


def add(store, summary, kind="knowledge", vector=(1, 0), scope=SCOPE, **kwargs):
    return store.memory_item_repo.create_item(
        summary=summary, memory_type=kind, embedding=list(vector), user_data=scope, **kwargs,
    )


async def compare(store, items, reply, *, budget=None, **state):
    client = SimpleNamespace(chat=AsyncMock(return_value=reply))
    if callable(reply):
        client.chat.side_effect = reply
    result = await _memorize_dedupe_merge(
        {"user": SCOPE, "store": store, "items": items, "compare_conversation": "A day in the greenhouse.",
         "soul_card": "I study botany.", **state},
        None, select_chat_client=Mock(return_value=client), profile="extract", input_budget=budget,
    )
    return result, client.chat


async def test_whole_segment_and_three_eligible_past_matches_each(store):
    past = [add(store, f"Old note {i}", vector=(1, i)) for i in range(1, 5)]
    add(store, "Excluded snapshot", "narrative_self")
    add(store, "Excluded reflection", "reflection")
    merged = add(store, "Excluded duplicate")
    store.memory_item_repo.update_item(item_id=merged.id, merged_into=past[0].id)
    add(store, "Excluded owner", scope={**SCOPE, "user_id": "Other"})
    add(store, "Excluded soul", scope={**SCOPE, "soul_id": "Other"})
    new = [add(store, f"New note {kind}", kind, speaker_label="Fern", source_role="peer",
               happened_at=datetime(2025, 3, 4, 12).astimezone())
           for kind in ("episode", "profile", "knowledge", "social", "behavior")]

    result, chat = await compare(store, new, "<connections/>", user_name="Fern")
    chat.assert_awaited_once()
    prompt = chat.await_args.args[0]
    assert "TestSoul" in chat.await_args.kwargs["system_prompt"]
    assert "Fern" in chat.await_args.kwargs["system_prompt"]
    assert "I study botany." in prompt and "A day in the greenhouse." in prompt
    assert prompt.count("Matches: [M1], [M2], [M3]") == len(new)
    assert prompt.count("New | 2025-03-04 |") == len(new)
    assert "peer (Fern)" in prompt
    assert prompt.count("Past | date unknown") == 3
    assert prompt.count("Old note 1") == 1
    assert "Excluded" not in prompt and "Old note 4" not in prompt
    assert result["items"] == new


async def test_only_listed_pairs_and_no_correction_of_unseen_copies(store):
    old = [add(store, "The plants need shade.", "profile", vector=(1, i / 10)) for i in range(4)]
    unrelated = add(store, "Red soil", vector=(0, 1))
    new = add(store, "The plants need sun.", source_role="peer", speaker_id="entity:fern")
    soil = add(store, "Sandy soil", vector=(0, 1))
    category = store.memory_category_repo.get_or_create_category(
        name="Plants", description="Plants", embedding=[1, 0], user_data=SCOPE,
    )
    store.memory_category_repo.update_category(category_id=category.id, summary="Plants [M1].")
    await compare(store, [new, soil], """
        <connections>
          <superseded_by wrong="[M1]" correct="[M6]"/>
          <superseded_by wrong="[M5]" correct="[M6]"/>
          <superseded_by wrong="[M4]" correct="[M6]"/>
          <superseded_by wrong="[M2]" correct="[M3]"/>
          <conflicts_with between="[M7]" and="[M5]"/>
          <conflicts_with between="[M5]" and="[M7]"/>
        </connections>""")
    assert set(store.memory_item_repo.list_items(SCOPE)) == {
        new.id, soil.id, unrelated.id, *(row.id for row in old[1:]),
    }
    edges = store.triple_repo.list_edges_for_memories([soil.id], ["conflicts_with"], SCOPE)
    assert len(edges) == 1 and {edges[0].subject_id, edges[0].object_id} == {unrelated.id, soil.id}


async def test_episode_protection_cited_keeper_and_branch_survival(store):
    past = add(store, "Started planting", "episode")
    cited = add(store, "Plot A", "profile")
    branch = add(store, "Expanded details of plot A", "behavior")
    other = add(store, "Another plot", "social")
    episode = add(store, "Planted herbs", "episode")

    def during_call(*args, **kwargs):
        category = store.memory_category_repo.get_or_create_category(
            name="Plots", description="Plots", embedding=[1, 0], user_data=SCOPE,
        )
        store.memory_category_repo.update_category(category_id=category.id, summary="Plots [M2] [M4].")
        return """<connections>
            <merged_into duplicate="[M2]" keep="[M3]"/>
            <merged_into duplicate="[M4]" keep="[M2]"/>
            <merged_into duplicate="[M4]" keep="[M1]"/>
            <merged_into duplicate="[M5]" keep="[M2]"/>
            <superseded_by wrong="[M1]" correct="[M3]"/>
            <part_of memory="[M3]" episode="[M5]"/>
            <part_of memory="[M4]" episode="[M1]"/>
            <part_of memory="[M2]" episode="[M5]"/>
        </connections>"""

    result, _ = await compare(store, [branch, other, episode], during_call,
                              relations=[SimpleNamespace(item_id=branch.id)])
    assert result["items"] == [other, episode] and result["relations"] == []
    assert set(store.memory_item_repo.list_items(SCOPE)) == {past.id, cited.id, other.id, episode.id}
    assert store.triple_repo.resolved_memory_edges(["part_of"], SCOPE) == [(cited.id, "part_of", episode.id)]


async def test_mixed_decisions_stale_endpoints_and_progression_protection(store):
    day = datetime(2024, 3, 4, tzinfo=UTC)
    rows = [add(store, f"Garden {i}", happened_at=day) for i in range(1, 8)]

    def during_call(*args, **kwargs):
        store.memory_item_repo.update_item(item_id=rows[0].id, summary="Edited")
        return """<connections>
            <superseded_by wrong="[M1]" correct="[M2]"/>
            <evolved_into earlier="[M1]" later="[M3]"/>
            <conflicts_with between="[M1]" and="[M4]"/>
            <merged_into duplicate="[M1]" keep="[M5]"/>
            <superseded_by wrong="[M2]" correct="[M3]"/>
            <merged_into duplicate="[M2]" keep="[M3]"/>
            <superseded_by wrong="[M2]" correct="[M2]"/>
            <merged_into duplicate="[M4]" keep="[M99]"/>
            <causes subject="[M5]" object="[M4]"/>
            <evolved_into earlier="[M6]" later="[M5]"/>
            <merged_into duplicate="[M5]" keep="[M7]"/>
        </connections>"""

    await compare(store, rows, during_call)
    edges = store.triple_repo.list_edges_for_memories(
        [row.id for row in rows], ["evolved_into", "conflicts_with", "superseded_by"], SCOPE,
    )
    edge, = edges
    assert (edge.subject_id, edge.object_id, edge.properties) == (rows[5].id, rows[4].id, {"source": "compare"})
    assert len(store.memory_item_repo.list_items(SCOPE)) == 6
    await compare(store, [rows[5], rows[6]], """
        <connections><merged_into duplicate="[M6]" keep="[M7]"/></connections>""")
    assert len(store.memory_item_repo.list_items(SCOPE)) == 6


@pytest.mark.parametrize("decisions", [
    '<superseded_by wrong="[M1]" correct="[M3]"/><superseded_by wrong="[M1]" correct="[M2]"/>',
    '<merged_into duplicate="[M1]" keep="[M2]"/><superseded_by wrong="[M1]" correct="[M3]"/>',
], ids=["two-corrections", "merge-before-correction"])
async def test_first_correction_wins_but_competing_merges_still_skip(store, decisions):
    wrong, copy, correct, ambiguous = [add(store, f"Orchard {n}") for n in range(4)]
    await compare(store, [copy, correct, ambiguous], f"""<connections>
        {decisions}
        <merged_into duplicate="[M4]" keep="[M2]"/>
        <merged_into duplicate="[M4]" keep="[M3]"/>
    </connections>""")
    edge, = store.triple_repo.get_edges_from(wrong.id, "superseded_by", where=SCOPE)
    assert edge.object_id == correct.id
    assert set(store.memory_item_repo.list_items(SCOPE)) == {copy.id, correct.id, ambiguous.id}


@pytest.mark.parametrize("tag,source,target", [
    ("superseded_by", "wrong", "correct"), ("merged_into", "duplicate", "keep"),
])
async def test_circular_retirements_keep_all_memories_active(store, tag, source, target):
    rows = [add(store, f"Garden {n}") for n in range(3)]
    decisions = "".join(
        f'<{tag} {source}="[M{a}]" {target}="[M{b}]"/>' for a, b in ((1, 2), (2, 3), (3, 1))
    )
    await compare(store, rows, f"<connections>{decisions}</connections>")
    assert set(store.memory_item_repo.list_items(SCOPE)) == {row.id for row in rows}


async def test_compare_skips_only_cycle_closing_progression(store):
    a, b, c, d = [add(store, f"Garden {n}") for n in range(4)]
    await compare(store, [a, b, c, d], """<connections>
        <evolved_into earlier="[M1]" later="[M2]"/>
        <evolved_into earlier="[M2]" later="[M3]"/>
        <evolved_into earlier="[M3]" later="[M1]"/>
        <evolved_into earlier="[M1]" later="[M4]"/>
    </connections>""")
    assert set(store.triple_repo.resolved_memory_edges(["evolved_into"], SCOPE)) == {
        (a.id, "evolved_into", b.id), (b.id, "evolved_into", c.id), (a.id, "evolved_into", d.id),
    }


async def test_progression_check_resolves_both_stored_and_proposed_endpoints_after_corrections(store):
    a, b, c, d = [add(store, f"Garden {n}") for n in range(4)]
    await compare(store, [a, b], """<connections>
        <evolved_into earlier="[M1]" later="[M2]"/>
    </connections>""")
    await compare(store, [c, d], """<connections>
        <evolved_into earlier="[M3]" later="[M1]"/>
        <superseded_by wrong="[M2]" correct="[M3]"/>
        <superseded_by wrong="[M3]" correct="[M4]"/>
    </connections>""")
    assert set(store.memory_item_repo.list_items(SCOPE)) == {a.id, d.id}
    assert store.triple_repo.resolved_memory_edges(["evolved_into"], SCOPE) == [(a.id, "evolved_into", d.id)]


async def test_correction_is_not_vetoed_by_a_cycle_in_existing_progressions(store):
    a, b, c = [add(store, f"Garden {n}") for n in range(3)]
    await compare(store, [a, b, c], """<connections>
        <evolved_into earlier="[M1]" later="[M2]"/>
        <evolved_into earlier="[M2]" later="[M3]"/>
    </connections>""")
    await compare(store, [c], '<connections><superseded_by wrong="[M3]" correct="[M1]"/></connections>')
    assert set(store.memory_item_repo.list_items(SCOPE)) == {a.id, b.id}


async def test_checkpoint_rolls_back_comparison_and_retry_can_commit(store):
    rows = [add(store, f"Plant {i}") for i in range(4)]
    reply = """<connections>
        <superseded_by wrong="[M1]" correct="[M2]"/>
        <merged_into duplicate="[M3]" keep="[M4]"/>
    </connections>"""

    with store._sessions.session() as session, session.begin():
        session.connection().exec_driver_sql("CREATE TABLE test_phase (phase TEXT)")
        session.connection().exec_driver_sql("INSERT INTO test_phase VALUES ('dedupe')")

    def complete(session):
        assert set(store.memory_item_repo.list_items(SCOPE, session=session)) == {rows[1].id, rows[3].id}
        session.connection().exec_driver_sql("UPDATE test_phase SET phase = 'review'")

    def fail(session):
        complete(session)
        raise RuntimeError("phase failed")

    with pytest.raises(RuntimeError, match="phase failed"):
        await compare(store, rows, reply, on_dedupe_complete=fail)
    assert len(store.memory_item_repo.list_items(SCOPE)) == 4
    with store._sessions.session() as session:
        assert session.connection().exec_driver_sql("SELECT phase FROM test_phase").scalar_one() == "dedupe"
    result, _ = await compare(store, rows, reply, on_dedupe_complete=complete)
    assert result["items"] == [rows[1], rows[3]]
    with store._sessions.session() as session:
        assert session.connection().exec_driver_sql("SELECT phase FROM test_phase").scalar_one() == "review"


async def test_compare_accepts_text_around_xml(store):
    old, new = add(store, "I kept a garden"), add(store, "I now rent an allotment")
    await compare(store, [new], 'One change.\n```xml\n<connections>'
                  '<evolved_into earlier="[M1]" later="[M2]"/></connections>\n```')
    assert store.triple_repo.resolved_memory_edges(["evolved_into"], SCOPE) == [
        (old.id, "evolved_into", new.id),
    ]
    await compare(store, [new], "No further changes. <connections/>")


async def test_no_pair_advances_without_ai_but_unreadable_or_over_budget_does_not(store):
    item = add(store, "Soil")
    checkpoint = Mock()
    _, chat = await compare(store, [item], "", on_dedupe_complete=checkpoint)
    chat.assert_not_awaited()
    checkpoint.assert_called_once()
    checkpoint.reset_mock()
    add(store, "Roots")
    for reply in ("", "<connections>", "<wrong/>", "<connections>unreadable</connections>",
                  "<connections><unknown/></connections>"):
        with pytest.raises(ValueError, match="Compare"):
            await compare(store, [item], reply, on_dedupe_complete=checkpoint)
    with pytest.raises(ValueError, match="input budget"):
        await compare(store, [item], "<connections/>", budget=1, on_dedupe_complete=checkpoint)
    checkpoint.assert_not_called()


async def test_empty_segment_needs_no_session_without_checkpoint(store, monkeypatch):
    monkeypatch.setattr(memorize_persistence, "_sqlite_write_session", lambda _: pytest.fail("unexpected transaction"))
    _, chat = await compare(store, [], "")
    chat.assert_not_awaited()


@pytest.mark.parametrize("change", ["delete", "merge", "supersede"])
async def test_inactive_target_during_call_rejects_merge(store, change):
    old, anchor = add(store, "Orchids"), add(store, "Grow orchids")

    def during_call(*args, **kwargs):
        if change == "delete":
            store.memory_item_repo.hard_delete_item(anchor.id, SCOPE)
        elif change == "merge":
            store.memory_item_repo.update_item(item_id=anchor.id, merged_into=add(store, "Other").id)
        else:
            store.triple_repo.add(Triple(
                subject_id=anchor.id, subject_kind="memory", predicate="superseded_by",
                object_id=add(store, "Correction").id, object_kind="memory",
            ), user_data=SCOPE)
        return '<connections><merged_into duplicate="[M1]" keep="[M2]"/></connections>'

    await compare(store, [anchor], during_call)
    assert old.id in store.memory_item_repo.list_items(SCOPE)


@pytest.mark.parametrize("change", ["candidate", "citation", "other_scope"])
async def test_reverse_order_merge_chain_rechecks_transferred_candidates_and_citations(store, change):
    items = [add(store, f"Garden {i}") for i in range(3)]

    def during_call(*args, **kwargs):
        if change == "candidate":
            for item, name in zip(items, ["First", None, "Second"], strict=True):
                candidate = store.dossier_candidate_repo.add_candidate(
                    proposed_name="Garden", item_id=item.id, where=SCOPE,
                )
                if name:
                    category = store.memory_category_repo.get_or_create_category(
                        name=name, description=name, embedding=[1, 0], user_data=SCOPE,
                    )
                    store.dossier_candidate_repo.resolve_candidates([candidate.id], category.id, SCOPE)
        else:
            category = store.memory_category_repo.get_or_create_category(
                name="Garden", description="Garden", embedding=[1, 0],
                user_data=SCOPE if change == "citation" else {**SCOPE, "soul_id": "OtherSoul"},
            )
            store.memory_category_repo.update_category(category_id=category.id, summary="Garden [M2].")
        return """<connections>
            <merged_into duplicate="[M2]" keep="[M3]"/>
            <merged_into duplicate="[M1]" keep="[M2]"/>
        </connections>"""

    await compare(store, items[:2], during_call)
    rows = store.memory_item_repo.list_items(SCOPE, include_merged=True)
    first, second, last = (rows[item.id] for item in items)
    assert first.merged_into == second.id
    assert second.merged_into == (last.id if change == "other_scope" else None)
    assert last.merged_into == (second.id if change == "citation" else None)


async def test_response_retains_dossier_transferred_to_old_survivor(tmp_path):
    service = MemoryService(
        blob_config={"resources_dir": str(tmp_path)},
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
        user_config={"model": Scope},
    )
    store = service.database
    old, new = add(store, "Fictional garden project"), add(store, "Garden project")
    cited, touched = [store.memory_category_repo.get_or_create_category(
        name=name, description=name, embedding=[1, 0], user_data=SCOPE,
    ) for name in ("Earlier garden", "New garden topic")]
    store.memory_category_repo.update_category(category_id=cited.id, summary="Garden [M1].")
    store.category_item_repo.link_item_category(old.id, cited.id, SCOPE)
    relation = store.category_item_repo.link_item_category(new.id, touched.id, SCOPE)
    try:
        state, _ = await compare(
            store, [new], '<connections><merged_into duplicate="[M2]" keep="[M1]"/></connections>',
            relations=[relation], category_ids=[touched.id],
        )
        await service._memorize_persist_and_index(state, None)
        response = service._memorize_build_response(state, None)["response"]
        assert response["items"] == response["relations"] == []
        assert [category["id"] for category in response["categories"]] == [touched.id]
        assert {(rel.item_id, rel.category_id) for rel in store.category_item_repo.list_relations(SCOPE)} == {
            (old.id, cited.id), (old.id, touched.id),
        }
    finally:
        store.close()
