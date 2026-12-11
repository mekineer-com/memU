import json
import asyncio
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from memu.app import memorize_parsing as parsing
from memu.app import memorize_segments
from memu.app.dossier_revision import estimate_prompt_tokens
from memu.app.memorize import SpeakerRosterEntry, StructuredMemoryEntry
from memu.app.service import MemoryService
from memu.database.models import Triple
from memu.utils.taxonomy import normalize_category_name


def _service() -> MemoryService:
    service = MemoryService(
        database_config={"metadata_store": {"provider": "sqlite", "dsn": "sqlite:///:memory:"}},
    )
    service._llm_clients["embedding"] = _EmbedStub()
    return service


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("identity", ["known", "unknown", "invalid"])
def test_extracted_summary_whitespace_does_not_depend_on_result_count(count, identity):
    service = _service()
    entry = StructuredMemoryEntry(
        memory_type="knowledge", content="  A fictional\n\t garden   plan\u00a0works.  ",
        categories=["Fictional Garden"], source_role="peer", confidence=0.8,
        source_message_ids=[2, 5], reflection_salience=0.7, emotional_intensity=0.4,
        replaces_previous_fact="Earlier fictional plan", entities=[{"name": "Fictional Garden", "type": "place"}],
        speaker_id="entity:fictional" if identity == "known" else None,
        speaker_label="Fictional Speaker", memory_date="2026-01-02", speaker_ref_invalid=identity == "invalid",
    )
    entries = [entry] if count == 1 else [entry, entry._replace(
        content="A fictional garden plan works.", confidence=0.5, source_message_ids=[8])]
    if count == 0:
        entries = []
    original = list(entries)
    result = service._prune_extracted_entry_duplicates(entries)
    expected = [item._replace(content="A fictional garden plan works.") for item in entries]
    if identity == "known":
        expected = expected[:1]
    assert result == expected
    assert entries == original
    assert service._prune_extracted_entry_duplicates(result) == result


@pytest.mark.parametrize("count", [1, 2])
def test_xml_extraction_summary_whitespace_is_consistent_after_parsing(count):
    service = _service()
    raw = "<item><memory><content>A fictional\n\t garden   plan works.</content></memory></item>"
    entries = service._parse_structured_entries(["knowledge"], [raw * count], default_source_message_ids=[2, 5])
    assert [entry.content for entry in entries] == ["A fictional garden plan works."] * count
    assert all(entry.source_message_ids == [2, 5] for entry in entries)


class _RouterStub:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.prompts: list[str] = []

    async def chat(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.payload


class _EmbedStub:
    def __init__(self) -> None:
        self.payloads: list[list[str]] = []

    async def embed(self, payloads: list[str]) -> list[list[float]]:
        self.payloads.append(list(payloads))
        return [[float(index), 1.0] for index, _payload in enumerate(payloads, start=1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["batch", "single"])
async def test_extraction_suggests_current_types_of_distinct_scoped_entities(monkeypatch, path):
    service = _service()
    scope = {"user_id": "Fictional Botanist", "soul_id": "Fictional Garden"}
    repo = service.database.entity_repo
    singleton = repo.create("Paper Spade", "artifact", scope)
    for index in range(2):
        item = service.database.memory_item_repo.create_item(
            memory_type="knowledge", summary=f"Using the Paper Spade, day {index}.",
            embedding=[0.1, 0.2], user_data=scope,
        )
        service.database.triple_repo.add(
            Triple(subject_id=item.id, subject_kind="memory", predicate="mentions",
                   object_id=singleton.id, object_kind="entity"),
            user_data=scope,
        )
        repo.create(f"Foreign Garden {index}", "foreign type", {**scope, "soul_id": "Other Garden"})
    repo.create("Paper Cove", "Place", scope)
    repo.create("Paper Marsh", "place", scope)
    repo.create("Paper Club", "club", scope)
    repo.create("Paper Guild", "club", scope)
    repo.create("Paper Fern", "plant  group", scope)
    repo.create("Paper Moss", "plant  group", scope)
    repo.create("Paper Oak", "plant group", scope)
    types = ["profile", "behavior", "knowledge", "social"]
    service.memorize_config.memory_types = types
    client = _RouterStub("<item></item>")
    monkeypatch.setattr(service, "_select_chat_client", lambda *_a, **_kw: client)

    async def route(*_args, **_kwargs):
        return types, [{"title": "Garden", "summary": "A garden story.",
                        "item": "A garden story.", "categories": [], "day": "2026-01-02"}]

    async def no_persistence(state, _context):
        state["response"] = {}
        return state

    monkeypatch.setattr(service, "_route_segment", route)
    monkeypatch.setattr(service, "_memorize_categorize_items", no_persistence)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", no_persistence)
    monkeypatch.setattr(service, "_memorize_persist_and_index", no_persistence)
    monkeypatch.setattr(service, "_memorize_build_response", lambda state, _context: state)
    raw = json.dumps([{"role": "user", "content": "A fictional garden story.",
                       "received_at": "2026-01-02T10:00:00+00:00"}])
    episode = {"text": raw, "message_indices": [0]}

    async def extract():
        if path == "batch":
            await service.memorize_segments_batch(
                modality="conversation", user=scope,
                segments=[{"resource_url": "memory://type-hint", "raw_text": raw, "segment": episode}],
            )
        else:
            await service._memorize_extract_items({
                "store": service.database, "user": scope, "modality": "conversation",
                "memory_types": types, "raw_text": raw, "episodes": [episode],
                "resource_url": "memory://type-hint", "local_path": None,
            }, {})

    await extract()
    hint = "Entity types you already use: club, Place, plant  group. Reuse one when it fits."
    assert len(client.prompts) == 4
    for prompt in client.prompts:
        assert f"## Entities:\nCommon nameable things, not abstract qualities or themes or schemas.\n{hint}\n" in prompt

    budget = estimate_prompt_tokens(client.prompts[0].replace(hint + "\n", ""))
    assert estimate_prompt_tokens(client.prompts[0]) > budget
    client.prompts.clear()
    monkeypatch.setattr(service, "_memorize_input_budget", lambda *_: budget)
    with pytest.raises(ValueError, match="Memorize profile prompt exceeds model input budget"):
        await extract()
    assert client.prompts == []

    client.prompts.clear()
    monkeypatch.setattr(service, "_memorize_input_budget", lambda *_: None)
    for entity in repo.list_all(where=scope):
        if entity.name in {"Paper Cove", "Paper Club", "Paper Fern"}:
            repo.delete(entity.id, where=scope)
    await extract()
    assert len(client.prompts) == 4
    assert all("Entity types you already use:" not in prompt for prompt in client.prompts)


@pytest.mark.parametrize("raw, expected", [
    ("C++", "c++"), ("C#", "c#"), ("Maria", "maria"), ("Mar\u00eda", "mar\u00eda"),
    ("\u0416\u0438\u0437\u043d\u044c", "\u0436\u0438\u0437\u043d\u044c"),
    ("\u4eba\u751f", "\u4eba\u751f"), ("CAF\u00c9 Plans", "caf\u00e9_plans"),
    ("Cafe\u0301_Plans", "caf\u00e9_plans"), ("  HEALTH__ goals ", "health_goals"),
    ("!!!", None), ("__  ", None),
])
def test_category_keys_preserve_meaningful_name_distinctions(raw, expected) -> None:
    assert normalize_category_name(raw) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["router", "knowledge", "late_type", "late_segment"])
@pytest.mark.parametrize("cli", [False, True])
async def test_import_batch_checks_rendered_prompts_on_selected_model(monkeypatch, stage, cli):
    service = _service()
    service.llm_profiles.profiles["default"].context_window_tokens = 100_000
    service.memorize_config.memory_types = ["knowledge"]
    if stage == "late_type":
        service.memorize_config.memory_types = ["profile", "knowledge"]
        build = service._build_memory_type_prompt
        monkeypatch.setattr(service, "_build_memory_type_prompt", lambda **kw:
            build(**kw) + ("fictional " * 30_000 if kw["memory_type"] == "knowledge" else ""))
    service.memorize_config.memory_extract_llm_profile = "extraction"
    profile = service.llm_profiles.profiles["default"]
    service.llm_profiles.profiles["extraction"] = profile.model_copy(update={
        "context_window_tokens": 100_000 if cli else (100 if stage == "router" else 30_000),
        "max_tokens": 10,
    })
    service._claude_code = cli
    service._claude_code_context_window_tokens = 100 if stage == "router" else 30_000
    client = _RouterStub(json.dumps({"excluded_types": [], "episodes": [{
        "title": "Garden", "episode_summary": "A small garden.", "episode_item": "A small garden.",
        "categories": ["Gardens"], "day": "2026-01-02",
    }]}))
    if stage == "late_type":
        async def chat(prompt):
            client.prompts.append(prompt)
            return client.payload if len(client.prompts) == 1 else (
                "<item><memory><content>A garden fact.</content><day>2026-01-02</day>"
                "<categories><category>Gardens</category></categories></memory></item>"
            )
        monkeypatch.setattr(client, "chat", chat)
    monkeypatch.setattr(service, "_select_chat_client", lambda *_a, **_kw: client)
    monkeypatch.setattr(service, "list_active_dossiers", lambda *_: [])
    async def anchors(*_a, **_kw):
        return None
    context_calls = 0
    async def dossier_context(*_a, **_kw):
        nonlocal context_calls
        context_calls += 1
        return {"categories_str": "Gardens", "narrative_self": "" if (
            stage == "late_type" or (stage == "late_segment" and context_calls == 1)
        ) else "x" * 100_000}
    async def unexpected_save(*_a, **_kw):
        pytest.fail("persistence must not start before all extraction prompts pass preflight")
    monkeypatch.setattr(service, "ensure_dossier_anchors", anchors)
    monkeypatch.setattr(service, "select_memorize_dossier_context", dossier_context)
    monkeypatch.setattr(service, "_memorize_categorize_items", unexpected_save)
    with pytest.raises(ValueError, match=f"Memorize {'knowledge' if stage in {'late_type', 'late_segment'} else stage} prompt exceeds model input budget"):
        await service.memorize_segments_batch(
            modality="conversation",
            segments=[{
                "resource_url": f"memory://import-{index}",
                "raw_text": json.dumps([{"role": "user", "content": "A garden story.",
                                         "received_at": "2026-01-02T10:00:00+00:00"}]),
                "segment": {"message_indices": [0]},
            } for index in range(2 if stage == "late_segment" else 1)],
            user={"user_id": "TestOwner", "soul_id": "TestSoul"},
            enforce_input_budget=True,
        )
    assert len(client.prompts) == (0 if stage == "router" else 2 if stage == "late_segment" else 1)
    assert service.database.memory_item_repo.list_items() == {}


@pytest.mark.asyncio
async def test_split_into_episodes_remains_bound_to_service(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()

    async def _fake_split(**kwargs):
        assert kwargs["memorize_config"] is service.memorize_config
        return [{"text": "A lively fictional moment.", "caption": None}]

    monkeypatch.setattr(memorize_segments, "_split_into_episodes", _fake_split)

    assert await service._split_into_episodes(
        local_path="fictional.txt",
        text="A lively fictional moment.",
        modality="document",
    ) == [{"text": "A lively fictional moment.", "caption": None}]


@pytest.mark.asyncio
async def test_route_segment_uses_size_based_episode_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    monkeypatch.setattr(service, "_estimate_text_tokens", lambda _text: 8_000)
    rows = [
        {
            "title": f"Moment {index}",
            "episode_summary": "A small story.",
            "episode_item": "A small story.",
            "categories": ["Daily life"],
            "day": "2026-01-02",
        }
        for index in range(4)
    ]
    client = _RouterStub(json.dumps({"excluded_types": [], "episodes": rows}))

    _routed, episodes = await service._route_segment(
        "fictional conversation",
        ["knowledge"],
        llm_client=client,
        source_days=["2026-01-02"],
    )

    assert len(episodes) == 4
    assert "Write episodes as 1-4 meaningful stories" in client.prompts[0]


@pytest.mark.asyncio
async def test_route_segment_scales_episode_guidance_without_discarding_valid_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    monkeypatch.setattr(service, "_estimate_text_tokens", lambda _text: 45_000)
    rows = [
        {
            "title": f"Moment {index}",
            "episode_summary": "A complete story.",
            "episode_item": "A compact story.",
            "categories": ["One", "Two", "Three", "Four"],
            "day": "2026-01-02",
        }
        for index in range(9)
    ]
    client = _RouterStub(json.dumps({"excluded_types": [], "episodes": rows}))

    _routed, episodes = await service._route_segment(
        "fictional long conversation",
        ["knowledge"],
        llm_client=client,
        source_days=["2026-01-02"],
    )

    assert "Write episodes as 1-8 meaningful stories" in client.prompts[0]
    assert len(episodes) == 9
    assert episodes[0]["categories"] == ["One", "Two", "Three"]


@pytest.mark.asyncio
async def test_route_segment_uses_excluded_types_model() -> None:
    service = _service()
    client = _RouterStub(
        '{"excluded_types": ["knowledge", "social"], "episodes": [{"title": "Anchor", "episode_summary": "Full story.", "episode_item": "Compact story.", "categories": ["Existing", "existing", "Existing_", "New domain", "Learning", "Health"], "day": "2026-01-02"}]}'
    )

    routed, episodes = await service._route_segment(
        "--- 2026-01-02 (today) ---\nepisode text",
        ["profile", "knowledge", "behavior", "social"],
        llm_client=client,
        source_days=["2026-01-02"],
        categories_prompt_str="- Existing: An existing dossier",
    )

    assert routed == ["profile", "behavior"]
    assert episodes == [{
        "title": "Anchor",
        "summary": "Full story.",
        "item": "Compact story.",
        "categories": ["Existing", "New domain", "Learning"],
        "day": "2026-01-02",
    }]
    assert "- Existing: An existing dossier" in client.prompts[0]
    assert "--- 2026-01-02 (today) ---" in client.prompts[0]


@pytest.mark.parametrize(
    "episode",
    [
        {
            "title": "Missing category", "episode_summary": "Short story.",
            "episode_item": "Compact story.", "day": "2026-01-02",
        },
        {
            "title": "Bad category", "episode_summary": "Short story.",
            "episode_item": "Compact story.", "categories": 42, "day": "2026-01-02",
        },
        {
            "title": "Bad day", "episode_summary": "Short story.",
            "episode_item": "Compact story.", "categories": ["Daily life"], "day": "2026-01-03",
        },
        {
            "title": "Missing item", "episode_summary": "Short story.",
            "episode_item": None, "categories": ["Daily life"], "day": "2026-01-02",
        },
    ],
)
@pytest.mark.asyncio
async def test_route_segment_rejects_required_episode_metadata_without_retry(
    episode: dict[str, object],
) -> None:
    service = _service()
    client = _RouterStub(json.dumps({"excluded_types": [], "episodes": [episode]}))

    with pytest.raises(ValueError):
        await service._route_segment(
            "episode text",
            ["profile"],
            llm_client=client,
            source_days=["2026-01-02"],
        )

    assert len(client.prompts) == 1


@pytest.mark.asyncio
async def test_persist_plan_uses_short_episode_summary_as_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    monkeypatch.setattr(service, "file_category_proposals", lambda **_kwargs: ([], []))
    embed_client = _EmbedStub()
    monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: embed_client)
    happened_at = datetime(2026, 1, 2, 10, tzinfo=UTC)

    state = await service._memorize_categorize_items({
        "segment_plans": [{
            "resource_url": "memory://episode",
            "text": "conversation",
            "caption": None,
            "episodes": [{
                "title": "Anchor",
                "summary": "Full short story.",
                "item": "Full short story.",
                "categories": ["Unmatched proposal"],
                "day": "2026-01-02",
            }],
            "entries": [],
            "message_happened_at_map": {},
            "source_day_happened_at": {"2026-01-02": happened_at},
            "segment_id": "chat:0-1",
            "message_indices": [2, 4],
            "segment_messages": [],
        }],
        "modality": "conversation", "local_path": None,
        "store": service.database, "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "conversation_id": "chat",
    }, SimpleNamespace())

    item = service.database.memory_item_repo.list_items(
        {"user_id": "TestOwner", "soul_id": "TestSoul"},
    )[state["items"][0].id]
    assert item.summary == "Anchor: Full short story."
    assert item.embedding == [1.0, 1.0]
    assert item.extra["episode_summary"] == "Full short story."
    assert item.extra["episode_categories"] == ["Unmatched proposal"]
    assert item.extra["memory_date"] == "2026-01-02"
    assert item.happened_at == happened_at
    assert item.source_message_ids == [2, 4]
    assert state["relations"] == []
    assert embed_client.payloads == [["Anchor: Full short story."]]


@pytest.mark.asyncio
async def test_episode_items_use_their_own_embeddings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    monkeypatch.setattr(service, "file_category_proposals", lambda **_kwargs: ([], []))
    embed_client = _EmbedStub()
    monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: embed_client)
    first_day = datetime(2026, 1, 2, 10, tzinfo=UTC)
    second_day = datetime(2026, 1, 3, 10, tzinfo=UTC)

    state = await service._memorize_categorize_items({
        "segment_plans": [{
            "resource_url": "memory://episode",
            "text": "conversation",
            "caption": "whole segment",
            "episodes": [
                {
                    "title": "Choice", "summary": "A fuller account of a choice.",
                    "item": "A compact choice.", "categories": ["Decisions"], "day": "2026-01-02",
                },
                {
                    "title": "Discovery", "summary": "A fuller account of a discovery.",
                    "item": "A compact discovery.", "categories": ["Learning"], "day": "2026-01-03",
                },
            ],
            "entries": [],
            "message_happened_at_map": {},
            "source_day_happened_at": {
                "2026-01-02": first_day,
                "2026-01-03": second_day,
            },
            "segment_id": "chat:0-1",
            "segment_messages": [],
        }],
        "modality": "conversation", "local_path": None,
        "store": service.database, "user": {"user_id": "TestOwner", "soul_id": "TestSoul"}, "conversation_id": "chat",
    }, SimpleNamespace())
    rows = service.database.memory_item_repo.list_items({"user_id": "TestOwner", "soul_id": "TestSoul"})
    created_items = [rows[item.id] for item in state["items"]]

    assert [item.summary for item in created_items] == [
        "Choice: A compact choice.",
        "Discovery: A compact discovery.",
    ]
    assert [item.embedding for item in created_items] == [[1.0, 1.0], [2.0, 1.0]]
    assert embed_client.payloads == [["whole segment"], [
        "Choice: A compact choice.",
        "Discovery: A compact discovery.",
    ]]
    assert [item.extra["episode_summary"] for item in created_items] == [
        "A fuller account of a choice.",
        "A fuller account of a discovery.",
    ]
    assert [item.happened_at for item in created_items] == [
        first_day, second_day,
    ]


@pytest.mark.asyncio
async def test_persist_plan_keeps_segment_local_path_without_flattened_copy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    service = _service()
    monkeypatch.setattr(service, "file_category_proposals", lambda **_kwargs: ([], []))
    service.fs.base = tmp_path / "resources"
    local_path = tmp_path / "st_chats" / "chat" / "segments" / "2026-01-01.json"
    local_path.parent.mkdir(parents=True)
    local_path.write_text("[]", encoding="utf-8")
    state = await service._memorize_categorize_items({
        "segment_plans": [{
            "resource_url": str(local_path),
            "text": "conversation",
            "caption": None,
            "episodes": [],
            "entries": [],
            "message_happened_at_map": {},
            "segment_id": "chat:0-1",
            "segment_messages": [{"role": "user", "content": "primary"}],
        }],
        "modality": "conversation", "local_path": str(local_path),
        "store": service.database, "user": {}, "conversation_id": "chat",
    }, SimpleNamespace())

    assert state["resources"][0].local_path == str(local_path)
    repo = service.database.resource_repo
    resource = next(iter(repo.list_resources().values()))
    updated = repo.create_resource(url=str(local_path), modality="conversation",
        local_path=str(local_path), caption=None, embedding=None, user_data={})
    assert updated.id == resource.id
    reloaded = repo.list_resources()[resource.id]
    assert reloaded.local_path == str(local_path)
    assert not (service.fs.base / "2026-01-01.jsonl").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("background_tokens,primary_tokens", [
    ((99,), 99), ((100,), 100), ((101,), 101), ((60, 60), 100), ((99, 100, 101), 101),
])
async def test_batch_saves_exact_supporting_block_and_complete_accepted_rows(
    monkeypatch, tmp_path, background_tokens, primary_tokens,
):
    service = _service()
    service.memorize_config.memory_types = ["knowledge"]
    cid = "sillytavern:fictional-personal"
    background = [{
        "conversation_id": f"whatsapp:group:fictional-workshop-{index}",
        "source_conversation_id": f"whatsapp:group:fictional-workshop-{index}", "memorize_chat": False,
        "source_label": "whatsapp:group", "chat_name": f"Workshop {index}",
        "role": "user", "speaker": "TestGuest", "content": f"BACKGROUND-{index} " * tokens,
        "received_at": "2026-01-01T10:00:00+00:00", "source_conversation_index": 20 + index,
    } for index, tokens in enumerate(background_tokens)]
    rows = [
        {"conversation_id": cid, "source_conversation_id": cid, "memorize_chat": True,
         "role": "user", "name": "TestOwner", "content": "PERSONAL " * primary_tokens,
         "received_at": "2026-01-02T10:00:00+00:00", "source_conversation_index": 10},
        *background,
        {"conversation_id": cid, "source_conversation_id": cid, "memorize_chat": True,
         "role": "assistant", "content": "A personal reply.",
         "received_at": "2026-01-02T10:01:00+00:00", "source_conversation_index": 11},
    ]
    raw_text = json.dumps(rows)
    source_file = tmp_path / "segment.json"
    source_file.write_text(raw_text, encoding="utf-8")
    prior = [{"source_conversation_id": row["source_conversation_id"], "source_label": "whatsapp:group",
              "chat_name": row["chat_name"], "summary": f"Prior work {index}.\n  Keep this exact paragraph.",
              "rolled_up": True} for index, row in enumerate(background)]
    routed = []
    extracted = []
    plans = []
    saved = []
    summarized = []
    client = _RouterStub(json.dumps({"excluded_types": [], "episodes": [{
        "title": "Personal", "episode_summary": "A personal story.", "episode_item": "A personal story.",
        "categories": ["Personal life"], "day": "2026-01-02",
    }]}))

    async def chat(prompt, system_prompt=None):
        client.prompts.append(prompt)
        if system_prompt is not None:
            groups = json.loads(prompt)["groups"]
            summarized.append(groups)
            return json.dumps({"summaries": [{"source_key": group["source_key"],
                                             "summary": f"Follow-up {group['source_key']}"} for group in groups]})
        if "# Output\nJSON only." in prompt:
            routed.append(prompt)
            return client.payload
        extracted.append(prompt)
        return ("<item><memory><source_role>user</source_role><content>TestOwner keeps a personal note.</content>"
                "<day>2026-01-02</day><confidence>0.80</confidence>"
                "<categories><category>Personal life</category></categories></memory></item>")

    estimate = memorize_segments._estimate_text_tokens
    sizes = {row["content"]: tokens for row, tokens in zip(background, background_tokens)}
    sizes[rows[0]["content"]] = primary_tokens
    monkeypatch.setattr(memorize_segments, "_estimate_text_tokens", lambda text: sizes.get(text, estimate(text)))
    monkeypatch.setattr(client, "chat", chat)

    categorize = service._memorize_categorize_items

    async def save(state, context):
        plans.extend(state["segment_plans"])
        return await categorize(state, context)

    async def noop(state, _context, **_kwargs):
        return state

    def on_saved(_session, _url, _ids):
        saved.append(json.loads(source_file.read_text(encoding="utf-8")))

    monkeypatch.setattr(service, "_select_chat_client", lambda *_a, **_kw: client)
    monkeypatch.setattr(service, "_memorize_categorize_items", save)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", noop)
    monkeypatch.setattr(service, "_memorize_persist_and_index", noop)
    await service.memorize_segments_batch(
        modality="conversation", conversation_id=cid,
        user={"user_id": "TestOwner", "soul_id": "TestSoul"},
        segments=[{"resource_url": str(source_file), "local_path": str(source_file), "raw_text": raw_text,
                   "segment": {"message_indices": list(range(len(rows))), "segment_id": f"{cid}:0-{len(rows)-1}",
                               "segment_background_context_rows": prior}}],
        on_segment_saved=on_saved,
    )
    plan, = plans
    envelope, = saved
    block = plan["segment_background_context"]
    assert len(routed) == len(extracted) == 1
    assert block and all(prompt.count(block) == 1 for prompt in (routed[0], extracted[0]))
    qualifying = [row for row, tokens in zip(background, background_tokens) if tokens >= 100]
    assert len(summarized) == bool(qualifying)
    assert len(client.prompts) == 2 + bool(qualifying)
    if qualifying:
        assert [group["source_key"] for group in summarized[0]] == [row["source_conversation_id"] for row in qualifying]
        for group, row in zip(summarized[0], qualifying):
            assert row["content"].strip() in group["messages"]
            assert "Prior work" not in group["messages"] and "PERSONAL" not in group["messages"]
    for row, tokens, old in zip(background, background_tokens, prior):
        assert block.count(f"[group][{row['chat_name']}]") == 1
        for prompt in (block, routed[0], extracted[0]):
            assert old["summary"] in prompt
            if tokens < 100:
                assert f"[TestGuest] {row['content']}" in prompt
            else:
                assert row["content"].split()[0] not in prompt
                assert f"Follow-up {row['source_conversation_id']}" in prompt
    for prompt in (routed[0], extracted[0]):
        assert rows[0]["content"] in prompt and "A personal reply." in prompt
    assert "PERSONAL" not in block and "A personal reply." not in block
    assert envelope == {
        "content": rows, "segment_background_context": block,
        "segment_background_conversation_ids": [row["source_conversation_id"] for row in background],
    }
    assert len(envelope["content"]) == len(rows) and len(plan["segment_messages"]) == 2
    assert plan["message_indices"] == [0, len(rows)-1]
    assert list(plan["source_day_happened_at"]) == ["2026-01-02"]
    assert plan["entries"][0].source_message_ids == [0, len(rows)-1]
    item, = [item for item in service.database.memory_item_repo.list_items().values()
             if item.memory_type == "knowledge"]
    assert item.source_message_ids == [0, len(rows)-1] and item.happened_at.date().isoformat() == "2026-01-02"


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", ["absent", "other_json", "wrong_count"])
async def test_supporting_envelope_requires_existing_message_file_and_complete_count(monkeypatch, tmp_path, existing):
    service = _service()
    monkeypatch.setattr(service, "file_category_proposals", lambda **_kwargs: ([], []))
    path = tmp_path / "source.json"
    original = {"note": "not a conversation"} if existing == "other_json" else []
    if existing != "absent":
        path.write_text(json.dumps(original), encoding="utf-8")
    accepted = [{"role": "user", "content": "A fictional primary row."}]
    state = {
        "segment_plans": [{"resource_url": str(path), "text": "primary text", "caption": None,
                           "episodes": [], "entries": [], "segment_id": "fictional:0-0",
                           "segment_messages": accepted, "segment_raw_text": json.dumps(accepted),
                           "segment_background_context": "Captured support."}],
        "modality": "conversation", "local_path": str(path), "store": service.database,
        "user": {}, "conversation_id": "fictional",
    }
    if existing == "wrong_count":
        with pytest.raises(ValueError, match="complete accepted message rows"):
            await service._memorize_categorize_items(state, {})
        assert service.database.resource_repo.list_resources() == {}
    else:
        await service._memorize_categorize_items(state, {})
    if existing == "absent":
        assert not path.exists()
    else:
        assert json.loads(path.read_text(encoding="utf-8")) == original


@pytest.mark.asyncio
async def test_context_only_plan_creates_nothing() -> None:
    service = _service()
    state = await service._memorize_categorize_items({
        "segment_plans": [{
            "resource_url": "memory://background",
            "text": "background context",
            "caption": None,
            "episodes": [],
            "entries": [],
            "segment_id": "background:0-1",
            "context_only": True,
        }],
        "modality": "conversation", "local_path": None,
        "store": service.database, "user": {}, "conversation_id": "background",
    }, SimpleNamespace())

    assert state["resources"] == []
    assert state["items"] == []
    assert state["pending_segment_ids"] == []
    assert service._llm_clients["embedding"].payloads == []
    assert service.database.resource_repo.list_resources() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("file_backed", [True, False])
@pytest.mark.parametrize("failure", [None, "preparation", "publication"])
async def test_categorize_prepares_without_write_lock_and_publishes_atomically(
    tmp_path, monkeypatch, file_backed, failure,
):
    path = tmp_path / "fictional.db"
    service = MemoryService(
        blob_config={"resources_dir": str(tmp_path / "resources")},
        database_config={"metadata_store": {"provider": "sqlite",
            "dsn": f"sqlite:///{path}" if file_backed else "sqlite:///:memory:"}},
        memorize_config={"enable_confidence_normalization": True},
    )
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    old_kwargs = {
        "memory_type": "knowledge", "summary": "Old garden plan", "embedding": [1.0, 0.0],
        "user_data": scope, "speaker_id": "entity:guest-a",
    }
    copies = [store.memory_item_repo.create_item(**old_kwargs) for _ in range(5)]
    old = copies[0]
    preserved = [store.memory_item_repo.create_item(**{**old_kwargs, **changes}) for changes in [
        {"summary": "Related garden plan", "embedding": [1.0, 0.1]},
        {"memory_type": "profile"}, {"source_role": "user"},
        {"speaker_id": "entity:guest-b"}, {"speaker_id": None}, {"speaker_id": ""},
        {"user_data": {**scope, "user_id": "OtherTestOwner"}},
        {"user_data": {**scope, "soul_id": "OtherTestSoul"}},
    ]]
    merged = store.memory_item_repo.create_item(**old_kwargs)
    store.memory_item_repo.update_item(item_id=merged.id, merged_into=old.id)
    superseded = store.memory_item_repo.create_item(**old_kwargs)
    store.triple_repo.add(Triple(
        subject_id=superseded.id, subject_kind="memory", predicate="evolved_into",
        object_id=old.id, object_kind="memory", source_memory_id=old.id,
    ), user_data=scope)
    initial_rows = store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)
    with store._sessions.session() as session:
        session.connection().exec_driver_sql("CREATE TABLE checkpoint (value INTEGER)")
        session.commit()
    entries = [StructuredMemoryEntry(
        memory_type="knowledge", content=text, categories=[], source_role=None,
        confidence=0.8, source_message_ids=[0], reflection_salience=0.7,
        replaces_previous_fact="Old garden plan", memory_date="2026-01-02",
        entities=[{"name": "Fictional Garden", "type": "place"}],
        speaker_id="entity:guest-a",
    ) for text in ["New garden plan", "Another garden detail"]]
    entries.insert(0, entries[0]._replace(content=old.summary, replaces_previous_fact=None))
    payloads = []

    class Embed:
        async def embed(self, texts):
            payloads.append(texts)
            await asyncio.sleep(0)
            if file_backed:
                # A synchronous competitor would block the holder's event loop in the old flow.
                with sqlite3.connect(path, timeout=0.08) as conn:
                    conn.execute("INSERT INTO checkpoint VALUES (0)")
            if texts == [entry.content for entry in entries] and failure == "preparation":
                raise RuntimeError("preparation failed")
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(service, "_select_embedding_client", lambda _ctx: Embed())
    monkeypatch.setattr(service, "_normalize_confidence", lambda rows: [
        entry._replace(confidence=0.3) for entry in rows
    ])
    def saved(session, url, pending):
        assert url == "memory://prepared" and pending == ["chat:0-1"]
        session.connection().exec_driver_sql("INSERT INTO checkpoint VALUES (1)")
        if failure == "publication":
            raise RuntimeError("publication failed")

    copy_reads = []
    list_items = store.memory_item_repo.list_items
    def bounded_copies(where=None, **kwargs):
        assert where == {**scope, "memory_type": "knowledge", "summary": old.summary,
                         "speaker_id": old.speaker_id, "source_role": old.source_role}
        assert kwargs["session"] is not None and kwargs["include_embeddings"] is False
        copy_reads.append(where)
        return list_items(where, **kwargs)

    state = {
        "segment_plans": [{"resource_url": "memory://prepared", "text": "A fictional conversation",
            "caption": "Segment caption", "segment_id": "chat:0-1", "entries": entries,
            "extract_model": "fictional-model", "source_day_happened_at": {
                "2026-01-02": datetime(2026, 1, 2, tzinfo=UTC)}, "episodes": [{
                "title": "Garden", "summary": "A garden story", "item": "A garden plan",
                "categories": [], "day": "2026-01-02"}]}],
        "modality": "conversation", "local_path": None, "store": store,
        "user": scope, "conversation_id": "chat", "on_segment_saved": saved,
    }
    with monkeypatch.context() as reads:
        reads.setattr(store.memory_item_repo, "list_items", bounded_copies)
        if failure:
            with pytest.raises(RuntimeError, match=f"{failure} failed"):
                await service._memorize_categorize_items(state, {})
        else:
            await service._memorize_categorize_items(state, {})
    assert bool(copy_reads) == (failure != "preparation")
    rows = store.memory_item_repo.list_items(scope, include_superseded=True, include_merged=True)
    resources = store.resource_repo.list_resources(scope)
    with store._sessions.session() as session:
        assert session.connection().exec_driver_sql(
            "SELECT count(*) FROM checkpoint WHERE value = 1",
        ).scalar_one() == (0 if failure else 1)
    assert len(resources) == (0 if failure else 1)
    assert len(rows) == len(initial_rows) + (0 if failure else 4)
    assert len({item.memory_ref for item in rows.values()}) == len(rows)
    assert payloads[:3] == [["Segment caption"], ["Garden: A garden plan"], [entry.content for entry in entries]]
    assert len(payloads) == (3 if failure == "preparation" else 4)
    if failure == "preparation":
        assert not (tmp_path / "resources" / "prepared.txt").exists()
    active = store.memory_item_repo.list_items(scope)
    if not failure:
        episode, restatement, first, second = state["items"]
        assert episode.memory_ref < restatement.memory_ref < first.memory_ref < second.memory_ref
        assert first.summary == "New garden plan"
        assert first.embedding == [1.0, 0.0] and first.extra["model"] == "fictional-model"
        assert payloads[-1] == ["Old garden plan", "Old garden plan"]
        assert restatement.summary == old.summary
        assert {restatement.id, first.id, second.id} <= active.keys()
        assert not store.triple_repo.get_edges_from(restatement.id, "evolved_into", where=scope)
        assert store.triple_repo.get_edges_from(first.id, "mentions", where=scope)
    for copy in copies:
        edges = store.triple_repo.get_edges_from(copy.id, "evolved_into", where=scope)
        assert [edge.object_id for edge in edges] == ([] if failure else [first.id])
        assert (copy.id in active) == bool(failure)
    for item in preserved:
        assert store.memory_item_repo.get_item(item.id) is not None
        assert not store.triple_repo.get_edges_from(item.id, "evolved_into")
    assert rows[merged.id].merged_into == old.id
    edges = store.triple_repo.get_edges_from(superseded.id, "evolved_into", where=scope)
    assert [edge.object_id for edge in edges] == [old.id]
    store.close()


@pytest.mark.asyncio
async def test_persist_index_skips_dynamic_review_without_new_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()

    async def _unexpected(**_kwargs):
        raise AssertionError("memorize without new items must not process old dossier candidates")

    monkeypatch.setattr(service, "prepare_dynamic_category_review", _unexpected)
    state = {"items": [], "store": service.database, "user": {"user_id": "person", "soul_id": "soul"}}

    assert await service._memorize_persist_and_index(state, None) is state


@pytest.mark.asyncio
async def test_persist_index_processes_committed_candidate_work_without_new_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    called = False

    async def _prepare(**_kwargs):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr(service, "prepare_dynamic_category_review", _prepare)
    state = {
        "items": [],
        "active_candidate_work_committed": True,
        "store": service.database,
        "user": {"user_id": "person", "soul_id": "soul"},
    }

    assert await service._memorize_persist_and_index(state, None) is state
    assert called


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["dedupe", "review"])
async def test_resume_segment_reads_original_rows_and_skips_completed_dedupe(monkeypatch, phase):
    service = _service()
    service.llm_profiles.profiles["default"].context_window_tokens = 100_000
    store = service.database
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    for segment_id, resource_scope in (
        ("segment", scope), ("empty", scope),
        ("segment", {**scope, "soul_id": "OtherTestSoul"}),
        ("foreign", {**scope, "soul_id": "OtherTestSoul"}),
        ("foreign", {**scope, "user_id": "OtherTestOwner"}),
    ):
        store.resource_repo.create_resource(
            url=segment_id, modality="conversation", local_path=segment_id,
            caption=None, embedding=None, user_data=resource_scope, segment_id=segment_id,
        )
    items = [store.memory_item_repo.create_item(
        memory_type="knowledge", summary=f"Fictional memory {i}", embedding=[1.0, 0.0],
        user_data=scope, segment_id="segment", source_role="user",
    ) for i in range(3)]
    store.memory_item_repo.create_item(
        memory_type="knowledge", summary="Another fictional Soul's memory", embedding=[1.0, 0.0],
        user_data={"user_id": "TestOwner", "soul_id": "OtherTestSoul"}, segment_id="segment",
    )
    store.memory_item_repo.update_item(item_id=items[0].id, merged_into=items[1].id)
    from memu.database.models import Triple
    store.triple_repo.add(Triple(subject_id=items[1].id, subject_kind="memory",
        predicate="evolved_into", object_id=items[2].id, object_kind="memory"), user_data=scope)
    dedupes, reviews = [], []
    async def dedupe(state, _context):
        dedupes.append([item.id for item in state["items"]])
        return state
    async def review(state, _context, *, enforce_input_budget):
        reviews.append(([item.id for item in state["items"]], enforce_input_budget))
        assert state["active_candidate_work_committed"]
        return state
    monkeypatch.setattr(service, "_memorize_dedupe_merge", dedupe)
    monkeypatch.setattr(service, "_memorize_persist_and_index", review)
    list_items = store.memory_item_repo.list_items
    monkeypatch.setattr(store.memory_item_repo, "list_items", lambda *args, **kwargs:
        dict(sorted(list_items(*args, **kwargs).items(), key=lambda row: row[1].memory_ref, reverse=True)))
    with pytest.raises(ValueError, match="'soul_id' is missing/blank"):
        await service.resume_memorize_segment(
            segment_id="segment", phase=phase, user={"user_id": "TestOwner"},
            on_dedupe_complete=lambda _session: None,
        )
    for segment_id in ("missing", "foreign"):
        with pytest.raises(RuntimeError, match="exactly one scoped Resource"):
            await service.resume_memorize_segment(
                segment_id=segment_id, phase=phase, user=scope,
                on_dedupe_complete=lambda _session: None,
            )
    assert not dedupes and not reviews
    await service.resume_memorize_segment(
        segment_id="segment", phase=phase, user=scope,
        on_dedupe_complete=lambda _session: None, enforce_input_budget=True,
    )
    assert dedupes == ([[item.id for item in items]] if phase == "dedupe" else [])
    assert reviews == [([item.id for item in items], True)]
    await service.resume_memorize_segment(
        segment_id="empty", phase=phase, user=scope,
        on_dedupe_complete=lambda _session: None,
    )
    assert reviews[-1] == ([], False)
    assert dedupes == ([[item.id for item in items], []] if phase == "dedupe" else [])
    store.resource_repo.create_resource(
        url="duplicate", modality="conversation", local_path="duplicate",
        caption=None, embedding=None, user_data=scope, segment_id="segment",
    )
    with pytest.raises(RuntimeError, match="exactly one scoped Resource"):
        await service.resume_memorize_segment(
            segment_id="segment", phase=phase, user=scope,
            on_dedupe_complete=lambda _session: None,
        )
    assert len(reviews) == 2
    assert len(dedupes) == (2 if phase == "dedupe" else 0)


@pytest.mark.asyncio
async def test_batch_router_failure_stops_before_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()
    actual_route = service._route_segment
    persistence_started = False

    async def _fail_route(segment_text, memory_types, *_args, **_kwargs):
        return await actual_route(
            segment_text,
            memory_types,
            llm_client=_RouterStub("not-json-and-no-json-blob"),
            source_days=_kwargs["source_days"],
        )

    async def _mark_persistence(*_args, **_kwargs):
        nonlocal persistence_started
        persistence_started = True
        raise AssertionError("persistence must not start after router failure")

    monkeypatch.setattr(service, "_route_segment", _fail_route)
    monkeypatch.setattr(service, "_memorize_categorize_items", _mark_persistence)
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])

    with pytest.raises(ValueError, match="Router reply invalid"):
        await service.memorize_segments_batch(
            modality="conversation",
            segments=[
                {
                    "resource_url": "memory://segment",
                    "raw_text": json.dumps([{
                        "role": "user", "content": "ordinary exchange",
                        "received_at": "2026-01-02T10:00:00-05:00",
                    }]),
                    "segment": {"message_indices": [0], "context_only": False},
                }
            ],
            user={"user_id": "test-user", "soul_id": "TestSoul"},
        )

    assert persistence_started is False


@pytest.mark.asyncio
async def test_batch_rejects_active_segment_without_source_date(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()

    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])

    with pytest.raises(ValueError, match="has no source date"):
        await service.memorize_segments_batch(
            modality="conversation",
            segments=[{
                "resource_url": "memory://undated",
                "raw_text": json.dumps([{"role": "user", "content": "undated"}]),
                "segment": {"message_indices": [0], "context_only": False},
            }],
            user={"user_id": "test-user", "soul_id": "test-soul"},
        )


@pytest.mark.asyncio
async def test_batch_excludes_image_marker_from_episode_text(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()

    async def _render(*, background_messages, **_kwargs):
        assert background_messages == []
        return "", []

    async def _stop_after_render(segment_text, *_args, **_kwargs):
        assert "A fictional caption." in segment_text
        assert "Shared a photo." not in segment_text
        raise RuntimeError("render verified")

    monkeypatch.setattr(service, "_render_episode_with_background_context", _render)
    monkeypatch.setattr(service, "_route_segment", _stop_after_render)
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])

    with pytest.raises(RuntimeError, match="render verified"):
        await service.memorize_segments_batch(
            modality="conversation",
            segments=[{
                "resource_url": "memory://image-turn",
                "raw_text": json.dumps([
                    {
                        "role": "user",
                        "content": "Shared a photo.",
                        "event_kind": "image",
                        "media_ref": "mentra_media/fictional/image.png",
                        "received_at": "2026-01-02T10:00:00-05:00",
                    },
                    {
                        "role": "assistant",
                        "content": "A fictional caption.",
                        "received_at": "2026-01-02T10:00:01-05:00",
                    },
                ]),
                "segment": {"message_indices": [0, 1], "context_only": False},
            }],
            user={"user_id": "test-user", "soul_id": "TestSoul"},
        )


@pytest.mark.asyncio
async def test_image_only_batch_stops_before_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()

    async def _unexpected(*_args, **_kwargs):
        raise AssertionError("image marker must not reach extraction")

    monkeypatch.setattr(service, "_route_segment", _unexpected)
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])

    with pytest.raises(ValueError, match="has no source date"):
        await service.memorize_segments_batch(
            modality="conversation",
            segments=[{
                "resource_url": "memory://image-only",
                "raw_text": json.dumps([{
                    "role": "user",
                    "content": "Shared a photo.",
                    "event_kind": "image",
                    "media_ref": "mentra_media/fictional/image.png",
                    "received_at": "2026-01-02T10:00:00-05:00",
                }]),
                "segment": {"message_indices": [0], "context_only": False},
            }],
            user={"user_id": "test-user", "soul_id": "TestSoul"},
        )


@pytest.mark.asyncio
async def test_context_only_batch_skips_llm_and_returns_plural_empty_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()

    async def _unexpected(*_args, **_kwargs):
        raise AssertionError("context-only batch must not call an LLM")

    async def _categorize_empty(state, _step_context):
        assert state["segment_plans"][0]["context_only"] is True
        state.update(resources=[], items=[], relations=[], pending_segment_ids=[])
        return state

    async def _noop_step(state, _step_context):
        return state

    def _build_empty(state, _step_context):
        state["response"] = {
            "resources": [],
            "items": [],
            "categories": [],
            "relations": [],
            "pending_segment_ids": [],
        }
        return state

    monkeypatch.setattr(service, "_route_segment", _unexpected)
    monkeypatch.setattr(service, "_generate_entries_from_text", _unexpected)
    monkeypatch.setattr(
        service,
        "_select_embedding_client",
        lambda *_args, **_kwargs: pytest.fail("context-only batch must not select an embedding client"),
    )
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])
    monkeypatch.setattr(service, "_memorize_categorize_items", _categorize_empty)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", _noop_step)
    monkeypatch.setattr(service, "_memorize_persist_and_index", _noop_step)
    monkeypatch.setattr(service, "_memorize_build_response", _build_empty)

    responses = await service.memorize_segments_batch(
        modality="conversation",
        segments=[
            {
                "resource_url": "memory://background",
                "raw_text": json.dumps(
                    [{"role": "user", "content": "background", "memorize_chat": False}]
                ),
                "segment": {"message_indices": [0], "context_only": True},
            }
        ],
        user={"user_id": "test-user", "soul_id": "TestSoul"},
    )

    assert responses == [
        {
            "resources": [],
            "items": [],
            "categories": [],
            "relations": [],
            "pending_segment_ids": [],
        }
    ]
    assert service.database.memory_category_repo.list_categories(
        {"user_id": "test-user", "soul_id": "TestSoul"}
    ) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce_budget", [False, True])
async def test_batch_full_exclusion_runs_all_types_and_keeps_episodes(
    monkeypatch: pytest.MonkeyPatch, enforce_budget, caplog,
) -> None:
    service = _service()
    service.llm_profiles.profiles["default"].context_window_tokens = 100_000
    service.memorize_config.memory_types = ["profile", "knowledge"]
    actual_route = service._route_segment
    routed_types: list[str] = []
    persisted_episodes: list[dict[str, str]] = []

    async def _route(segment_text, memory_types, *_args, **_kwargs):
        return await actual_route(
            segment_text,
            memory_types,
            llm_client=_RouterStub(
                '{"excluded_types": ["profile", "knowledge"], "episodes": '
                '[{"title": "Anchor", "episode_summary": "Full story.", "episode_item": "Full story.", '
                '"categories": ["Daily life"], "day": "2026-01-02"}]}'
            ),
            source_days=_kwargs["source_days"],
        )

    async def _capture_extract(*, memory_types, **_kwargs):
        assert _kwargs["user_id"] == "test-user"
        assert _kwargs["input_budget"] == (80_000 if enforce_budget else None)
        routed_types.extend(memory_types)
        return []

    async def _capture_categorize(state, _step_context):
        persisted_episodes.extend(state["segment_plans"][0]["episodes"])
        state.update(resources=[], items=[], relations=[], pending_segment_ids=[])
        return state

    async def _noop_step(state, _step_context):
        return state

    async def _persist(state, _step_context, **kwargs):
        assert kwargs.get("enforce_input_budget", False) is enforce_budget
        return state

    def _build_empty(state, _step_context):
        state["response"] = {"resources": [], "items": [], "categories": [], "relations": [], "pending_segment_ids": []}
        return state

    monkeypatch.setattr(service, "_route_segment", _route)
    monkeypatch.setattr(service, "_generate_entries_from_text", _capture_extract)
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])
    monkeypatch.setattr(service, "_memorize_categorize_items", _capture_categorize)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", _noop_step)
    monkeypatch.setattr(service, "_memorize_persist_and_index", _persist)
    monkeypatch.setattr(service, "_memorize_build_response", _build_empty)

    await service.memorize_segments_batch(
        modality="conversation",
        segments=[
            {
                "resource_url": "memory://segment",
                "raw_text": json.dumps([{
                    "role": "user", "content": "ordinary story",
                    "received_at": "2026-01-02T10:00:00-05:00",
                }]),
                "segment": {"message_indices": [0], "context_only": False},
            }
        ],
        user={"user_id": "test-user", "soul_id": "TestSoul"},
        enforce_input_budget=enforce_budget,
    )

    assert routed_types == ["profile", "knowledge"]
    assert "excluded every configured memory type" in caplog.text
    assert persisted_episodes == [{
        "title": "Anchor",
        "summary": "Full story.",
        "item": "Full story.",
        "categories": ["Daily life"],
        "day": "2026-01-02",
    }]


def test_parse_memory_type_response_xml_raises_on_unsalvageable_xml() -> None:
    # "<item><memory></item>" is malformed AND unsalvageable — both passes fail
    bad_xml = "<item><memory></item>"
    with pytest.raises(ValueError, match="unparseable"):
        parsing._parse_memory_type_response_xml(bad_xml)


@pytest.mark.parametrize("raw", ["<item></item>", "<item/>", "<item />"])
def test_parse_memory_type_response_xml_returns_empty_for_valid_xml_no_memories(raw) -> None:
    # Valid XML with <item> root but no <memory> elements is a legitimate zero-item reply
    result = parsing._parse_memory_type_response_xml(raw)
    assert result == []


@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_preserves_child_text(roots) -> None:
    raw = (
        "<item><memory><content><b>I</b> do not <i>like</i> mushrooms.</content>"
        "<day>2026-<b>10</b>-10</day><categories><category><b>Garden</b> Plans</category></categories>"
        "<source_role><b>pe</b>er</source_role><speaker_ref>entity:<b>guest</b></speaker_ref>"
        "<confidence><b>0.</b>85</confidence><reflection_salience><b>0.</b>7</reflection_salience>"
        "<emotional_intensity><b>0.</b>6</emotional_intensity>"
        "<replaces_previous_fact>I <b>liked</b> mushrooms.</replaces_previous_fact>"
        "<entities><entity><name><b>Fictional</b> Garden</name><type>pl<b>ac</b>e</type>"
        "</entity></entities></memory></item>"
    )
    assert parsing._parse_memory_type_response_xml(raw * roots) == [{
        "content": "I do not like mushrooms.", "day": "2026-10-10", "categories": ["Garden Plans"],
        "source_role": "peer", "speaker_ref": "entity:guest", "confidence": 0.85,
        "reflection_salience": 0.7, "emotional_intensity": 0.6,
        "replaces_previous_fact": "I liked mushrooms.",
        "entities": [{"name": "Fictional Garden", "type": "place"}],
    }] * roots


@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_does_not_extract_nested_quote(roots) -> None:
    raw = "<item><memory><content>Quoted <memory><content>inner fact</content></memory> tail.</content></memory></item>"
    assert parsing._parse_memory_type_response_xml(raw * roots) == [{"content": "Quoted inner fact tail."}] * roots


@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_preserves_cdata_and_ordinary_text(roots) -> None:
    raw = (
        "<item><memory><content><![CDATA[R&D\nR&amp;D; 2 < 3; <memory>literal</memory>]]>"
        " & outside &amp; encoded</content></memory></item>"
    )
    assert parsing._parse_memory_type_response_xml(raw * roots) == [{
        "content": "R&D\nR&amp;D; 2 < 3; <memory>literal</memory> & outside & encoded",
    }] * roots


@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_preserves_entities_and_bare_ampersands(roots) -> None:
    raw = (
        "<item><memory><content>R&amp;D & testing &lt;ok&gt; &quot;yes&quot; "
        "&apos;x&apos; &#38; &#x26; &amp;amp; &unknown;</content>"
        "<categories><category>R&amp;D</category></categories></memory></item>"
    )
    parsed = parsing._parse_memory_type_response_xml(raw * roots)
    assert parsed == [{
        "content": 'R&D & testing <ok> "yes" \'x\' & & &amp; &unknown;',
        "categories": ["R&D"],
    }] * roots


@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_preserves_literal_less_than_in_content(roots) -> None:
    comparison = "tea<coffee; Fictional A's and Fictional B's view -> settled. a<b!; x<y? ok; Guest<Other's car; a<b\"yes\""
    raw = (
        "<item><memory><content>I felt loved <3; 2 < 3; x < y; a<b; R&D; "
        f"{comparison} "
        "<![CDATA[literal </content> <3 &lt;]]> <b>still here</b> "
        '<b title="x > y">double</b> <i title=\'x > y\'>single</i> '
        "<memory><content>quoted inner</content></memory> <\u00e9>then</\u00e9> <3 <"
        "</content></memory></item>"
    )
    assert parsing._parse_memory_type_response_xml(raw * roots) == [{
        "content": f"I felt loved <3; 2 < 3; x < y; a<b; R&D; {comparison} literal </content> <3 &lt; still here double single quoted inner then <3 <",
    }] * roots


@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_preserves_literal_prose_fields(roots) -> None:
    comparison = "tea<coffee; Fictional A's and Fictional B's view -> settled. a<b!; x<y? ok; Guest<Other's car; a<b\"yes\""
    raw = (
        "<item><memory><content>New fact.</content>"
        "<replaces_previous_fact>rent was <$900 &nbsp;</replaces_previous_fact>"
        f"<categories><category>{comparison}</category><category/></categories>"
        "<entities><entity><name>price <$900</name><type>size <3</type></entity>"
        "</entities></memory></item>"
    )
    assert parsing._parse_memory_type_response_xml(raw * roots) == [{
        "content": "New fact.", "replaces_previous_fact": "rent was <$900 &nbsp;",
        "categories": [comparison], "entities": [{"name": "price <$900", "type": "size <3"}],
    }] * roots


@pytest.mark.parametrize("raw", [
    "<item><1memory/></item>",
    "<item>< memory/></item>",
    "<item><memory><content>Valid.</content></memory><3</item>",
    '<item><memory><content kind="empty"/><3</memory></item>',
    "<item><memory><content>Valid.</content></memory><!-- <content> --><3</item>",
    "<item><memory><content>Valid.</content></memory><?note <content> ?><3</item>",
    "<item><memory><content>Broken <b>prose</content></memory></item>",
    "<item><memory><content>Broken <\u00e9>prose</content></memory></item>",
    '<item><memory><content>Broken <b title="R&D">prose</b></content></memory></item>',
    '<item><memory><content>Broken <b title="unfinished</content></memory></item>',
    "<item><memory><content>Broken <b title=unquoted>prose</b></content></memory></item>",
    "<item><memory><contentment>Not prose <3</contentment></memory></item>",
    "<item><memory><content>Broken <b!>prose</content></memory></item>",
    '<item><memory><content>Broken <b"oops">prose</content></memory></item>',
    "<item><memory><content>Broken <b'oops'>prose</content></memory></item>",
    "<item><memory><content>Valid.</content><name/><3</memory></item>",
    "<item><memory><content>Valid.</content><categories><category/><3</categories></memory></item>",
    "<item><memory><content>Valid.</content><replaces_previous_fact/><3</memory></item>",
    "<item><memory><content>Valid.</content><entities><entity><name>Valid</name><type/><3</entity></entities></memory></item>",
])
def test_parse_memory_type_response_xml_keeps_malformed_structure_failing(raw) -> None:
    with pytest.raises(ValueError, match="unparseable"):
        parsing._parse_memory_type_response_xml(raw)


@pytest.mark.parametrize("categories", ["", "<categories/>", "<categories><category> </category></categories>"])
def test_parse_structured_entries_keeps_uncategorized_content(categories) -> None:
    response = (
        "<item><memory><content>A fictional discovery.</content><source_role>user</source_role>"
        f"{categories}</memory><memory><content> </content></memory></item>"
    )
    entries = _service()._parse_structured_entries(["knowledge"], [response])
    assert len(entries) == 1
    assert entries[0].content == "A fictional discovery."
    assert entries[0].source_role == "user"
    assert entries[0].categories == []


@pytest.mark.parametrize("content", ["", "<content/>", "<content> </content>"])
@pytest.mark.parametrize("roots", [1, 2])
def test_parse_memory_type_response_xml_reports_unusable_memory(content, roots, caplog) -> None:
    with pytest.raises(ValueError, match="no usable memory content"):
        parsing._parse_memory_type_response_xml(f"<item><memory>{content}</memory></item>" * roots)
    assert "Skipping extracted memory with missing or blank content" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["extract_step", "batch"])
@pytest.mark.parametrize("case", [
    "renamed", "unnamed", "unfamiliar", "name_only", "import_alias",
    "owner_collision", "soul_collision", "explicit_owner", "explicit_soul",
    "explicit_peer", "header_only", "body_mention",
    "linked_owner", "linked_owner_peer", "linked_soul", "linked_soul_peer",
    "linked_explicit_owner", "linked_explicit_owner_peer",
    "linked_explicit_soul", "linked_explicit_soul_peer",
    "linked_owner_rename", "linked_soul_rename",
    "same_id_owner_rename", "same_id_soul_rename",
])
@pytest.mark.parametrize("copies", [1, 2])
async def test_memorize_preserves_source_identity_without_name_binding(monkeypatch, path, case, copies):
    service = _service()
    service.memorize_config.memory_types = ["profile"]
    service.memorize_config.semantic_dedupe_enabled = False
    scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}
    repo = service.database.entity_repo
    known_ref = "whatsapp:known@lid"
    person = repo.create("Person One", "person", scope,
                         properties={"source_refs": [known_ref], "aliases": ["Garden Guest"], "origin": "user_declared"})
    before = {entity.id: entity.properties for entity in repo.list_all(where=scope)}
    collision = case in {"owner_collision", "soul_collision", "explicit_owner", "explicit_soul"}
    role = "peer"
    ref = ""
    expected = f"entity:{person.id}"
    linked = case.startswith("linked_")
    same_id = case.startswith("same_id_")
    if linked or same_id:
        participant_role = "soul" if "soul" in case else "user"
        canonical = f"{participant_role}:{'testsoul' if participant_role == 'soul' else 'testowner'}"
        role = "peer" if case.endswith("_peer") else participant_role
        expected = (f"entity:{person.id}" if role == "peer" else canonical) if "explicit" in case or same_id else None
        ref = expected if "explicit" in case else ""
        messages = [{"role": "assistant" if participant_role == "soul" else "user", "name": "Shared Label"}]
        if linked:
            messages.append({"role": "unknown", "name": " shared LABEL ", "source_ref": known_ref})
        if case.endswith("_rename"):
            messages.append({"role": messages[0]["role"], "name": "Other Label"})
    elif collision:
        role = "soul" if "soul" in case else "user"
        expected = f"{role}:{'testsoul' if role == 'soul' else 'testowner'}" if case.startswith("explicit_") else None
        ref = expected or ""
        messages = [
            {"role": "assistant" if role == "soul" else "user", "name": "Shared Label"},
            {"role": "unknown", "name": " shared LABEL ", "source_ref": "whatsapp:guest-a@lid"},
            {"role": "unknown", "name": "Different Label", "source_ref": "whatsapp:guest-b@lid"},
            {"role": "assistant" if role == "soul" else "user", "name": "Other Label"},
        ]
    elif case == "explicit_peer":
        ref = expected
        messages = [{"name": "Person One", "source_ref": known_ref},
                    {"name": "Person One", "source_ref": "whatsapp:guest-a@lid"}]
    elif case in {"header_only", "body_mention"}:
        role, ref = "entity", expected
        messages = [{"name": "Person One" if case == "header_only" else "Unlinked Guest",
                     "source_ref": "whatsapp:guest-a@lid"}]
        if case == "header_only":
            expected = None
    elif case == "unfamiliar":
        messages = [{"source_ref": ref, "name": "Person One"} for ref in [
            "whatsapp:guest-a@lid", "whatsapp:guest-b@lid", "whatsapp:guest-a@lid",
        ]]
    elif case in {"name_only", "import_alias"}:
        messages = [{"name": "Garden Guest" if case == "import_alias" else "Person One"}]
    else:
        messages = [{"source_ref": known_ref}]
        if case == "renamed":
            messages[0]["name"] = "Renamed Later"
    for message in messages:
        message.setdefault("role", "unknown")
        message.update(content="Person One grows orchids." if case == "body_mention" else "A fictional garden story.",
                       received_at="2026-01-02T10:00:00+00:00")
        if case == "import_alias":
            message.update(role="user", source_label="import")
    raw_text = json.dumps(messages)
    indices = list(range(len(messages)))
    segment = {"text": raw_text, "message_indices": indices}
    saved_states = []
    categorize = service._memorize_categorize_items

    xml = (f"<memory><content>Enjoys fictional gardens</content><source_role>{role}</source_role>"
           f"<speaker_ref>{ref}</speaker_ref><day>2026-01-02</day></memory>")
    client = _RouterStub("<item>" + xml * copies + "</item>")
    client.chat_model = "test"
    parsed = service._parse_structured_entries(
        ["profile"], [client.payload], default_source_message_ids=indices,
    )
    assert len(parsed) == copies and all(entry.speaker_id is None for entry in parsed)

    async def route(*_args, **_kwargs):
        return ["profile"], [{"title": "Garden", "summary": "A garden story.",
            "item": "A garden story.", "categories": [], "day": "2026-01-02"}]

    async def save(state, context):
        state = await categorize(state, context)
        saved_states.append(state)
        return state

    async def noop(state, _context):
        return state

    monkeypatch.setattr(service, "_select_chat_client", lambda *_a, **_kw: client)
    monkeypatch.setattr(service, "_route_segment", route)
    monkeypatch.setattr(service, "_memorize_categorize_items", save)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", noop)
    monkeypatch.setattr(service, "_memorize_persist_and_index", noop)
    if path == "batch":
        await service.memorize_segments_batch(
            modality="conversation", user=scope, conversation_id="fictional-chat",
            segments=[{"resource_url": "memory://source-identity", "raw_text": raw_text,
                       "segment": segment}],
        )
    else:
        state = await service._memorize_extract_items({
            "store": service.database, "user": scope, "modality": "conversation",
            "memory_types": ["profile"], "raw_text": raw_text, "episodes": [segment],
            "resource_url": "memory://source-identity", "local_path": None,
            "conversation_id": "fictional-chat",
        }, {})
        await service._memorize_categorize_items(state, {})

    state, = saved_states
    items = [item for item in state["items"] if item.memory_type == "profile"]
    unidentified = (linked and "explicit" not in case) or case in {
        "unfamiliar", "name_only", "import_alias", "owner_collision", "soul_collision", "header_only",
    }
    if case in {"unfamiliar", "name_only", "import_alias"}:
        expected = None
    assert len(items) == (copies if unidentified else 1)
    persisted = service.database.memory_item_repo.list_items(scope)
    assert len([item for item in persisted.values() if item.memory_type == "profile"]) == len(items)
    for item in items:
        loaded = service.database.memory_item_repo.get_item(item.id)
        assert loaded is not None
        assert loaded.speaker_id == expected
        expected_label = (None if expected is None else
                          "Other Label" if same_id else
                          "shared LABEL" if role == "peer" else "Shared Label") if linked or same_id else {
            "renamed": "Renamed Later", "unnamed": known_ref, "unfamiliar": None,
            "name_only": None, "import_alias": None,
            "owner_collision": None, "soul_collision": None, "header_only": None,
            "explicit_owner": "Shared Label", "explicit_soul": "Shared Label",
            "explicit_peer": "Person One", "body_mention": "Person One",
        }[case]
        assert loaded.speaker_label == expected_label
        assert loaded.source_role == role and loaded.source_message_ids == indices
    prompt = client.prompts[-1]
    if linked:
        assert f"Shared Label; speaker_ref={canonical}" in prompt
        assert f"shared LABEL; speaker_ref=entity:{person.id}" in prompt
        assert f"- {canonical} | label=Shared Label" in prompt
        assert f"- entity:{person.id} | label=shared LABEL" in prompt
        assert "unlinked sender=" not in prompt
    elif same_id:
        assert "Speaker Roster (ambiguous episode fallback)" not in prompt
        assert "Shared Label; speaker_ref=" not in prompt
        assert "Other Label; speaker_ref=" not in prompt
    elif collision:
        canonical = f"{role}:{'testsoul' if role == 'soul' else 'testowner'}"
        assert f"Shared Label; speaker_ref={canonical}" in prompt
        assert "shared LABEL; unlinked sender=whatsapp:guest-a@lid" in prompt
        assert "Different Label; unlinked sender=whatsapp:guest-b@lid" in prompt
    elif case in {"header_only", "body_mention"}:
        assert "unlinked sender=whatsapp:guest-a@lid" in prompt
        assert (f"- entity:{person.id} | label=Person One" in prompt) == (case == "body_mention")
    elif case == "explicit_peer":
        assert f"Person One; speaker_ref=entity:{person.id}" in prompt
        assert "Person One; unlinked sender=whatsapp:guest-a@lid" in prompt
    assert [{key: value for key, value in message.items() if key != "_message_index"}
            for message in state["segment_plans"][0]["segment_messages"]] == messages
    assert {entity.id: entity.properties for entity in repo.list_all(where=scope)} == before


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_second", [False, True])
async def test_memorize_segments_batch_passes_segment_speaker_rosters_without_segment_headings(
    monkeypatch: pytest.MonkeyPatch,
    fail_second: bool,
) -> None:
    service = _service()
    user_scope = {"user_id": "TestOwner", "soul_id": "TestSoul"}

    async def _route_profile_only(*_args, **_kwargs):
        return ["profile"], [{"title": "Anchor", "summary": "Full story.", "item": "Compact story.",
                              "day": _kwargs["source_days"][0], "categories": []}]

    async def _noop_step(state, _step_context):
        return state

    def _stub_build_response(state, _step_context):
        state["response"] = {
            "items": [],
            "categories": [],
            "relations": [],
            "pending_segment_ids": [],
        }
        return state

    declared_roster = [SpeakerRosterEntry("entity:d4e5f6a7", "Declared Guest", "entity")]
    captured: list[dict[str, object]] = []

    async def _capture_generate_entries_from_text(**kwargs):
        captured.append({
            "speaker_roster": kwargs.get("speaker_roster"),
            "resource_text": kwargs.get("resource_text"),
        })
        if fail_second and len(captured) == 2:
            assert [row.url for row in service.database.resource_repo.list_resources(user_scope).values()] == ["mem://segment-1"]
            raise RuntimeError("Second extraction failed")
        return []

    monkeypatch.setattr(service, "_route_segment", _route_profile_only)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", _noop_step)
    monkeypatch.setattr(service, "_memorize_persist_and_index", _noop_step)
    monkeypatch.setattr(service, "_memorize_build_response", _stub_build_response)
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: declared_roster)
    monkeypatch.setattr(
        "memu.app.memorize.speakers._build_entity_source_speaker_ids",
        lambda _entities: {"source:guest-a": "entity:a1b2c3d4", "source:guest-b": "entity:b2c3d4e5"},
    )
    monkeypatch.setattr(service, "_generate_entries_from_text", _capture_generate_entries_from_text)

    raw_text_segment_1 = json.dumps([
        {
            "role": "user", "name": "TestOwner", "content": "Starting a new thread with Declared Guest.",
            "received_at": "2026-01-02T10:00:00-05:00",
        },
        {
            "role": "group_member", "name": "Guest A", "source_ref": "source:guest-a", "content": "Guest A joins this discussion.",
            "received_at": "2026-01-02T10:01:00-05:00",
        },
    ])
    raw_text_segment_2 = json.dumps([
        {"role": "system", "name": "context", "content": "ignored prelude"},
        {"role": "system", "name": "context", "content": "ignored prelude 2"},
        {
            "role": "assistant", "name": "TestSoul", "content": "TestSoul reflects on the day.",
            "received_at": "2026-01-03T10:00:00-05:00",
        },
        {
            "role": "group_member", "name": "Guest B", "source_ref": "source:guest-b", "content": "Guest B asks about Declared Guest too.",
            "received_at": "2026-01-03T10:01:00-05:00",
        },
    ])

    segments = [
        {
            "resource_url": "mem://segment-1",
            "raw_text": raw_text_segment_1,
            "segment": {
                "text": "[0] TestOwner: I talked with Declared Guest about focus.\n[1] Guest A: That sounds healthy.",
                "caption": "Segment 1",
                "message_indices": [0, 1],
            },
        },
        {
            "resource_url": "mem://segment-2",
            "raw_text": raw_text_segment_2,
            "segment": {
                "text": "[2] TestSoul: Let's keep steady progress.\n[3] Guest B: Declared Guest inspired me too.",
                "caption": "Segment 2",
                "message_indices": [2, 3],
            },
        },
    ]

    async def run():
        return await service.memorize_segments_batch(
            modality="conversation", segments=segments, user=user_scope, conversation_id="conv-1",
        )

    if fail_second:
        with pytest.raises(RuntimeError, match="Second extraction failed"):
            await run()
        assert [row.url for row in service.database.resource_repo.list_resources(user_scope).values()] == ["mem://segment-1"]
    else:
        await run()
        assert {row.url for row in service.database.resource_repo.list_resources(user_scope).values()} == {"mem://segment-1", "mem://segment-2"}

    assert len(captured) == 2
    first_roster = captured[0]["speaker_roster"]
    second_roster = captured[1]["speaker_roster"]
    assert first_roster is not None
    assert second_roster is not None
    first_speaker_ids = {entry.speaker_id for entry in first_roster}
    second_speaker_ids = {entry.speaker_id for entry in second_roster}
    assert {"entity:a1b2c3d4", "entity:d4e5f6a7", "user:testowner"} <= first_speaker_ids
    assert {"entity:b2c3d4e5", "entity:d4e5f6a7", "soul:testsoul"} <= second_speaker_ids
    for call in captured:
        resource_text = str(call.get("resource_text") or "")
        assert "Segment 1" not in resource_text
        assert "Segment 2" not in resource_text
        assert "## Segment" not in resource_text


@pytest.mark.asyncio
async def test_memorize_segment_direct_uses_grouped_chat_renderer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _service()
    user_scope = {"user_id": "Marcos", "soul_id": "Siri"}
    captured: dict[str, str] = {}

    raw_text = json.dumps(
        [
            {
                "role": "user",
                "speaker": "Marcos",
                "content": "dm primary",
                "source_conversation_id": "whatsapp:dm:liz",
                "chat_name": "Liz Kalverda",
                "received_at": "2026-06-12T10:00:00+00:00",
                "memorize_chat": True,
            },
            {
                "role": "assistant",
                "content": "soul reply",
                "source_conversation_id": "whatsapp:dm:liz",
                "chat_name": "Liz Kalverda",
                "received_at": "2026-06-12T10:01:00+00:00",
                "memorize_chat": True,
            },
        ]
    )

    async def _route_profile_only(segment_text, *_args, **_kwargs):
        captured["route_text"] = segment_text
        return ["profile"], [{"title": "Anchor", "summary": "Router summary.", "item": "Router item."}]

    async def _capture_generate_entries_from_text(**kwargs):
        captured["extract_text"] = kwargs["resource_text"]
        return []

    async def _noop_step(state, _step_context):
        return state

    async def _noop_categorize(state, _step_context):
        state.setdefault("resources", [])
        state.setdefault("items", [])
        state.setdefault("relations", [])
        state.setdefault("pending_segment_ids", [])
        return state

    def _stub_build_response(state, _step_context):
        state["response"] = {
            "items": [],
            "categories": [],
            "relations": [],
            "pending_segment_ids": [],
        }
        return state

    monkeypatch.setattr(service, "_select_chat_client", lambda *_args, **_kwargs: SimpleNamespace(chat_model="test"))
    monkeypatch.setattr(service, "_list_declared_relationship_roster", lambda **_kwargs: [])
    monkeypatch.setattr(service, "_route_segment", _route_profile_only)
    monkeypatch.setattr(service, "_generate_entries_from_text", _capture_generate_entries_from_text)
    monkeypatch.setattr(service, "_memorize_categorize_items", _noop_categorize)
    monkeypatch.setattr(service, "_memorize_dedupe_merge", _noop_step)
    monkeypatch.setattr(service, "_memorize_persist_and_index", _noop_step)
    monkeypatch.setattr(service, "_memorize_build_response", _stub_build_response)

    out = await service.memorize_segment(
        resource_url="memory://direct",
        modality="conversation",
        segment={"text": raw_text, "caption": None},
        user=user_scope,
        raw_text=raw_text,
        conversation_id="whatsapp:dm:liz",
    )

    route_text = captured["route_text"]
    extract_text = captured["extract_text"]
    assert "My WhatsApp Conversations:" in route_text
    assert "[dm][Liz Kalverda]" in route_text
    assert "[Marcos] dm primary" in route_text
    assert "[Siri] soul reply" in route_text
    assert "[user]" not in route_text
    assert '"role"' not in route_text
    assert "My WhatsApp Conversations:" in extract_text
    assert "Episode: Anchor" in extract_text
    assert "Episode Summary:\nRouter summary." in extract_text
    assert route_text in extract_text
    assert out["items"] == []
