from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from memu.app.dossier import DossierMixin
from memu.app.retrieve import RetrieveMixin
from memu.prompts.retrieve.pre_retrieval_decision import system_prompt_for_angle


def test_format_query_context_uses_markdown_sections_and_chat_first_order():
    mixin = RetrieveMixin()
    queries = [
        {
            "role": "identity_context",
            "content": {"text": "Today is Friday.\nI am Echo."},
        },
        {
            "role": "memory_cache",
            "content": {"text": "track bridge duplication issue"},
        },
        {
            "role": "intentions",
            "content": {"text": "- relax: Relax (reminder to breathe)"},
        },
        {
            "role": "cross_conversation",
            "content": {"text": "## My WhatsApp Conversations:\n\n[dm][Marcos]\n--- Wednesday ---\n[Marcos]: O hai!"},
        },
        {
            "role": "history",
            "content": {"text": "## My SillyTavern Conversations:\n\n[10] [Marcos] hello"},
        },
    ]

    rendered = mixin._format_query_context(queries)

    assert "Today is Friday.\nI am Echo." in rendered
    assert "## My SillyTavern Conversations:\n\n[10] [Marcos] hello" in rendered
    assert "## My WhatsApp Conversations:" in rendered
    assert "- [cross_conversation]:" not in rendered
    assert "My Working Thoughts:\ntrack bridge duplication issue" in rendered
    assert "My Intentions:\n- relax: Relax (reminder to breathe)" in rendered
    assert rendered.index("## My SillyTavern Conversations:") < rendered.index("## My WhatsApp Conversations:")
    assert rendered.index("## My WhatsApp Conversations:") < rendered.index("My Working Thoughts:")
    assert rendered.index("My Working Thoughts:") < rendered.index("My Intentions:")


def test_format_query_context_rejects_legacy_string_entries():
    mixin = RetrieveMixin()
    with pytest.raises(TypeError, match="INVALID_CONTEXT_QUERY"):
        mixin._format_query_context([{"role": "history", "content": {"text": "ok"}}, "legacy"])  # type: ignore[list-item]


@pytest.mark.parametrize("summary,expected", [
    ("# Relationships\nClose bonds matter.", "# Relationships\nClose bonds matter."),
    ("## Notes\nClose bonds matter.", "[Relationships] ## Notes\nClose bonds matter."),
    ("## unlabeled\nClose bonds matter.", "[Relationships] ## unlabeled\nClose bonds matter."),
])
def test_format_category_content_uses_summary_text_without_wrapper(summary, expected):
    mixin = RetrieveMixin()
    out = mixin._format_category_content(
        [("relationships", 0.7)],
        {"relationships": summary},
        categories={"relationships": SimpleNamespace(name="Relationships", summary="")},
    )

    assert out == expected
    assert "Category:" not in out
    assert "Summary:" not in out
    assert "Score:" not in out


def test_system_prompt_excludes_mental_health_block_when_disabled():
    prompt = system_prompt_for_angle(0, include_mental_health_query=False)
    assert "<mental_health_query>" not in prompt
    assert "also write a mental_health_query" not in prompt
    assert "<visual_memory_query>" in prompt


def test_system_prompt_forbids_answering_user_in_route_step():
    prompt = system_prompt_for_angle(0, include_mental_health_query=True)
    assert "This turn is for you to give a search query" in prompt
    assert "respond in the next turn (not this turn)" in prompt
    assert "Do not add any prose, dialogue, markdown, or extra sections" in prompt
    assert "<active_query>" in prompt
    assert "A concise visual-memory search phrase" in prompt
    assert "<rewritten_query>" not in prompt


def test_visual_memory_query_parser_rejects_malformed_block():
    mixin = RetrieveMixin()

    assert (
        mixin._extract_visual_memory_query("<visual_memory_query>red doorway</visual_memory_query>")
        == "red doorway"
    )
    assert mixin._extract_visual_memory_query("<visual_memory_query>red doorway") is None
    assert mixin._extract_visual_memory_query("<active_query>doorway</active_query>") is None


def test_memory_ref_output_is_opt_in_for_category_sufficiency():
    assert "<memory_refs>" not in system_prompt_for_angle(0)
    assert "<memory_refs>" in system_prompt_for_angle(0, include_memory_refs=True)
    assert "<temporal_start>" in system_prompt_for_angle(0)
    assert "<temporal_end>" in system_prompt_for_angle(0)


def test_extract_temporal_range_accepts_open_bounds_and_rejects_bad_ranges():
    mixin = RetrieveMixin()
    assert mixin._extract_temporal_range(
        "<temporal_start>2026-07-01</temporal_start><temporal_end></temporal_end>"
    ) == (date(2026, 7, 1), None)
    assert mixin._extract_temporal_range(
        "<temporal_start>2026-08-01</temporal_start><temporal_end>2026-07-01</temporal_end>"
    ) == (None, None)


@pytest.mark.asyncio
async def test_decide_if_retrieval_needed_omits_empty_retrieved_placeholder():
    mixin = RetrieveMixin()
    mixin._escape_prompt_value = lambda text: text
    captured: dict[str, str] = {}

    class Client:
        async def chat(self, prompt, **_kwargs):  # type: ignore[no-untyped-def]
            captured["prompt"] = prompt
            return "<decision>NO_RETRIEVE</decision>"

    await mixin._decide_if_retrieval_needed(
        "new message",
        [
            {
                "role": "identity_context",
                "content": {"text": "Today is Thursday, June 18, 2026 17:34 -05.\n\nYou are Siri,"},
            }
        ],
        retrieved_content=None,
        llm_client=Client(),
    )

    assert not captured["prompt"].lstrip().startswith("# Input")
    assert "My Soul:" not in captured["prompt"]
    assert captured["prompt"].lstrip().startswith("Today is Thursday, June 18, 2026 17:34 -05.\n\nYou are Siri,")
    assert "Soul context:" not in captured["prompt"]
    assert "Retrieved so far:" not in captured["prompt"]
    assert "No content retrieved yet." not in captured["prompt"]
    assert "<mental_health_query>" not in captured["prompt"]


@pytest.mark.asyncio
async def test_decide_if_retrieval_needed_preserves_actual_retrieved_content():
    mixin = RetrieveMixin()
    mixin._escape_prompt_value = lambda text: text
    captured: dict[str, str] = {}

    class Client:
        async def chat(self, prompt, **_kwargs):  # type: ignore[no-untyped-def]
            captured["prompt"] = prompt
            return "<decision>NO_RETRIEVE</decision>"

    await mixin._decide_if_retrieval_needed(
        "new message",
        [],
        retrieved_content="[profile] Marcos likes careful prompts.",
        llm_client=Client(),
    )

    assert "Retrieved so far:\n\n[profile] Marcos likes careful prompts." in captured["prompt"]


def test_extract_decision_raises_on_empty_llm_response():
    mixin = RetrieveMixin()
    with pytest.raises(ValueError, match="sufficiency check returned empty response"):
        mixin._extract_decision("")


@pytest.mark.asyncio
async def test_route_intention_disables_mental_health_query_extraction():
    mixin = RetrieveMixin()
    captured: dict[str, object] = {}

    mixin._select_chat_client = lambda _ctx: object()

    async def _fake_decide(  # type: ignore[no-untyped-def]
        new_message,
        context_queries,
        retrieved_content=None,
        system_prompt=None,
        include_mental_health_query=True,
        llm_client=None,
    ):
        captured["include_mental_health_query"] = include_mental_health_query
        return (
            True,
            "rewritten",
            (
                "<mental_health_query>sleep hygiene</mental_health_query>"
                "<temporal_start>2026-07-01</temporal_start><temporal_end>2026-07-31</temporal_end>"
            ),
        )

    mixin._decide_if_retrieval_needed = _fake_decide  # type: ignore[method-assign]
    state = {
        "new_message": "help",
        "context_queries": [],
        "rewrite_angle": 0,
        "mental_health_enabled": False,
    }

    out = await mixin._rag_route_intention(state, step_context=None)

    assert captured["include_mental_health_query"] is False
    assert out["mental_health_query"] is None
    assert out["temporal_start"] == date(2026, 7, 1)
    assert out["temporal_end"] == date(2026, 7, 31)


@pytest.mark.asyncio
async def test_route_intention_force_retrieve_skips_first_llm_without_mental_health_query():
    mixin = RetrieveMixin()

    async def _should_not_run(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("route_intention LLM path should be skipped when force_retrieve=true")

    mixin._decide_if_retrieval_needed = _should_not_run  # type: ignore[method-assign]
    state = {
        "new_message": "topic statement text",
        "context_queries": [],
        "rewrite_angle": 0,
        "mental_health_enabled": True,
        "force_retrieve": True,
    }

    out = await mixin._rag_route_intention(state, step_context=None)

    assert out["needs_retrieval"] is True
    assert out["active_query"] == ""
    assert out["mental_health_query"] is None
    assert out["visual_memory_query"] is None


@pytest.mark.asyncio
async def test_force_retrieve_skips_category_summary_search():
    mixin = RetrieveMixin()

    class EmbedClient:
        async def embed(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("force retrieve should not embed message for category search")

    mixin._select_embedding_client = lambda _ctx: EmbedClient()
    state = {
        "needs_retrieval": True,
        "active_query": "",
        "ctx": object(),
        "store": object(),
        "where": {},
        "force_retrieve": True,
    }

    out = await mixin._rag_route_category(state, step_context=None)

    assert out["category_hits"] == []
    assert out["category_summary_lookup"] == {}
    assert out["query_vector"] is None


@pytest.mark.asyncio
async def test_route_category_fuses_active_non_anchor_dossiers():
    mixin = RetrieveMixin()
    anchor = SimpleNamespace(id="anchor", anchor_role="soul", summary="anchor prose")
    alpha = SimpleNamespace(id="alpha", anchor_role=None, summary="alpha prose")
    beta = SimpleNamespace(id="beta", anchor_role=None, summary="beta prose")
    gamma = SimpleNamespace(id="gamma", anchor_role=None, summary="gamma prose")
    delta = SimpleNamespace(id="delta", anchor_role=None, summary="delta prose")
    mixin.list_active_dossiers = lambda _where: [anchor, alpha, beta, gamma, delta]  # type: ignore[method-assign]
    mixin.retrieve_config = SimpleNamespace(category=SimpleNamespace(top_k=10, max_count=4))
    calls: list[tuple[str, list[str]]] = []

    class EmbedClient:
        async def embed(self, values):  # type: ignore[no-untyped-def]
            assert values == ["health query"]
            return [[1.0, 0.0]]

    async def search(_query, *, view, categories, **_kwargs):  # type: ignore[no-untyped-def]
        calls.append((view, [category.id for category in categories]))
        if view == "identity":
            return [(alpha, 0.90), (beta, 0.89), (gamma, 0.20), (delta, 0.10)]
        return [(beta, 0.90), (alpha, 0.88), (gamma, 0.20), (delta, 0.10)]

    mixin._select_embedding_client = lambda _ctx: EmbedClient()
    mixin.search_dossiers = search  # type: ignore[method-assign]
    state = {
        "needs_retrieval": True,
        "active_query": "health query",
        "where": {"user_id": "person", "soul_id": "soul"},
        "force_retrieve": False,
    }

    out = await mixin._rag_route_category(state, step_context=None)

    assert calls == [
        ("identity", ["alpha", "beta", "gamma", "delta"]),
        ("content", ["alpha", "beta", "gamma", "delta"]),
    ]
    assert [category_id for category_id, _score in out["category_hits"]] == ["beta", "alpha"]
    assert out["category_summary_lookup"] == {
        "alpha": "alpha prose",
        "beta": "beta prose",
        "gamma": "gamma prose",
        "delta": "delta prose",
    }
    assert set(out["category_pool"]) == {"alpha", "beta", "gamma", "delta"}


@pytest.mark.asyncio
async def test_category_sufficiency_uses_second_step_mental_health_query():
    mixin = RetrieveMixin()
    mixin._select_chat_client = lambda _ctx: object()
    captured: dict[str, str] = {}
    state = {
        "needs_retrieval": True,
        "new_message": "original",
        "active_query": "original",
        "context_queries": [],
        "category_pool": {"c1": object()},
        "category_hits": [],
        "store": object(),
        "where": {},
        "mental_health_enabled": True,
        "mental_health_query": "first-step-query",
        "temporal_start": date(2026, 6, 1),
        "temporal_end": None,
    }

    async def _fake_decide(  # type: ignore[no-untyped-def]
        new_message,
        context_queries,
        retrieved_content=None,
        system_prompt=None,
        include_mental_health_query=True,
        llm_client=None,
    ):
        captured["new_message"] = new_message
        return (
            False,
            "second-step-rewrite",
            (
                "<mental_health_query>second step query</mental_health_query>"
                "<temporal_start>2026-07-01</temporal_start><temporal_end>2026-07-31</temporal_end>"
            ),
        )

    mixin._decide_if_retrieval_needed = _fake_decide  # type: ignore[method-assign]

    out = await mixin._rag_category_sufficiency(state, step_context=None)

    assert captured["new_message"] == "original"
    assert out["mental_health_query"] == "second step query"
    assert out["active_query"] == "second-step-rewrite"
    assert out["proceed_to_items"] is False
    assert out["temporal_start"] == date(2026, 6, 1)
    assert out["temporal_end"] is None


@pytest.mark.asyncio
async def test_category_sufficiency_requests_visible_memory_refs():
    mixin = RetrieveMixin()
    mixin._select_chat_client = lambda _ctx: object()
    mixin.extract_memory_refs = DossierMixin.extract_memory_refs
    category = SimpleNamespace(name="Shared Reality", summary="# Shared Reality\nTrust [M2].")
    state = {
        "needs_retrieval": True,
        "new_message": "What made that real?",
        "active_query": "shared reality",
        "context_queries": [],
        "category_pool": {"c1": category},
        "category_summary_lookup": {"c1": category.summary},
        "category_hits": [("c1", 0.9)],
        "store": SimpleNamespace(
            category_item_repo=SimpleNamespace(list_relations=lambda *_a, **_kw: []),
            memory_item_repo=SimpleNamespace(list_items=lambda *_a, **_kw: {}),
        ),
        "where": {},
        "mental_health_enabled": False,
    }
    captured: dict[str, object] = {}

    async def _fake_decide(*_args, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        return (
            False,
            "shared reality",
            (
                "<decision>NO_RETRIEVE</decision><memory_refs>[M2] bad [M0] [M3]</memory_refs>"
                "<temporal_start>2026-05-01</temporal_start><temporal_end>2026-05-31</temporal_end>"
            ),
        )

    mixin._decide_if_retrieval_needed = _fake_decide  # type: ignore[method-assign]

    out = await mixin._rag_category_sufficiency(state, step_context=None)

    assert "<memory_refs>" in str(captured["system_prompt"])
    assert out["requested_memory_refs"] == [2, 3]
    assert out["proceed_to_items"] is False
    assert out["temporal_start"] == date(2026, 5, 1)
    assert out["temporal_end"] == date(2026, 5, 31)


@pytest.mark.asyncio
async def test_requested_memories_supplement_top_k_and_dedupe_overlap():
    mixin = RetrieveMixin()
    mixin.retrieve_config = SimpleNamespace(
        item=SimpleNamespace(
            top_k=2,
            ranking="similarity",
            recency_decay_days=0,
            fts_enabled=True,
            fts_top_k=20,
            rrf_k=60,
        ),
        graph=SimpleNamespace(enabled=False),
    )
    exact = SimpleNamespace(id="exact", merged_into=None)
    inactive = SimpleNamespace(id="inactive", merged_into=None)
    merged = SimpleNamespace(id="merged", merged_into="middle")
    middle = SimpleNamespace(id="middle", merged_into="exact")
    other_scope = SimpleNamespace(id="other-scope", merged_into="foreign")
    ordinary_a = SimpleNamespace(id="ordinary-a", happened_at=datetime(2026, 6, 1, tzinfo=UTC))
    ordinary_b = SimpleNamespace(id="ordinary-b", happened_at=datetime(2026, 7, 10, tzinfo=UTC))
    pool = {item.id: item for item in (exact, ordinary_a, ordinary_b)}
    search_calls: list[int] = []

    def search(_query, top_k, **_kwargs):  # type: ignore[no-untyped-def]
        search_calls.append(top_k)
        return [(ordinary_a.id, 0.9), (ordinary_b.id, 0.8)]

    repo = SimpleNamespace(
        list_items=lambda *_args, **_kwargs: pool,
        get_item_by_memory_ref=lambda ref, _where: {7: exact, 8: inactive, 9: merged, 10: other_scope}.get(ref),
        list_items_by_ids=lambda ids, where, **_kwargs: {
            key: item for key, item in {"middle": middle, "exact": exact}.items()
            if key in ids and where == {"user_id": "person", "soul_id": "soul"}
        },
        vector_search_items=search,
    )

    state = {
        "needs_retrieval": True,
        "proceed_to_items": True,
        "requested_memory_refs": [7, 8, 999],
        "active_query": "shared reality",
        "query_vector": [1.0, 0.0],
        "store": SimpleNamespace(memory_item_repo=repo, triple_repo=SimpleNamespace(get_edges_from=lambda *_a, **_kw: [])),
        "where": {"user_id": "person", "soul_id": "soul"},
    }

    out = await mixin._rag_recall_items(state, step_context=None)
    assert [item_id for item_id, _score in out["item_hits"]] == [
        "exact",
        "ordinary-a",
        "ordinary-b",
    ]
    assert search_calls == [2]

    state["temporal_start"] = date(2026, 7, 1)
    state["temporal_end"] = date(2026, 7, 31)
    out = await mixin._rag_recall_items(state, step_context=None)
    assert [item_id for item_id, _score in out["item_hits"]] == [
        "exact",
        "ordinary-b",
        "ordinary-a",
    ]
    assert search_calls[-1] == 20
    state["temporal_start"] = None
    state["temporal_end"] = None

    repo.vector_search_items = lambda *_args, **_kwargs: [("exact", 0.9), ("ordinary-a", 0.8)]
    out = await mixin._rag_recall_items(state, step_context=None)
    assert [item_id for item_id, _score in out["item_hits"]] == ["exact", "ordinary-a"]

    state["proceed_to_items"] = False
    state["requested_memory_refs"] = [7]

    def fail_search(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("NO_RETRIEVE must not run ordinary search")

    repo.vector_search_items = fail_search
    out = await mixin._rag_recall_items(state, step_context=None)
    assert out["item_hits"] == [("exact", 0.0)]
    state["requested_memory_refs"] = [9, 10, 7]
    out = await mixin._rag_recall_items(state, step_context=None)
    assert out["item_hits"] == [("exact", 0.0)]
    state["requested_memory_refs"] = [9]
    out = await mixin._rag_recall_items(state, step_context=None)
    assert out["item_hits"] == [("exact", 0.0)]


@pytest.mark.asyncio
async def test_entity_seed_memories_have_relevance_floor():
    mixin = RetrieveMixin()
    mixin.retrieve_config = SimpleNamespace(
        item=SimpleNamespace(
            top_k=1,
            ranking="similarity",
            recency_decay_days=30,
            fts_enabled=False,
            fts_top_k=20,
            rrf_k=60,
        ),
        graph=SimpleNamespace(enabled=True, max_graph_results=3, min_entity_similarity=0.3),
    )
    relevant = SimpleNamespace(id="relevant", embedding=[0.8, 0.2], memory_type="knowledge", extra={})
    irrelevant = SimpleNamespace(id="irrelevant", embedding=[0.0, 1.0], memory_type="knowledge", extra={})
    repo = SimpleNamespace(
        list_items=lambda *_args, **_kwargs: {relevant.id: relevant, irrelevant.id: irrelevant},
        get_item_by_memory_ref=lambda *_args, **_kwargs: None,
        vector_search_items=lambda *_args, **_kwargs: [],
        list_items_by_ids=lambda *_args, **_kwargs: {
            relevant.id: relevant,
            irrelevant.id: irrelevant,
        },
    )
    store = SimpleNamespace(
        memory_item_repo=repo,
        triple_repo=SimpleNamespace(get_connected_memory_edges=lambda *_args, **_kwargs: []),
    )
    mixin._find_entity_matches = (  # type: ignore[method-assign]
        lambda *_args, **_kwargs: [SimpleNamespace(name="River")]
    )
    mixin._get_entity_seed_memory_ids = lambda *_args, **_kwargs: (  # type: ignore[method-assign]
        [relevant.id, irrelevant.id],
        {relevant.id: "via River", irrelevant.id: "via River"},
    )

    out = await mixin._rag_recall_items(
        {
            "needs_retrieval": True,
            "proceed_to_items": True,
            "requested_memory_refs": [],
            "active_query": "River shared reality",
            "query_vector": [1.0, 0.0],
            "store": store,
            "where": {"user_id": "person", "soul_id": "soul"},
        },
        step_context=None,
    )

    assert out["item_hits"] == [(relevant.id, 0.0)]
    assert out["graph_provenance"] == {relevant.id: "via River"}


@pytest.mark.asyncio
async def test_force_retrieve_uses_sufficiency_ai_query_for_items():
    mixin = RetrieveMixin()
    mixin._select_chat_client = lambda _ctx: object()
    captured: dict[str, object] = {}

    class EmbedClient:
        async def embed(self, values):  # type: ignore[no-untyped-def]
            assert values == ["ai-written item query"]
            return [[0.1, 0.2]]

    mixin._select_embedding_client = lambda _ctx: EmbedClient()
    state = {
        "needs_retrieval": True,
        "new_message": "raw current message",
        "active_query": "",
        "context_queries": [],
        "category_pool": {},
        "category_hits": [],
        "store": object(),
        "where": {},
        "mental_health_enabled": True,
        "force_retrieve": True,
    }

    async def _fake_decide(*_args, **kwargs):  # type: ignore[no-untyped-def]
        captured.update(kwargs)
        return True, "ai-written item query", (
            "<active_query>ai-written item query</active_query>"
            "<mental_health_query>sleep boundaries</mental_health_query>"
        )

    mixin._decide_if_retrieval_needed = _fake_decide  # type: ignore[method-assign]

    out = await mixin._rag_category_sufficiency(state, step_context=None)

    assert captured["require_decision"] is False
    assert "<decision>" not in str(captured["system_prompt"])
    assert "Retrieval is already required" not in str(captured["system_prompt"])
    assert out["active_query"] == "ai-written item query"
    assert out["mental_health_query"] == "sleep boundaries"
    assert out["proceed_to_items"] is True
    assert out["query_vector"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_category_sufficiency_preserves_mental_health_when_second_step_omits_it():
    mixin = RetrieveMixin()
    mixin._select_chat_client = lambda _ctx: object()
    state = {
        "needs_retrieval": True,
        "new_message": "original",
        "active_query": "original",
        "context_queries": [],
        "category_pool": {"c1": object()},
        "category_hits": [],
        "store": object(),
        "where": {},
        "mental_health_enabled": True,
        "mental_health_query": "first-step-query",
        "visual_memory_query": "red doorway",
    }

    async def _fake_decide(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        return False, "second-step-rewrite", "<decision>NO_RETRIEVE</decision><active_query></active_query>"

    mixin._decide_if_retrieval_needed = _fake_decide  # type: ignore[method-assign]

    out = await mixin._rag_category_sufficiency(state, step_context=None)

    assert out["mental_health_query"] == "first-step-query"
    assert out["visual_memory_query"] == "red doorway"


@pytest.mark.asyncio
async def test_decide_if_retrieval_needed_requires_active_query_when_retrieving():
    mixin = RetrieveMixin()
    mixin._get_llm_client = lambda: object()
    mixin._escape_prompt_value = lambda text: text

    class Client:
        async def chat(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
            return "<decision>RETRIEVE</decision>"

    with pytest.raises(ValueError, match="missing active_query"):
        await mixin._decide_if_retrieval_needed(
            "new message",
            [],
            llm_client=Client(),
        )


@pytest.mark.asyncio
async def test_decide_if_retrieval_needed_accepts_mistyped_active_query_close_tag():
    mixin = RetrieveMixin()
    mixin._escape_prompt_value = lambda text: text

    class Client:
        async def chat(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
            return (
                "<decision>RETRIEVE</decision>"
                "<active_query>Annie Gottlieb relationship history</active_health_query>"
                "<mental_health_query></mental_health_query>"
            )

    needs_retrieval, active_query, _raw = await mixin._decide_if_retrieval_needed(
        "raw current message",
        [],
        llm_client=Client(),
    )

    assert needs_retrieval is True
    assert active_query == "Annie Gottlieb relationship history"


@pytest.mark.asyncio
async def test_query_only_retrieve_requires_active_query_without_decision():
    mixin = RetrieveMixin()
    mixin._escape_prompt_value = lambda text: text

    class Client:
        async def chat(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
            return "<active_query>Marcos Mexico travel re-entry</active_query>"

    needs_retrieval, active_query, raw = await mixin._decide_if_retrieval_needed(
        "raw current message",
        [],
        llm_client=Client(),
        require_decision=False,
    )

    assert needs_retrieval is True
    assert active_query == "Marcos Mexico travel re-entry"
    assert "<decision>" not in raw


@pytest.mark.asyncio
async def test_query_only_retrieve_rejects_missing_active_query():
    mixin = RetrieveMixin()
    mixin._escape_prompt_value = lambda text: text

    class Client:
        async def chat(self, *_args, **_kwargs):  # type: ignore[no-untyped-def]
            return "<mental_health_query></mental_health_query>"

    with pytest.raises(ValueError, match="missing active_query"):
        await mixin._decide_if_retrieval_needed(
            "raw current message",
            [],
            llm_client=Client(),
            require_decision=False,
        )


@pytest.mark.parametrize("seed_type", [None, "narrative_self", "knowledge"])
def test_retrieve_context_excludes_subconscious_insight_audit_memories(seed_type):
    mixin = RetrieveMixin()
    mixin._model_dump_without_embeddings = lambda obj: dict(obj)
    replaced_at = datetime(2026, 1, 3, tzinfo=UTC)
    mixin._find_superseded_at = lambda _store, item_id, _where: replaced_at if item_id == "keep" else None
    seed = None if seed_type is None else SimpleNamespace(
        id="seed", memory_type=seed_type, summary="Fictional earlier discovery.",
        happened_at=None, extra={},
    )
    store = SimpleNamespace(
        resource_repo=SimpleNamespace(list_resources=lambda _where: {}),
        memory_item_repo=SimpleNamespace(get_item=lambda *_args, **_kwargs: seed),
    )
    state = {
        "needs_retrieval": True,
        "new_message": "hello",
        "item_hits": [("keep", 0.9), ("audit", 0.8)],
        "item_pool": {
            "keep": {
                "id": "keep",
                "memory_type": "profile",
                "summary": "TestOwner likes continuity.",
                "extra": {},
            },
            "audit": {
                "id": "audit",
                "memory_type": "subconscious",
                "summary": "Notice the quiet signal before answering.",
                "extra": {"apimw_subconscious_insight": True},
            },
        },
        "category_hits": [],
        "graph_edges": {"keep": ("evokes", "seed")},
        "category_pool": {"unused": object()},
        "resource_pool": {},
        "store": store,
        "where": {},
    }

    out = mixin._rag_build_context(state, None)

    assert [item["id"] for item in out["response"]["items"]] == ["keep"]
    item = out["response"]["items"][0]
    assert item["superseded_at"] == replaced_at
    assert ("shaped_by" in item) == (seed_type == "knowledge")
