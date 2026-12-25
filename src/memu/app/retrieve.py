from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from memu.app.dossier import _DossierLineage, _item_sort_key, _membership_needs_review
from memu.app.dossier_revision import render_memory_records
from memu.database.models import entity_is_ignored
from memu.utils.taxonomy import format_category_summary_line
from memu.database.vector import (
    autocut_first_cluster,
    cosine_topk,
    relative_score_fusion,
)
from memu.prompts.retrieve.pre_retrieval_decision import (
    USER_PROMPT as PRE_RETRIEVAL_USER_PROMPT,
)
from memu.prompts.retrieve.pre_retrieval_decision import (
    forced_query_system_prompt as _forced_query_system_prompt,
)
from memu.prompts.retrieve.pre_retrieval_decision import (
    system_prompt_for_angle as _system_prompt_for_angle,
)
from memu.workflow.step import WorkflowState, WorkflowStep

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from memu.app.service import Context
    from memu.app.settings import RetrieveConfig
    from memu.database.interfaces import Database


def _ordinary_memory(item: Any) -> bool:
    return item.memory_type != "narrative_self" and not (item.extra or {}).get("apimw_subconscious_insight")


def add_memory_changes(
    items: list[dict[str, Any]],
    store: Database,
    where: Mapping[str, Any],
    *,
    limit: int,
    pool: Mapping[str, Any] | None = None,
    dossier_refs: Mapping[str, int] | None = None,
) -> None:
    """Connect selected memories to their latest state, or one step back on reverse hits."""
    selected = {
        item["id"]: item for item in items
        if item.get("memory_type") not in {"narrative_self", "procedural"}
    }
    if not selected:
        return
    changes = store.triple_repo.resolved_memory_edges(["evolved_into"], where)
    forward: dict[str, list[str]] = {}
    for earlier, _, later in changes:
        forward.setdefault(earlier, []).append(later)

    pairs: list[tuple[str, str]] = []
    for seed in selected:
        # Skip unselected intermediate steps, not a selected link in the story.
        pending = list(forward.get(seed, []))
        seen = {seed}
        while pending:
            mid = pending.pop()
            if mid in seen:
                continue
            seen.add(mid)
            if mid in selected or (dossier_refs and mid in dossier_refs) or mid not in forward:
                pairs.append((seed, mid))
            else:
                pending.extend(forward[mid])
    reached = {later for _, later in pairs}
    pairs.extend(
        (earlier, later) for earlier, _, later in changes
        if later in selected and later not in reached and later not in forward
    )
    if not pairs:
        return
    if pool is None:
        pool = store.memory_item_repo.list_items_by_ids(
            {mid for pair in pairs for mid in pair}, where, include_embeddings=False,
        )
    for earlier, later in pairs:
        if dossier_refs and later in dossier_refs and earlier in selected:
            selected[earlier].setdefault("evolved_into", []).append(
                {"id": later, "memory_ref": dossier_refs[later]}
            )
            continue
        row = pool.get(later)
        if row is None or not _ordinary_memory(row):
            continue
        neighbor = later if earlier in selected else earlier
        if neighbor not in selected and limit > 0:
            other = pool.get(neighbor)
            if other is None or not _ordinary_memory(other):
                continue
            selected[neighbor] = {**other.model_dump(exclude={"embedding"}), "score": 0.0}
            items.append(selected[neighbor])
            limit -= 1
        # A full graph quota must never leave an old hit looking current.
        if earlier in selected:
            selected[earlier].setdefault("evolved_into", []).append({
                key: getattr(row, key) for key in ("id", "memory_type", "summary", "happened_at", "created_at")
            })


def _trim_graph_results(items: list[dict[str, Any]], seeds: int, limit: int) -> None:
    # Reserve graph slots for updates before entity/association hits.
    updates = {new["id"] for it in items[:seeds] for new in it.get("evolved_into", [])}
    ranked = sorted(items[seeds:], key=lambda it: (
        it["id"] not in updates, not it.get("evolved_into"),
    ))
    items[seeds:] = ranked[:limit]

    # Inline successors are shallow. Bypass discarded intermediates on every branch.
    skipped = {it["id"]: it["evolved_into"] for it in ranked[limit:] if it.get("evolved_into")}
    if not skipped:
        return
    for item in items:
        if not any(row["id"] in skipped for row in item.get("evolved_into", [])):
            continue
        pending = list(reversed(item.pop("evolved_into")))
        seen = {item["id"]}
        while pending:
            row = pending.pop()
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            if row["id"] in skipped:
                pending.extend(reversed(skipped[row["id"]]))
            else:
                item.setdefault("evolved_into", []).append(row)


class RetrieveMixin:
    if TYPE_CHECKING:
        retrieve_config: RetrieveConfig
        _run_workflow: Callable[..., Awaitable[WorkflowState]]
        _get_context: Callable[[], Context]
        _get_database: Callable[[], Database]
        _select_chat_client: Callable[..., Any]
        _select_embedding_client: Callable[[Mapping[str, Any] | None], Any]
        _resource_caption_embedding_cache: dict[str, tuple[str, list[float]]]
        _model_dump_without_embeddings: Callable[[BaseModel], dict[str, Any]]
        _extract_json_blob: Callable[[str], str]
        _escape_prompt_value: Callable[[str], str]
        extract_memory_refs: Callable[..., list[int]]
        user_model: type[BaseModel]

    async def retrieve(
        self,
        queries: list[dict[str, Any]],
        where: dict[str, Any] | None = None,
        as_of: datetime | None = None,
        rewrite_angle: int = 0,
        mental_health_enabled: bool = True,
        force_retrieve: bool = False,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        if not queries:
            raise ValueError("empty_queries")
        ctx = self._get_context()
        store = self._get_database()
        new_message = self._extract_query_text(queries[-1])
        where_filters = self._normalize_where(where)

        context_queries = queries[:-1] if len(queries) > 1 else []

        workflow_name = "retrieve_rag"

        state: WorkflowState = {
            "new_message": new_message,
            "context_queries": list(context_queries),
            "rewrite_angle": int(rewrite_angle) if rewrite_angle is not None else 0,
            "mental_health_enabled": bool(mental_health_enabled),
            "force_retrieve": bool(force_retrieve),
            "ctx": ctx,
            "store": store,
            "where": where_filters,
            "as_of": as_of,
        }
        trace_id_clean = str(trace_id or "").strip()
        if trace_id_clean:
            state["trace_id"] = trace_id_clean

        result = await self._run_workflow(workflow_name, state)
        response = cast(dict[str, Any] | None, result.get("response"))
        if response is None:
            msg = "Retrieve workflow failed to produce a response"
            raise RuntimeError(msg)
        return response

    async def sensory_search(
        self,
        query: str,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        visual_query = str(query or "").strip()
        if not visual_query:
            raise ValueError("empty_visual_query")
        store = self._get_database()
        state: WorkflowState = {
            "needs_retrieval": True,
            "proceed_to_resources": True,
            "visual_memory_query": visual_query,
            "store": store,
            "where": self._normalize_where(where),
        }
        await self._rag_recall_resources(state, None)
        return {
            "visual_memory_query": visual_query,
            "resource_candidates": self._materialize_resource_candidates(
                state.get("resource_candidate_lanes"),
                state.get("resource_pool") or {},
            ),
        }

    def _normalize_where(self, where: Mapping[str, Any] | None) -> dict[str, Any]:
        if not where:
            return {}

        valid_fields = set(self.user_model.model_fields.keys())
        cleaned: dict[str, Any] = {}

        for raw_key, value in where.items():
            if value is None:
                continue
            field = raw_key.split("__", 1)[0]
            if field not in valid_fields:
                msg = f"Unknown filter field '{field}' for current user scope"
                raise ValueError(msg)
            cleaned[raw_key] = value

        return cleaned

    def _build_rag_retrieve_workflow(self) -> list[WorkflowStep]:
        steps = [
            WorkflowStep(
                step_id="route_intention",
                role="route_intention",
                handler=self._rag_route_intention,
                requires={"new_message", "context_queries"},
                produces={"needs_retrieval", "active_query", "visual_memory_query", "temporal_start", "temporal_end"},
                capabilities={"llm"},
                config={"chat_llm_profile": self.retrieve_config.sufficiency_check_llm_profile},
            ),
            WorkflowStep(
                step_id="route_category",
                role="route_category",
                handler=self._rag_route_category,
                requires={"needs_retrieval", "active_query", "ctx", "store", "where"},
                produces={"category_hits", "category_summary_lookup", "query_vector"},
                capabilities={"vector"},
                config={"embed_llm_profile": "embedding"},
            ),
            WorkflowStep(
                step_id="sufficiency_after_category",
                role="sufficiency_check",
                handler=self._rag_category_sufficiency,
                requires={
                    "needs_retrieval",
                    "new_message",
                    "active_query",
                    "context_queries",
                    "category_hits",
                    "ctx",
                    "store",
                    "where",
                },
                produces={
                    "proceed_to_items",
                    "query_vector",
                    "requested_memory_refs",
                    "visual_memory_query",
                    "temporal_start",
                    "temporal_end",
                },
                capabilities={"llm"},
                config={
                    "chat_llm_profile": self.retrieve_config.sufficiency_check_llm_profile,
                    "embed_llm_profile": "embedding",
                },
            ),
            WorkflowStep(
                step_id="recall_items",
                role="recall_items",
                handler=self._rag_recall_items,
                requires={
                    "needs_retrieval",
                    "proceed_to_items",
                    "ctx",
                    "store",
                    "where",
                    "active_query",
                    "query_vector",
                    "requested_memory_refs",
                },
                produces={"item_hits", "query_vector"},
                capabilities={"vector"},
                config={"embed_llm_profile": "embedding"},
            ),
            WorkflowStep(
                step_id="sufficiency_after_items",
                role="sufficiency_check",
                handler=self._rag_item_sufficiency,
                requires={
                    "needs_retrieval",
                    "active_query",
                    "visual_memory_query",
                    "context_queries",
                    "item_hits",
                    "ctx",
                    "store",
                    "where",
                },
                produces={"proceed_to_resources", "query_vector"},
                capabilities={"llm"},
                config={
                    "chat_llm_profile": self.retrieve_config.sufficiency_check_llm_profile,
                    "embed_llm_profile": "embedding",
                },
            ),
            WorkflowStep(
                step_id="recall_resources",
                role="recall_resources",
                handler=self._rag_recall_resources,
                requires={
                    "needs_retrieval",
                    "proceed_to_resources",
                    "store",
                    "where",
                    "visual_memory_query",
                },
                produces={"resource_candidate_lanes"},
                capabilities={"vector"},
                config={"embed_llm_profile": "embedding"},
            ),
            WorkflowStep(
                step_id="build_context",
                role="build_context",
                handler=self._rag_build_context,
                requires={"needs_retrieval", "new_message", "active_query", "ctx", "store", "where"},
                produces={"response"},
                capabilities=set(),
            ),
        ]
        return steps

    def _list_retrieve_initial_keys(self) -> set[str]:
        return {
            "new_message",
            "context_queries",
            "ctx",
            "store",
            "where",
            "as_of",
            "mental_health_enabled",
            "force_retrieve",
        }

    async def _rag_route_intention(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        if bool(state.get("force_retrieve")):
            state.update({
                "needs_retrieval": True,
                "active_query": "",
                "mental_health_query": None,
                "visual_memory_query": None,
                "temporal_start": None,
                "temporal_end": None,
                "proceed_to_items": False,
                "proceed_to_resources": False,
            })
            return state

        llm_client = self._select_chat_client(step_context)
        mental_health_enabled = bool(state.get("mental_health_enabled", True))
        angle_prompt = _system_prompt_for_angle(
            state.get("rewrite_angle"),
            include_mental_health_query=mental_health_enabled,
        )
        needs_retrieval, active_query, raw_response = await self._decide_if_retrieval_needed(
            state["new_message"],
            state["context_queries"],
            retrieved_content=None,
            system_prompt=angle_prompt,
            include_mental_health_query=mental_health_enabled,
            llm_client=llm_client,
        )
        mental_health_query = self._extract_mental_health_query(raw_response) if mental_health_enabled else None
        visual_memory_query = self._extract_visual_memory_query(raw_response)
        temporal_start, temporal_end = self._extract_temporal_range(raw_response)

        state.update({
            "needs_retrieval": needs_retrieval,
            "active_query": active_query,
            "mental_health_query": mental_health_query,
            "visual_memory_query": visual_memory_query,
            "temporal_start": temporal_start,
            "temporal_end": temporal_end,
            "proceed_to_items": False,
            "proceed_to_resources": False,
        })
        return state

    async def _rag_route_category(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        if not state.get("needs_retrieval"):
            state["category_hits"] = []
            state["category_summary_lookup"] = {}
            state["query_vector"] = None
            return state
        if bool(state.get("force_retrieve")):
            state["category_hits"] = []
            state["category_summary_lookup"] = {}
            state["category_pool"] = {}
            state["query_vector"] = None
            return state

        embed_client = self._select_embedding_client(step_context)
        where_filters = state["where"]
        category_rows = [
            category
            for category in self.list_active_dossiers(where_filters)
            if category.anchor_role is None
        ]
        category_pool = {category.id: category for category in category_rows}
        qvec = (await embed_client.embed([state["active_query"]]))[0]
        identity = await self.search_dossiers(
            qvec,
            where=where_filters,
            view="identity",
            activity="active",
            limit=self.retrieve_config.category.top_k,
            min_score=-1.0,
            categories=category_rows,
        )
        content = await self.search_dossiers(
            qvec,
            where=where_filters,
            view="content",
            activity="active",
            limit=self.retrieve_config.category.top_k,
            min_score=-1.0,
            embedding_client=embed_client,
            categories=category_rows,
        )
        fused = relative_score_fusion(
            [(category.id, score) for category, score in identity],
            [(category.id, score) for category, score in content],
        )[: self.retrieve_config.category.max_count]
        hits = autocut_first_cluster(fused)
        summary_lookup = {
            category.id: str(category.summary or "")
            for category in category_rows
        }
        state.update({
            "query_vector": qvec,
            "category_hits": hits,
            "category_summary_lookup": summary_lookup,
            "category_pool": category_pool,
        })
        return state

    def _append_dossier_updates(
        self, state: WorkflowState, summaries: dict[str, str], categories: dict[str, Any],
    ) -> dict[str, int]:
        """Show pending evidence in this turn only, before judging sufficiency."""
        store, scope = state["store"], state["where"]
        relations = store.category_item_repo.list_relations({**scope, "category_id__in": list(summaries)})
        pending = {rel.item_id for rel in relations if _membership_needs_review(rel)}
        members = store.memory_item_repo.list_items_by_ids(pending, scope, include_superseded=True) if pending else {}
        refs = {cid: set(self.extract_memory_refs(text)) for cid, text in summaries.items()}
        lineage = _DossierLineage(store, scope, members, refs=set().union(*refs.values()))
        items = lineage.items
        shown: dict[str, int] = {}
        for cid, summary in summaries.items():
            links = [rel for rel in relations if rel.category_id == cid]
            ids = {rel.item_id for rel in links if rel.item_id in members and _membership_needs_review(rel)}
            cited = {mid for mid, item in items.items() if item.memory_ref in refs[cid]}
            due, _ = lineage.citation_review(cited, links, None, set())
            changes = set(lineage.changes(ids | set(due), set()))
            ids.difference_update(lineage.replacements)
            for mid in cited & lineage.replacements.keys():
                # A cited duplicate's keeper may itself have been corrected.
                current, _ = lineage.survivor(mid)
                original = items[mid]
                while original.merged_into:
                    original = items[original.merged_into]
                if current != original.id:
                    changes.add((mid, "superseded_by", current))
                changes.update(lineage.changes({current}, set()))
            lines = []
            for old, predicate, new in sorted(changes):
                if predicate == "evolved_into":
                    ids.add(old)
                ids.add(new)
                lines.append(f"[M{items[old].memory_ref}] {predicate} [M{items[new].memory_ref}]")
            records = [items[mid] for mid in ids - shown.keys() if _ordinary_memory(items[mid])]
            if records:
                lines.append(render_memory_records(sorted(records, key=_item_sort_key), include_relative=False))
                shown.update((item.id, item.memory_ref) for item in records)
            if lines:
                text = summary + "\n\n### Memories since my last revision\n" + "\n".join(lines)
                summaries[cid] = text
                categories[cid] = categories[cid].model_copy(update={"summary": text})
        return shown

    async def _rag_category_sufficiency(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        if not state.get("needs_retrieval"):
            state["proceed_to_items"] = False
            state["requested_memory_refs"] = []
            return state

        retrieved_content = ""
        hits = [] if bool(state.get("force_retrieve")) else (state.get("category_hits") or [])
        if hits:
            store = state["store"]
            where_filters = state["where"]
            category_pool = state.get("category_pool") or store.memory_category_repo.list_categories(where_filters)
            lookup = state.get("category_summary_lookup", {})
            summaries = {cid: lookup.get(cid) or category_pool[cid].summary or "" for cid, _ in hits}
            if state.get("as_of") is None:
                category_pool = state["category_pool"] = dict(category_pool)
                state["dossier_refs"] = self._append_dossier_updates(state, summaries, category_pool)
            retrieved_content = self._format_category_content(
                hits,
                summaries,
                categories=category_pool,
            )

        llm_client = self._select_chat_client(step_context)
        mental_health_enabled = bool(state.get("mental_health_enabled", True))
        force_retrieve = bool(state.get("force_retrieve"))
        if force_retrieve:
            needs_more, active_query, raw_response = await self._decide_if_retrieval_needed(
                state["new_message"],
                state["context_queries"],
                retrieved_content=retrieved_content,
                system_prompt=_forced_query_system_prompt(include_mental_health_query=mental_health_enabled),
                include_mental_health_query=mental_health_enabled,
                llm_client=llm_client,
                require_decision=False,
            )
        else:
            needs_more, active_query, raw_response = await self._decide_if_retrieval_needed(
                state["new_message"],
                state["context_queries"],
                retrieved_content=retrieved_content,
                system_prompt=_system_prompt_for_angle(
                    0,
                    include_mental_health_query=mental_health_enabled,
                    include_memory_refs=bool(retrieved_content),
                ),
                include_mental_health_query=mental_health_enabled,
                llm_client=llm_client,
            )
        requested = self.extract_memory_refs(raw_response) if retrieved_content else []
        state["requested_memory_refs"] = list(dict.fromkeys(requested))
        if state.get("temporal_start") is None and state.get("temporal_end") is None:
            state["temporal_start"], state["temporal_end"] = self._extract_temporal_range(raw_response)
        if mental_health_enabled:
            mental_health_query = self._extract_mental_health_query(raw_response)
            if mental_health_query:
                state["mental_health_query"] = mental_health_query
        visual_memory_query = self._extract_visual_memory_query(raw_response)
        if visual_memory_query:
            state["visual_memory_query"] = visual_memory_query
        state["active_query"] = active_query
        proceed_to_items = True if force_retrieve else needs_more
        state["proceed_to_items"] = proceed_to_items
        if proceed_to_items:
            embed_client = self._select_embedding_client(step_context)
            state["query_vector"] = (await embed_client.embed([state["active_query"]]))[0]
        return state

    def _find_entity_matches(self, text: str, store: Database, where: Mapping[str, Any] | None = None) -> list[Any]:
        all_entities = store.entity_repo.list_all(where)
        if not all_entities:
            return []
        text_lower = text.lower()
        return [
            entity for entity in all_entities
            if not entity_is_ignored(entity)
            and re.search(rf"(?<!\w){re.escape(entity.name.lower())}(?!\w)", text_lower)
        ]

    def _find_superseded_at(
        self,
        store: Database,
        item_id: str,
        where: Mapping[str, Any] | None = None,
    ) -> datetime | None:
        edges = store.triple_repo.get_edges_from(item_id, predicate="superseded_by", where=where)
        if not edges:
            return None
        # SQLite strips the timezone from UTC triple timestamps.
        timestamp = edges[0].valid_from
        return timestamp.replace(tzinfo=UTC) if timestamp is not None and timestamp.tzinfo is None else timestamp

    def _get_entity_seed_memory_ids(
        self,
        entities: list[Any],
        store: Database,
        where: Mapping[str, Any] | None = None,
        as_of: datetime | None = None,
    ) -> tuple[list[str], dict[str, str]]:
        memory_ids: list[str] = []
        seen: set[str] = set()
        provenance: dict[str, str] = {}
        for entity in entities:
            triples = store.triple_repo.get_edges_to(entity.id, predicate="mentions", where=where, as_of=as_of)
            for t in triples:
                if t.subject_id not in seen:
                    seen.add(t.subject_id)
                    memory_ids.append(t.subject_id)
                    provenance[t.subject_id] = f"found via entity '{entity.name}'"
        return memory_ids, provenance

    async def _rag_recall_items(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        requested_refs = state.get("requested_memory_refs") or []
        if not state.get("needs_retrieval") or (
            not state.get("proceed_to_items") and not requested_refs
        ):
            state["item_hits"] = []
            return state

        store = state["store"]
        where_filters = state["where"]
        include_superseded = state.get("as_of") is not None
        shown = set(state.get("dossier_refs", {}))
        item_filters = {**where_filters, "id__not_in": shown} if shown else where_filters
        items_pool = store.memory_item_repo.list_items(
            item_filters,
            include_superseded=include_superseded,
            include_embeddings=False,
        )
        exact_ids: list[str] = []
        for memory_ref in requested_refs:
            item = store.memory_item_repo.get_item_by_memory_ref(memory_ref, where_filters)
            seen: set[str] = set()
            while item is not None and item.id not in shown and item.id not in items_pool and item.id not in seen:
                seen.add(item.id)
                target_id = item.merged_into
                if not target_id and not include_superseded:
                    edges = store.triple_repo.get_edges_from(item.id, "superseded_by", where=where_filters)
                    target_id = edges[0].object_id if edges else None
                if not target_id:
                    break
                item = store.memory_item_repo.list_items_by_ids(
                    {target_id}, where_filters, include_superseded=True, include_merged=True,
                    include_embeddings=False,
                ).get(target_id)
            if item is not None and item.id in items_pool and item.id not in exact_ids:
                exact_ids.append(item.id)
        if not state.get("proceed_to_items"):
            state["item_hits"] = [(item_id, 0.0) for item_id in exact_ids]
            state["item_pool"] = items_pool
            state["graph_provenance"] = {}
            state["graph_edges"] = {}
            state["seed_count"] = len(exact_ids)
            return state
        qvec = state.get("query_vector")
        if qvec is None:
            embed_client = self._select_embedding_client(step_context)
            qvec = (await embed_client.embed([state["active_query"]]))[0]
            state["query_vector"] = qvec
        item_cfg = self.retrieve_config.item

        temporal_start = state.get("temporal_start")
        temporal_end = state.get("temporal_end")
        search_top_k = (
            max(item_cfg.top_k, item_cfg.fts_top_k)
            if temporal_start is not None or temporal_end is not None
            else item_cfg.top_k
        )
        vector_hits = store.memory_item_repo.vector_search_items(
            qvec,
            search_top_k,
            where=item_filters,
            ranking=item_cfg.ranking,
            recency_decay_days=item_cfg.recency_decay_days,
            fts_query=state.get("active_query"),
            fts_enabled=item_cfg.fts_enabled,
            fts_top_k=item_cfg.fts_top_k,
            rrf_k=item_cfg.rrf_k,
            include_superseded=include_superseded,
            exclude_prompt_only=True,
        )
        if temporal_start is not None or temporal_end is not None:

            def in_range(hit: tuple[str, float]) -> bool:
                item = items_pool.get(hit[0])
                happened_at = getattr(item, "happened_at", None)
                # ponytail: undated memories stay eligible but rank after known in-range matches.
                if happened_at is None:
                    return False
                happened_day = happened_at.date() if isinstance(happened_at, datetime) else happened_at
                return not (
                    temporal_start is not None and happened_day < temporal_start
                    or temporal_end is not None and happened_day > temporal_end
                )

            vector_hits = sorted(vector_hits, key=lambda hit: not in_range(hit))[: item_cfg.top_k]

        graph_cfg = self.retrieve_config.graph
        graph_provenance: dict[str, str] = {}
        graph_edges: dict[str, tuple[str, str]] = {}
        state["seed_count"] = len(set(exact_ids).union(mid for mid, _ in vector_hits))

        if graph_cfg.enabled:
            eligible_graph_ids = {mid for mid, item in items_pool.items() if _ordinary_memory(item)}
            entity_seed_ids: list[str] = []
            expanded_ids: list[str] = []
            matched_entities = self._find_entity_matches(state["active_query"], store, where_filters)
            if matched_entities:
                entity_seed_ids, provenance = self._get_entity_seed_memory_ids(
                    matched_entities,
                    store,
                    where_filters,
                    as_of=state.get("as_of"),
                )
                entity_items = store.memory_item_repo.list_items_by_ids(
                    set(entity_seed_ids) - shown,
                    where_filters,
                    include_superseded=include_superseded,
                    include_embeddings=True,
                )
                entity_seed_ids = [
                    item_id
                    for item_id, score in cosine_topk(
                        qvec,
                        ((item_id, item.embedding) for item_id, item in entity_items.items()),
                        k=len(entity_items),
                    )
                    if score >= graph_cfg.min_entity_similarity
                ]
                graph_provenance.update({item_id: provenance[item_id] for item_id in entity_seed_ids})

            vector_ids = [item_id for item_id, _ in vector_hits]
            all_seed_ids = list(dict.fromkeys(vector_ids + entity_seed_ids))
            if all_seed_ids:
                # Exclude "mentions" so expansion follows only semantic edges
                sem_predicates = [
                    "causes", "evokes", "conflicts_with", "parallels", "shapes",
                ]
                expanded_edges = store.triple_repo.get_connected_memory_edges(
                    all_seed_ids,
                    predicates=sem_predicates,
                    max_per_source=3,
                    where=where_filters,
                    as_of=state.get("as_of"),
                    eligible_ids=eligible_graph_ids,
                )
                expanded_ids = [mid for (mid, _, _) in expanded_edges]
                for mid, predicate, seed_id in expanded_edges:
                    if mid not in graph_edges:
                        graph_edges[mid] = (predicate, seed_id)

            vector_id_set = {item_id for item_id, _ in vector_hits}
            graph_only = [
                mid for mid in (entity_seed_ids + expanded_ids)
                if mid not in vector_id_set
                and mid in eligible_graph_ids
            ]
            seen: set[str] = set()
            deduped: list[str] = []
            for mid in graph_only:
                if mid not in seen:
                    seen.add(mid)
                    deduped.append(mid)
            deduped = deduped[:graph_cfg.max_graph_results]
            # score=0.0 is a sentinel for graph-expanded hits (no cosine score); not a weak match
            vector_hits = list(vector_hits) + [(mid, 0.0) for mid in deduped]

            if not include_superseded and any(item.memory_type == "narrative_self" for item in items_pool.values()):
                snapshots = store.memory_item_repo.vector_search_items(
                    qvec, 1, where={**where_filters, "memory_type": "narrative_self"},
                )
                if snapshots and snapshots[0][1] >= graph_cfg.min_entity_similarity:
                    state["earlier_self"] = snapshots[0]

        exact_id_set = set(exact_ids)
        state["item_hits"] = [(item_id, 0.0) for item_id in exact_ids] + [
            hit for hit in vector_hits if hit[0] not in exact_id_set
        ]
        state["item_pool"] = items_pool
        state["graph_provenance"] = graph_provenance
        state["graph_edges"] = graph_edges
        return state

    async def _rag_item_sufficiency(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        state["proceed_to_resources"] = bool(
            state.get("needs_retrieval") and state.get("visual_memory_query")
        )
        return state

    async def _rag_recall_resources(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        if (
            not state.get("needs_retrieval")
            or not state.get("proceed_to_resources")
            or self.retrieve_config.resource.top_k == 0
        ):
            state["resource_candidate_lanes"] = {}
            return state

        store = state["store"]
        where_filters = state["where"]
        resource_pool = store.resource_repo.list_resources(where_filters)
        state["resource_pool"] = resource_pool
        visual_corpus = self._resource_visual_corpus(resources=resource_pool)
        captions = [
            (resource_id, str(resource.caption or "").strip())
            for resource_id, resource in resource_pool.items()
            if resource.modality in {"image", "audio", "video"}
            and str(resource.caption or "").strip()
        ]
        if not visual_corpus and not captions:
            state["resource_candidate_lanes"] = {}
            return state

        embed_client = self._select_embedding_client(step_context)
        qvec = (await embed_client.embed([state["visual_memory_query"]]))[0]
        missing = [
            (resource_id, caption)
            for resource_id, caption in captions
            if self._resource_caption_embedding_cache.get(resource_id, (None,))[0] != caption
        ]
        if missing:
            embeddings = await embed_client.embed([caption for _, caption in missing])
            if len(embeddings) != len(missing):
                raise ValueError("Resource caption embedding response count does not match input")
            for (resource_id, caption), embedding in zip(missing, embeddings, strict=True):
                self._resource_caption_embedding_cache[resource_id] = (caption, embedding)
        caption_corpus = [
            (resource_id, self._resource_caption_embedding_cache[resource_id][1])
            for resource_id, _caption in captions
        ]
        top_k = self.retrieve_config.resource.top_k
        state["resource_candidate_lanes"] = {
            "media": cosine_topk(qvec, visual_corpus, k=top_k),
            "caption": cosine_topk(qvec, caption_corpus, k=top_k),
        }
        return state

    def _rag_build_context(self, state: WorkflowState, _: Any) -> WorkflowState:
        response = {
            "needs_retrieval": bool(state.get("needs_retrieval")),
            "new_message": state["new_message"],
            "active_query": state.get("active_query", ""),
            "temporal_start": state["temporal_start"].isoformat() if state.get("temporal_start") else None,
            "temporal_end": state["temporal_end"].isoformat() if state.get("temporal_end") else None,
            "mental_health_query": state.get("mental_health_query"),
            "visual_memory_query": state.get("visual_memory_query"),
            "categories": [],
            "items": [],
            "resources": [],
            "resource_candidates": {},
        }
        if state.get("needs_retrieval"):
            store = state["store"]
            where_filters = state["where"]
            include_superseded = state.get("as_of") is not None
            categories_pool = state.get("category_pool") or store.memory_category_repo.list_categories(where_filters)
            items_pool = state.get("item_pool") or store.memory_item_repo.list_items(
                where_filters,
                include_superseded=include_superseded,
                include_embeddings=False,
            )
            response["categories"] = self._materialize_hits(
                state.get("category_hits", []),
                categories_pool,
            )
            response["items"] = self._materialize_hits(state.get("item_hits", []), items_pool)
            # Snapshots have a separate one-result similarity search.
            response["items"] = [
                it for it in response["items"]
                if (it.get("memory_type") or "") != "narrative_self"
                and not (it.get("extra") or {}).get("apimw_subconscious_insight")
            ]
            graph_provenance = state.get("graph_provenance") or {}
            graph_edges = state.get("graph_edges") or {}
            for item_data in response["items"]:
                item_id = item_data.get("id")
                if not item_id:
                    continue
                superseded_at = self._find_superseded_at(store, item_id, where_filters)
                if superseded_at is not None:
                    item_data["superseded_at"] = superseded_at
                if item_id in graph_provenance:
                    item_data["via_graph"] = graph_provenance[item_id]
                if item_id in graph_edges:
                    predicate, seed_id = graph_edges[item_id]
                    seed = store.memory_item_repo.get_item(seed_id, include_superseded=include_superseded)
                    if seed is None or (seed.memory_type or "") == "narrative_self":
                        continue
                    item_data["shaped_by"] = {
                        "predicate": predicate,
                        "id": seed.id,
                        "memory_type": seed.memory_type,
                        "summary": seed.summary,
                        "happened_at": seed.happened_at,
                        "extra": seed.extra,
                        "superseded_at": self._find_superseded_at(store, seed.id, where_filters),
                    }
            if not include_superseded and "seed_count" in state and self.retrieve_config.graph.enabled:
                seeds = state["seed_count"]
                limit = self.retrieve_config.graph.max_graph_results
                items = response["items"]
                add_memory_changes(items, store, where_filters, limit=limit, pool=items_pool,
                                   dossier_refs=state.get("dossier_refs"))
                _trim_graph_results(items, seeds, limit)
                if state.get("earlier_self"):
                    items.extend(self._materialize_hits([state["earlier_self"]], items_pool))
            lanes = state.get("resource_candidate_lanes") or {}
            resources_pool = state.get("resource_pool") or {}
            response["resource_candidates"] = self._materialize_resource_candidates(lanes, resources_pool)
        state["response"] = response
        return state

    @staticmethod
    def _materialize_resource_candidates(
        lanes: Any,
        resources_pool: Mapping[str, Any],
    ) -> dict[str, list[dict[str, str]]]:
        return {
            lane: [
                {
                    "id": resource_id,
                    "modality": resources_pool[resource_id].modality,
                    "caption": str(resources_pool[resource_id].caption or "").strip(),
                    "evidence": lane,
                }
                for resource_id, _score in hits
                if resource_id in resources_pool
            ]
            for lane, hits in (lanes or {}).items()
        }


    async def _decide_if_retrieval_needed(
        self,
        new_message: str,
        context_queries: list[dict[str, Any]] | None,
        retrieved_content: str | None = None,
        system_prompt: str | None = None,
        include_mental_health_query: bool = True,
        llm_client: Any | None = None,
        require_decision: bool = True,
    ) -> tuple[bool, str, str]:
        history_text = self._format_query_context(context_queries)
        retrieved_section = ""
        if retrieved_content:
            retrieved_section = f"\nRetrieved so far:\n\n{retrieved_content}\n"

        prompt = PRE_RETRIEVAL_USER_PROMPT
        user_prompt = prompt.format(
            new_message=self._escape_prompt_value(new_message),
            conversation_history=self._escape_prompt_value(history_text),
            retrieved_section=self._escape_prompt_value(retrieved_section),
        )

        sys_prompt = system_prompt or _system_prompt_for_angle(
            0,
            include_mental_health_query=include_mental_health_query,
        )
        client = llm_client or self._select_chat_client(None)
        response = await client.chat(user_prompt, system_prompt=sys_prompt)
        active_query = self._extract_active_query(response)
        if not require_decision:
            if not active_query:
                raise ValueError("retrieval query missing active_query")
            return True, active_query, response

        decision = self._extract_decision(response)
        if decision == "RETRIEVE" and not active_query:
            raise ValueError("retrieval decision missing active_query")

        # Caller can pull optional side queries out of `response` if it cares.
        return decision == "RETRIEVE", active_query or "", response

    def _format_query_context(self, queries: list[dict[str, Any]] | None) -> str:
        if not queries:
            return "No query context."

        by_role: dict[str, list[str]] = {}
        passthrough: list[str] = []
        for q in queries:
            if not isinstance(q, dict):
                raise TypeError("INVALID_CONTEXT_QUERY")
            role = str(q.get("role", "user") or "user").strip()
            content = q.get("content")
            if isinstance(content, dict):
                text = str(content.get("text", "") or "").strip()
            elif isinstance(content, str):
                text = content.strip()
            else:
                raise TypeError("INVALID_CONTEXT_QUERY")
            if text:
                role_key = role.lower()
                if role_key in {
                    "identity_context",
                    "all_categories_summary",
                    "history",
                    "cross_conversation",
                    "memory_cache",
                    "intentions",
                }:
                    by_role.setdefault(role_key, []).append(text)
                else:
                    passthrough.append(f"- [{role}]:\n{text}")

        blocks: list[str] = []
        identity = "\n\n".join(by_role.get("identity_context", []))
        if identity:
            blocks.append(identity)
        all_categories = "\n\n".join(by_role.get("all_categories_summary", []))
        if all_categories:
            blocks.append(all_categories)
        history_text = "\n\n".join(by_role.get("history", []))
        if history_text:
            blocks.append(history_text)
        cross_text = "\n\n".join(by_role.get("cross_conversation", []))
        if cross_text:
            blocks.append(cross_text)
        working_text = "\n".join(by_role.get("memory_cache", []))
        if working_text:
            blocks.append(f"My Working Thoughts:\n{working_text}")
        intentions_text = "\n\n".join(by_role.get("intentions", []))
        if intentions_text:
            blocks.append(f"My Intentions:\n{intentions_text}")
        blocks.extend(passthrough)

        if not blocks:
            return "No query context."

        return "\n\n".join(blocks)

    @staticmethod
    def _extract_query_text(query: dict[str, Any]) -> str:
        if not isinstance(query, dict):
            raise TypeError("INVALID")
        content = query.get("content")
        if isinstance(content, dict):
            text = content.get("text", "")
            if not text:
                raise ValueError("EMPTY")
            return str(text)
        elif isinstance(content, str):
            return content
        else:
            raise TypeError("INVALID")

    def _extract_decision(self, raw: str) -> str:
        if not raw or not str(raw).strip():
            raise ValueError("sufficiency check returned empty response")

        match = re.search(r"<decision>(.*?)</decision>", raw, re.IGNORECASE | re.DOTALL)
        if match:
            decision = match.group(1).strip().upper()
            if "NO_RETRIEVE" in decision or "NO RETRIEVE" in decision:
                return "NO_RETRIEVE"
            if "RETRIEVE" in decision:
                return "RETRIEVE"

        upper = raw.strip().upper()
        if "NO_RETRIEVE" in upper or "NO RETRIEVE" in upper:
            return "NO_RETRIEVE"

        return "RETRIEVE"

    def _extract_active_query(self, raw: str) -> str | None:
        match = re.search(r"<active_query>(.*?)</active_query>", raw, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        match = re.search(
            r"<active_query>(.*?)(?:</[^>]*query>|<mental_health_query>|<visual_memory_query>|<temporal_start>|$)",
            raw,
            re.IGNORECASE | re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        return None

    def _extract_mental_health_query(self, raw: str) -> str | None:
        match = re.search(r"<mental_health_query>(.*?)</mental_health_query>", raw, re.IGNORECASE | re.DOTALL)
        if match:
            text = match.group(1).strip()
            return text or None
        return None

    def _extract_visual_memory_query(self, raw: str) -> str | None:
        match = re.search(r"<visual_memory_query>(.*?)</visual_memory_query>", raw, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip() or None
        return None

    @staticmethod
    def _extract_temporal_range(raw: str) -> tuple[date | None, date | None]:
        values: list[date | None] = []
        for tag in ("temporal_start", "temporal_end"):
            match = re.search(rf"<{tag}>(.*?)</{tag}>", raw or "", re.IGNORECASE | re.DOTALL)
            text = match.group(1).strip() if match else ""
            if not text:
                values.append(None)
                continue
            try:
                values.append(date.fromisoformat(text))
            except ValueError:
                logger.warning("Ignoring invalid retrieval %s=%r", tag, text)
                return None, None
        start, end = values
        if start is not None and end is not None and start > end:
            logger.warning("Ignoring reversed retrieval temporal range %s..%s", start, end)
            return None, None
        return start, end

    def _materialize_hits(self, hits: Sequence[tuple[str, float]], pool: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for _id, score in hits:
            obj = pool.get(_id)
            if not obj:
                continue
            data = self._model_dump_without_embeddings(obj)
            if "memory_type" in data:
                data["speaker_id"] = data.get("speaker_id")
                data["speaker_label"] = data.get("speaker_label")
            data["score"] = float(score)
            out.append(data)
        return out

    def _format_category_content(
        self,
        hits: list[tuple[str, float]],
        summaries: dict[str, str],
        categories: Mapping[str, Any],
    ) -> str:
        lines = []
        for cid, _score in hits:
            cat = categories.get(cid)
            if not cat:
                continue
            summary = summaries.get(cid) or cat.summary or ""
            text = str(summary or "").strip()
            if not text:
                text = f"# {cat.name}"
            lines.append(format_category_summary_line(cat.name, text))
        return "\n\n".join(lines).strip()

    def _resource_visual_corpus(
        self, resources: Mapping[str, Any]
    ) -> list[tuple[str, list[float]]]:
        corpus: list[tuple[str, list[float]]] = []
        for rid, res in resources.items():
            if res.modality in {"image", "audio", "video"} and res.embedding:
                corpus.append((rid, res.embedding))
        return corpus
