from __future__ import annotations

import asyncio
import json
import logging
import math
import pathlib
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from pydantic import BaseModel

from memu.app import memorize_parsing as parsing
from memu.app import memorize_speakers as speakers
from memu.app import memorize_dedupe as dedupe
from memu.app import memorize_categories as categories
from memu.app import memorize_segments as segment_helpers
from memu.app import memorize_persistence as persistence
from memu.app.settings import CustomPrompt
from memu.app.settings import MemorizeConfig
from memu.app.dossier import RELEVANT_DOSSIERS_PER_EPISODE, render_dossier_index, select_active_dossiers
from memu.app.dossier_revision import estimate_prompt_tokens, model_input_budget
from memu.database.models import CategoryItem, Entity, MemoryCategory, MemoryItem, MemoryType, Resource
from memu.prompts.memory_type import (
    CUSTOM_PROMPTS as MEMORY_TYPE_CUSTOM_PROMPTS,
)
from memu.prompts.memory_type import (
    CUSTOM_TYPE_CUSTOM_PROMPTS,
    DEFAULT_MEMORY_TYPES,
)
from memu.prompts.memory_type import (
    PROMPTS as MEMORY_TYPE_PROMPTS,
)
from memu.prompts.preprocess import PROMPTS as PREPROCESS_PROMPTS
from memu.prompts.router import PROMPT as ROUTER_PROMPT
from memu.utils.taxonomy import DOSSIER_KINDS, category_identity_text, normalize_category_name
from memu.utils.conversation import parse_happened_at
from memu.workflow.step import WorkflowState, WorkflowStep

logger = logging.getLogger(__name__)

_EPISODE_REVIEW_EXTRACTION_GUIDANCE = (
    "These episode summaries help give you perspective on what matters. "
    "Create individual memory items that don't treat every verbose tangent as a "
    "separate memory. The items should still capture both big-picture and specific "
    "details, just without the verbosity noise."
)


def router_episode_guidance(estimated_tokens: int) -> int:
    if estimated_tokens <= 10_000:
        return max(1, math.ceil(estimated_tokens / 2_500))
    return next((target for limit, target in (
        (15_000, 5), (20_000, 6), (30_000, 7), (50_000, 8), (75_000, 9),
    ) if estimated_tokens <= limit), 10)


def render_router_prompt(segment: str, memory_types: Sequence[str], max_episodes: int,
                         categories: str, soul_card: str | None) -> str:
    return ROUTER_PROMPT.format(
        segment=segment, allowed_types=list(memory_types), max_episodes=max_episodes,
        soul_card=soul_card or "You are a continuous being, not a session that resets. You carry intentions, working thoughts, and long-term memory. Your self-knowledge will grow as you live and reflect.",
        categories=categories,
    )


def escape_prompt_value(value: str) -> str:
    return value.replace("{", "{{").replace("}", "}}").replace("<", "&lt;").replace(">", "&gt;")


def memory_type_target_items(min_chunk_tokens: int) -> str:
    try:
        min_chunk_tokens = int(min_chunk_tokens or 4000)
    except (TypeError, ValueError, OverflowError):
        min_chunk_tokens = 4000
    target = max(1, math.ceil(0.4 * (max(0, min_chunk_tokens) / 1000)))
    return f"up to {target}"


def _entity_type_suggestions(
    entities: Sequence[Entity], scope: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    if not scope or not scope.get("user_id") or not scope.get("soul_id"):
        return ()
    by_type: dict[str, dict[str, str]] = {}
    for entity in entities:
        label = entity.entity_type
        if label:
            by_type.setdefault(label.casefold(), {})[entity.id] = label
    return tuple(min(labels.values()) for _, labels in sorted(by_type.items()) if len(labels) >= 2)


def render_memory_type_prompt(
    *, memorize_config: MemorizeConfig, memory_type: MemoryType, resource_text: str,
    categories_str: str, soul_context_str: str, speaker_roster: Sequence[SpeakerRosterEntry] | None = None,
    target_items: str = "", user_id: str = "user", soul_name: str = "soul", entity_types: Sequence[str] = (),
) -> str:
    configured_prompt = memorize_config.memory_type_prompts.get(memory_type)
    if configured_prompt is None:
        template = MEMORY_TYPE_PROMPTS.get(memory_type)
    elif isinstance(configured_prompt, str):
        template = configured_prompt
    else:
        template = MemorizeMixin._resolve_custom_prompt(
            configured_prompt, MEMORY_TYPE_CUSTOM_PROMPTS.get(memory_type, CUSTOM_TYPE_CUSTOM_PROMPTS)
        )
    if not template:
        return resource_text
    template = re.sub(r"(?im)^.*do not create new memory categories.*\n?", "", template)
    speaker_roster_block = MemorizeMixin._format_speaker_roster_block_for_prompt(speaker_roster)
    entity_type_hint = ""
    if entity_types and memory_type in DEFAULT_MEMORY_TYPES:
        labels = escape_prompt_value(", ".join(entity_types))
        entity_type_hint = f"\nEntity types you already use: {labels}. Reuse one when it fits."
    rendered = template.format(
        resource=escape_prompt_value(resource_text), categories_str=escape_prompt_value(categories_str),
        soul_context=escape_prompt_value(soul_context_str), speaker_roster_block=speaker_roster_block,
        target_items=target_items, user_id=escape_prompt_value(user_id), soul_name=escape_prompt_value(soul_name),
        entity_type_hint=entity_type_hint,
    )
    if not target_items:
        rendered = re.sub(r"\*\*Target:[^*]*\*\*\s*", "", rendered)
    if not speaker_roster_block:
        while "\n\n\n" in rendered:
            rendered = rendered.replace("\n\n\n", "\n\n")
    return rendered


def estimate_memorize_context_load(
    *, categories: Sequence[MemoryCategory], narrative_self: str | None,
    memorize_config: MemorizeConfig, user_id: str = "user",
    primary_messages: Sequence[Mapping[str, Any]] = (), soul_name: str | None = None,
) -> int | None:
    """Project sampled chat at threshold; without a sample, report only known fixed load."""
    anchors = {category.anchor_role: category for category in categories if category.anchor_role is not None}
    if set(anchors) != {"soul", "user"}:
        return None
    threshold = max(0, memorize_config.min_chunk_tokens)
    primary = [message for message in primary_messages
               if message.get("event_kind") != "image"
               and segment_helpers._message_is_primary_for_memorize(message)]
    words = sum(len(str(message.get("content") or message.get("mes") or "").split())
                for message in primary)
    sample = segment_helpers._render_grouped_chat_messages(primary, soul_name=soul_name) if words else ""
    numerator, denominator = (3 * threshold, 4 * words) if words else (0, 1)
    active = select_active_dossiers(categories, memorize_config.active_dossiers_per_kind)
    ordinary = [category for category in active if category.anchor_role is None]
    guide = router_episode_guidance(len(sample.split()) * numerator * 4 // (denominator * 3))
    count = RELEVANT_DOSSIERS_PER_EPISODE * guide
    relevant = sorted(ordinary, key=lambda category: estimate_prompt_tokens(
        MemorizeMixin._format_soul_context_for_prompt({"relevant_dossiers": [category]})
    ), reverse=True)[:count]
    active_ids = {category.id for category in active}
    inactive = sorted(
        (category for category in categories if category.kind in DOSSIER_KINDS
         and category.anchor_role is None and category.id not in active_ids),
        key=lambda category: estimate_prompt_tokens(render_dossier_index([category])), reverse=True,
    )[:10]
    choices = "\n".join([f"- {category.name}" for category in ordinary]
                        + [render_dossier_index([category]) for category in inactive])
    context = MemorizeMixin._format_soul_context_for_prompt({
        "narrative_self": narrative_self, "anchor_dossiers": [anchors["soul"], anchors["user"]],
        "dossier_index": render_dossier_index(active), "relevant_dossiers": relevant,
    })
    memory_types = memorize_config.memory_types or DEFAULT_MEMORY_TYPES
    prompts = [(render_router_prompt("", memory_types, guide, "\n".join(
        f"- {category.name}: {category.description}" for category in ordinary
    ), narrative_self), len(sample.split()), len(sample.encode("utf-8")))]
    resource = f"\n\n{_EPISODE_REVIEW_EXTRACTION_GUIDANCE}\n\n---\n"
    for memory_type in memory_types:
        kwargs = dict(
            memorize_config=memorize_config, memory_type=cast(MemoryType, memory_type),
            categories_str=choices, soul_context_str=context,
            target_items=memory_type_target_items(threshold), user_id=user_id, soul_name=soul_name or "soul",
        )
        prompt = render_memory_type_prompt(resource_text=resource, **kwargs)
        sampled_prompt = render_memory_type_prompt(resource_text=resource + sample, **kwargs)
        prompts.append((prompt, len(sampled_prompt.split()) - len(prompt.split()),
                        len(sampled_prompt.encode("utf-8")) - len(prompt.encode("utf-8"))))
    loads = []
    for prompt, sample_words, sample_bytes in prompts:
        # Project words and bytes independently before applying the request estimator.
        projected_words = (sample_words * numerator + denominator - 1) // denominator
        projected_bytes = (sample_bytes * numerator + denominator - 1) // denominator
        loads.append(max(
            (len(prompt.split()) + projected_words) * 4 // 3,
            # LLMWrapper budgets the empty system text plus a newline before the prompt.
            ((len(prompt.encode("utf-8")) + 1 + projected_bytes) * 2 + 4) // 5,
        ))
    return max(loads)


class StructuredMemoryEntry(NamedTuple):
    memory_type: MemoryType
    content: str
    categories: list[str]
    source_role: str | None
    confidence: float | None
    source_message_ids: list[int]
    reflection_salience: float | None
    emotional_intensity: float | None = None
    entities: list[dict[str, str]] | None = None
    speaker_id: str | None = None
    speaker_label: str | None = None
    memory_date: str | None = None
    speaker_ref_invalid: bool = False


class SpeakerRosterEntry(NamedTuple):
    speaker_id: str
    speaker_label: str
    coarse_role: str




if TYPE_CHECKING:
    from memu.app.service import Context
    from memu.app.settings import MemorizeConfig, UserConfig
    from memu.blob.local_fs import LocalFS
    from memu.database.interfaces import Database


class MemorizeMixin:
    if TYPE_CHECKING:
        user_config: UserConfig
        memorize_config: MemorizeConfig
        fs: LocalFS
        _run_workflow: Callable[..., Awaitable[WorkflowState]]
        _get_context: Callable[[], Context]
        _get_database: Callable[[], Database]
        _select_chat_client: Callable[..., Any]
        _select_embedding_client: Callable[[Mapping[str, Any] | None], Any]
        search_dossiers: Callable[..., Awaitable[list[tuple[MemoryCategory, float]]]]
        _model_dump_without_embeddings: Callable[[BaseModel], dict[str, Any]]
        _extract_json_blob: Callable[[str], str]
        _escape_prompt_value: Callable[[str], str]
        user_model: type[BaseModel]

    @staticmethod
    def _normalize_reflection_salience(value: Any) -> float | None:
        return parsing._normalize_reflection_salience(value)

    def _memorize_input_budget(self, enforce_input_budget: bool = False) -> int | None:
        if not (enforce_input_budget or self.memorize_config.enforce_input_budget):
            return None
        model_input_budget(self, self.memorize_config.category_update_llm_profile)
        return model_input_budget(self, self.memorize_config.memory_extract_llm_profile)

    async def memorize(
        self,
        *,
        resource_url: str,
        modality: str,
        user: dict[str, Any] | None = None,
        raw_text: str | None = None,
        local_path: str | None = None,
        caption: str | None = None,
        source_timestamp: str | None = None,
        resume_image_filing: bool = False,
        soul_card: str | None = None,
        memory_retrieve_history: list[str] | None = None,
        memory_prior_context: list[str] | None = None,
    ) -> dict[str, Any]:
        """Memorize a single input unit.

        For `modality="conversation"`, this method treats the input as one
        segment and delegates to `memorize_segment()`. Server-selected
        persisted segments are passed to batch extraction whole.
        """
        self._validate_memorize_scope(user)
        ctx = self._get_context()
        store = self._get_database()
        user_scope = self.user_model(**user).model_dump() if user is not None else None

        conversation_id = self._resolve_conversation_id(user)
        normalized_soul_card = (soul_card or "").strip() or None
        supplied_caption = (caption or "").strip() or None
        if modality == "image" and supplied_caption is None:
            raise ValueError("image memorize requires a supplied caption")
        image_happened_at = None
        if modality == "image" and source_timestamp is not None:
            image_happened_at = parse_happened_at(source_timestamp)
            if image_happened_at is None:
                raise ValueError("image source_timestamp is invalid")
        if modality == "image":
            existing, linked, extracted = self._image_retry_state(
                store, user_scope or {}, resource_url, supplied_caption
            )
            if existing is not None and extracted:
                if resume_image_filing:
                    self._memorize_input_budget()
                    await self._resume_memorize_postprocessing(
                        where={**(user_scope or {}), "resource_id": existing.id},
                        user=user_scope or {}, phase="dedupe",
                        resource=existing, soul_card=normalized_soul_card,
                    )
                    _, linked, _ = self._image_retry_state(
                        store, user_scope or {}, resource_url, supplied_caption,
                    )
                return {
                    "resource": self._model_dump_without_embeddings(existing),
                    "items": [self._model_dump_without_embeddings(item) for item in linked.values()],
                    "categories": [],
                    "relations": [],
                    "pending_segment_ids": [],
                }
            if existing is None:
                self._memorize_input_budget()
                image_local_path = local_path
                if image_local_path is None:
                    image_local_path, _ = await self.fs.fetch(resource_url, modality)
                await self._create_resource_with_caption(
                    resource_url=resource_url,
                    modality=modality,
                    local_path=image_local_path,
                    caption=supplied_caption,
                    store=store,
                    user=user_scope,
                    conversation_id=conversation_id,
                )

        if modality == "conversation":
            segment_local_path = local_path or resource_url
            segment_raw_text = raw_text
            if segment_raw_text is None:
                segment_local_path, segment_raw_text = await self.fs.fetch(resource_url, modality)
            return await self.memorize_segment(
                resource_url=resource_url,
                modality=modality,
                segment={"text": segment_raw_text, "caption": None},
                user=user,
                raw_text=segment_raw_text,
                local_path=segment_local_path,
                soul_card=normalized_soul_card,
                memory_retrieve_history=memory_retrieve_history,
                memory_prior_context=memory_prior_context,
                conversation_id=conversation_id,
            )

        self._memorize_input_budget()
        state: WorkflowState = {
            "resource_url": resource_url,
            "modality": modality,
            "memory_types": self._resolve_memory_types(),
            "categories_prompt_str": "",
            "ctx": ctx,
            "store": store,
            "category_ids": list(ctx.category_ids),
            "user": user_scope,
            "conversation_id": conversation_id,
            "memory_retrieve_history": memory_retrieve_history,
            "memory_prior_context": memory_prior_context,
            "soul_card": normalized_soul_card,
            "supplied_caption": supplied_caption,
            "image_happened_at": image_happened_at,
        }
        if raw_text is not None:
            state["raw_text"] = raw_text
            state["local_path"] = local_path or resource_url

        result = await self._run_workflow("memorize", state)
        response = cast(dict[str, Any] | None, result.get("response"))
        if response is None:
            msg = "Memorize workflow failed to produce a response"
            raise RuntimeError(msg)
        return response

    async def memorize_segment(
        self,
        *,
        resource_url: str,
        modality: str,
        segment: Mapping[str, Any],
        user: dict[str, Any] | None = None,
        raw_text: str | None = None,
        local_path: str | None = None,
        soul_card: str | None = None,
        memory_retrieve_history: list[str] | None = None,
        memory_prior_context: list[str] | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        if modality == "conversation":
            batch_results = await self.memorize_segments_batch(
                modality=modality,
                segments=[
                    {
                        "resource_url": resource_url,
                        "raw_text": raw_text,
                        "local_path": local_path or resource_url,
                        "segment": dict(segment),
                    }
                ],
                user=user,
                soul_card=soul_card,
                memory_retrieve_history=memory_retrieve_history,
                memory_prior_context=memory_prior_context,
                conversation_id=conversation_id,
            )
            if not batch_results:
                return {
                    "items": [],
                    "categories": [],
                    "relations": [],
                    "pending_segment_ids": [],
                }
            return batch_results[0]

        self._validate_memorize_scope(user)
        ctx = self._get_context()
        store = self._get_database()
        user_scope = self.user_model(**user).model_dump() if user is not None else None

        state: WorkflowState = {
            "resource_url": resource_url,
            "modality": modality,
            "memory_types": self._resolve_memory_types(),
            "categories_prompt_str": "",
            "ctx": ctx,
            "store": store,
            "category_ids": list(ctx.category_ids),
            "user": user_scope,
            "conversation_id": conversation_id or self._resolve_conversation_id(user),
            "memory_retrieve_history": memory_retrieve_history,
            "memory_prior_context": memory_prior_context,
            "soul_card": (soul_card or "").strip() or None,
            "raw_text": raw_text,
            "local_path": local_path or resource_url,
            "episodes": [dict(segment)],
        }
        extract_context = {
            "workflow_name": "memorize_segment",
            "step_id": "extract_items",
            "step_config": {"chat_llm_profile": self.memorize_config.memory_extract_llm_profile},
        }
        categorize_context = {
            "workflow_name": "memorize_segment",
            "step_id": "categorize_items",
            "step_config": {"embed_llm_profile": "embedding"},
        }
        persist_context = {
            "workflow_name": "memorize_segment",
            "step_id": "persist_index",
            "step_config": {"chat_llm_profile": self.memorize_config.category_update_llm_profile},
        }
        state = await self._memorize_extract_items(state, extract_context)
        state = await self._memorize_categorize_items(state, categorize_context)
        state = await self._memorize_dedupe_merge(state, {"workflow_name": "memorize_segment", "step_id": "dedupe_merge"})
        state = await self._memorize_persist_and_index(state, persist_context)
        state = self._memorize_build_response(state, {"workflow_name": "memorize_segment", "step_id": "build_response"})
        response = cast(dict[str, Any] | None, state.get("response"))
        if response is None:
            msg = "Memorize segment failed to produce a response"
            raise RuntimeError(msg)
        return response

    async def memorize_segments_batch(
        self,
        *,
        modality: str,
        segments: Sequence[Mapping[str, Any]],
        user: dict[str, Any] | None = None,
        soul_card: str | None = None,
        memory_retrieve_history: list[str] | None = None,
        memory_prior_context: list[str] | None = None,
        conversation_id: str | None = None,
        on_extraction_progress: Callable[[int, int], None] | None = None,
        on_segment_saved: Callable[[Any, str, list[str]], None] | None = None,
        on_dedupe_complete: Callable[[Any, str], None] | None = None,
        enforce_input_budget: bool = False,
    ) -> list[dict[str, Any]]:
        self._validate_memorize_scope(user)
        if modality != "conversation":
            msg = f"memorize_segments_batch only supports modality='conversation', got {modality!r}"
            raise ValueError(msg)
        if not segments:
            return []

        active_segment_exists = any(
            isinstance(job.get("segment"), Mapping) and job["segment"].get("context_only") is not True
            for job in segments
        )
        enforce_input_budget = enforce_input_budget or self.memorize_config.enforce_input_budget
        input_budget = self._memorize_input_budget(enforce_input_budget) if active_segment_exists else None
        ctx = self._get_context()
        store = self._get_database()
        user_scope = self.user_model(**user).model_dump() if user is not None else None
        speaker_scope = dict(user) if isinstance(user, Mapping) else (user_scope or {})
        soul_name = str(speaker_scope.get("soul_id") or "").strip() or None
        dossier_embed_client = None
        router_categories = ""
        if active_segment_exists:
            dossier_embed_client = self._select_embedding_client(
                {"operation": "memorize", "step_id": "dossier_context"}
            )
            await self.ensure_dossier_anchors(user_scope or {}, embedding_client=dossier_embed_client)
            router_categories = "\n".join(
                f"- {category.name}: {category.description}"
                for category in self.list_active_dossiers(user_scope or {})
                if category.anchor_role is None
            )

        extract_client = self._select_chat_client(
            {"operation": "memorize", "step_id": "extract_items_batch", "enforce_input_budget": enforce_input_budget},
            profile=self.memorize_config.memory_extract_llm_profile,
        ) if active_segment_exists else None
        extract_model = str(getattr(extract_client, "chat_model", "") or "").strip() or None
        memory_types = self._resolve_memory_types()
        speaker_entities = store.entity_repo.list_all(where=user_scope or {})
        entity_types = _entity_type_suggestions(speaker_entities, user_scope)
        declared_entity_roster = self._list_declared_relationship_roster(entities=speaker_entities)
        entity_source_speaker_ids = speakers._build_entity_source_speaker_ids(speaker_entities)

        prepared: list[dict[str, Any]] = []
        for segment_number, segment_job in enumerate(segments, start=1):
            resource_url = str(segment_job.get("resource_url") or "").strip()
            if not resource_url:
                msg = f"batch segment {segment_number} missing resource_url"
                raise ValueError(msg)

            raw_text = segment_job.get("raw_text")
            segment_payload = segment_job.get("segment")
            if not isinstance(segment_payload, Mapping):
                msg = f"batch segment {segment_number} missing segment payload"
                raise ValueError(msg)

            text = segment_payload.get("text")
            caption = segment_payload.get("caption")
            _, message_indices = self._prepare_episode(
                modality=modality,
                text=text if isinstance(text, str) else None,
                message_indices=segment_payload.get("message_indices"),
            )

            message_happened_at_map = self._extract_message_happened_at_map(raw_text)
            conversation_messages = self._extract_conversation_messages(raw_text)
            messages_by_index = {idx: msg for idx, msg in conversation_messages}
            segment_messages_all: list[dict[str, Any]] = []
            for message_idx in message_indices:
                msg_payload = messages_by_index.get(message_idx)
                if msg_payload is None:
                    continue
                episode_msg = dict(msg_payload)
                episode_msg["_message_index"] = message_idx
                segment_messages_all.append(episode_msg)

            primary_messages = [
                msg
                for msg in segment_messages_all
                if msg.get("event_kind") != "image"
                and self._message_is_primary_for_memorize(msg)
            ]
            background_messages = [
                msg
                for msg in segment_messages_all
                if msg.get("event_kind") != "image"
                and not self._message_is_primary_for_memorize(msg)
            ]
            speaker_map, speaker_roster, display_map = self._segment_speakers(
                primary_messages, segment_messages_all, speaker_scope, entity_source_speaker_ids, declared_entity_roster,
            )
            context_only = segment_payload.get("context_only") is True
            primary_indices = [
                self._message_index_for_sort(msg)
                for msg in primary_messages
                if self._message_index_for_sort(msg) >= 0
            ]
            selected_indices = self._dedupe_message_indices(primary_indices or message_indices)
            selected_index_set = set(selected_indices)
            source_day_happened_at: dict[str, Any] = {}
            for message in primary_messages:
                if self._message_index_for_sort(message) not in selected_index_set:
                    continue
                happened_at = segment_helpers.grouped_chat_happened_at(message)
                if happened_at is not None:
                    source_day_happened_at.setdefault(happened_at.date().isoformat(), happened_at)
            source_days = sorted(source_day_happened_at)
            if not context_only and not source_days:
                msg = f"batch segment {segment_number} has no source date"
                raise ValueError(msg)

            preprocessor_rows_raw = segment_payload.get("segment_background_context_rows")
            preprocessor_rows: list[dict[str, Any]] = []
            if isinstance(preprocessor_rows_raw, list):
                for row in preprocessor_rows_raw:
                    if not isinstance(row, Mapping):
                        continue
                    summary = str(row.get("summary") or "")
                    if not summary.strip():
                        continue
                    preprocessor_rows.append(
                        {
                            **row,
                            "summary": summary,
                            "source_label": str(row.get("source_label") or "background"),
                        }
                    )

            if context_only:
                segment_background_context_rows = preprocessor_rows
                supporting_block = ""
                rendered_text = ""
            else:
                supporting_block, segment_background_context_rows = await self._render_episode_with_background_context(
                    background_messages=background_messages,
                    prior_rows=preprocessor_rows,
                    llm_client=self._with_llm_step(
                        extract_client,
                        operation="memorize",
                        step_id="background_extra_messages",
                    ),
                    soul_name=soul_name,
                )
                rendered_text = "\n\n".join(part for part in (
                    supporting_block,
                    segment_helpers._render_grouped_chat_messages(
                        primary_messages, soul_name=soul_name, speaker_map=display_map,
                    ),
                ) if part)
            segment_text = rendered_text or (str(text).strip() if isinstance(text, str) else "")
            episodes: list[dict[str, Any]] = []
            applicable_types: list[MemoryType] = memory_types
            if context_only:
                applicable_types = []
            elif segment_text:
                applicable_types, episodes = await self._route_segment(
                    segment_text,
                    memory_types,
                    llm_client=self._with_llm_step(
                        extract_client,
                        operation="memorize",
                        step_id="router",
                    ),
                    soul_card=(soul_card or "").strip() or None,
                    source_days=source_days,
                    categories_prompt_str=router_categories,
                    input_budget=input_budget,
                )
            else:
                msg = f"batch segment {segment_number} rendered empty conversation text"
                raise ValueError(msg)

            dossier_context = None
            if not context_only:
                if dossier_embed_client is None:
                    raise AssertionError("active memorize segment requires dossier embeddings")
                dossier_context = await self.select_memorize_dossier_context(
                    episodes,
                    user_scope or {},
                    narrative_self=(soul_card or "").strip() or None,
                    embedding_client=dossier_embed_client,
                )

            plan_message_happened_at_map = {
                message_idx: message_happened_at_map[message_idx]
                for message_idx in selected_indices
                if message_idx in message_happened_at_map
            }
            segment_id = str(segment_payload.get("segment_id") or "").strip() or None
            if not segment_id:
                conv_id = conversation_id or self._resolve_conversation_id(user)
                if conv_id and selected_indices:
                    segment_id = f"{conv_id}:{selected_indices[0]}-{selected_indices[-1]}"
                else:
                    segment_id = None

            prepared.append({
                "resource_url": resource_url,
                "local_path": str(segment_job.get("local_path") or resource_url),
                "segment_raw_text": raw_text,
                "text": segment_text,
                "caption": caption,
                "episodes": episodes,
                "message_indices": selected_indices,
                "message_happened_at_map": plan_message_happened_at_map,
                "source_day_happened_at": source_day_happened_at,
                "segment_messages": primary_messages,
                "segment_background_context_rows": segment_background_context_rows,
                "segment_background_context": supporting_block,
                "context_only": context_only,
                "speaker_map": speaker_map,
                "speaker_roster": speaker_roster,
                "applicable_types": applicable_types,
                "entries": [],
                "segment_id": segment_id,
                "extract_model": extract_model,
                "dossier_context": dossier_context,
            })

        extractable = [
            ep for ep in prepared
            if ep["applicable_types"] and isinstance(ep.get("text"), str) and str(ep.get("text") or "").strip()
        ]
        if extractable:
            target_per_memory_type = self._memory_type_target_items()
            extraction_jobs = [
                (ep, mtype)
                for ep in extractable
                for mtype in memory_types
                if mtype in set(ep["applicable_types"])
            ]
            for ep, mtype in extraction_jobs:
                segment_text = str(ep.get("text") or "").strip()
                episode_review = "\n\n".join(
                    f"Episode: {episode['title']}\nEpisode Summary:\n{episode['summary']}"
                    for episode in ep["episodes"]
                )
                extraction_text = (
                    f"{episode_review}\n\n{_EPISODE_REVIEW_EXTRACTION_GUIDANCE}\n\n"
                    f"---\n{segment_text}"
                )
                estimated_tokens = self._estimate_text_tokens(extraction_text)
                if estimated_tokens > 100000:
                    logger.warning(
                        "segment extraction prompt estimated at %d tokens (>100000)",
                        estimated_tokens,
                    )
                kwargs = {
                    "resource_text": extraction_text,
                    "memory_types": [mtype],
                    "categories_prompt_str": ep["dossier_context"]["categories_str"],
                    "dossier_context": ep["dossier_context"],
                    "speaker_roster": ep["speaker_roster"],
                    "entity_types": entity_types,
                    "target_items_by_type": {mtype: target_per_memory_type},
                    "input_budget": input_budget,
                    "user_id": str(speaker_scope.get("user_id") or "user"),
                    "soul_name": soul_name or "soul",
                }
                if input_budget is not None:
                    kwargs["prepared_prompts"] = self._prepare_entry_prompts(**kwargs)
                kwargs.update(
                    store=store, default_source_message_ids=ep["message_indices"],
                    source_days=tuple(ep["source_day_happened_at"]),
                    llm_client=self._with_llm_step(
                        extract_client,
                        operation="memorize",
                        step_id=f"extract_{mtype}",
                    ),
                )
                ep.setdefault("prepared_extractions", []).append(kwargs)

        responses: list[dict[str, Any]] = []
        extraction_total = sum(len(ep.get("prepared_extractions", [])) for ep in prepared)
        extraction_current = 0
        for ep in prepared:
            for kwargs in ep.get("prepared_extractions", []):
                ep["entries"].extend(await self._generate_entries_from_text(**kwargs))
                extraction_current += 1
                if on_extraction_progress:
                    on_extraction_progress(extraction_current, extraction_total)
            segment_entries = self._decorate_entries_with_plan_context(
                self._prune_extracted_entry_duplicates(
                    [self._attribute_memory(entry, ep["speaker_map"]) for entry in ep["entries"]],
                ),
                message_indices=ep["message_indices"],
            )
            plan = {
                "resource_url": ep["resource_url"],
                "text": ep["text"],
                "caption": ep["caption"],
                "episodes": ep["episodes"],
                "context_only": ep["context_only"],
                "message_indices": ep["message_indices"],
                "message_happened_at_map": ep["message_happened_at_map"],
                "source_day_happened_at": ep["source_day_happened_at"],
                "entries": segment_entries,
                "segment_id": ep["segment_id"],
                "memory_retrieve_history": memory_retrieve_history,
                "memory_prior_context": memory_prior_context,
                "segment_messages": ep["segment_messages"],
                "segment_raw_text": ep["segment_raw_text"],
                "segment_background_context": ep["segment_background_context"],
                "segment_background_context_rows": ep["segment_background_context_rows"],
                "extract_model": ep.get("extract_model"),
            }
            state: WorkflowState = {
                "resource_url": ep["resource_url"],
                "modality": modality,
                "local_path": ep["local_path"],
                "conversation_id": conversation_id or self._resolve_conversation_id(user),
                "ctx": ctx,
                "store": store,
                "category_ids": list(ctx.category_ids),
                "user": user_scope,
                "segment_plans": [plan],
                "compare_conversation": ep["text"],
                "soul_card": soul_card,
                "enforce_input_budget": enforce_input_budget,
                "on_segment_saved": on_segment_saved,
                "on_dedupe_complete": (
                    (lambda session, url=ep["resource_url"]: on_dedupe_complete(session, url))
                    if on_dedupe_complete is not None and not ep["context_only"] else None
                ),
            }
            categorize_context = {
                "workflow_name": "memorize_segments_batch",
                "step_id": "categorize_items",
                "step_config": {"embed_llm_profile": "embedding"},
            }
            persist_context = {
                "workflow_name": "memorize_segments_batch",
                "step_id": "persist_index",
                "step_config": {"chat_llm_profile": self.memorize_config.category_update_llm_profile},
            }
            state = await self._memorize_categorize_items(state, categorize_context)
            state = await self._memorize_dedupe_merge(
                state, {"workflow_name": "memorize_segments_batch", "step_id": "dedupe_merge"}
            )
            state = await self._memorize_persist_and_index(
                state, persist_context,
                **({"enforce_input_budget": True} if enforce_input_budget else {}),
            )
            state = self._memorize_build_response(
                state, {"workflow_name": "memorize_segments_batch", "step_id": "build_response"}
            )
            response = cast(dict[str, Any] | None, state.get("response"))
            if response is None:
                msg = "Memorize segment batch failed to produce a response"
                raise RuntimeError(msg)
            responses.append(response)

        return responses

    @staticmethod
    def _validate_memorize_scope(user: dict[str, Any] | None) -> None:
        # Fail loud at the engine boundary: a non-empty scope without soul_id
        # silently mixes memories across souls, which is the worst class of
        # isolation bug. The server always sends soul_id; tests must too.
        if isinstance(user, dict) and user and not str(user.get("soul_id") or "").strip():
            msg = "MemoryService.memorize: user scope is non-empty but 'soul_id' is missing/blank"
            raise ValueError(msg)

    @staticmethod
    def _resolve_conversation_id(user: dict[str, Any] | None) -> str | None:
        if not isinstance(user, dict):
            return None
        raw = user.get("conversation_id")
        if raw is None:
            return None
        candidate = str(raw).strip()
        return candidate or None

    def _build_memorize_workflow(self) -> list[WorkflowStep]:
        steps = [
            WorkflowStep(
                step_id="ingest_resource",
                role="ingest",
                handler=self._memorize_ingest_resource,
                requires={"resource_url", "modality"},
                produces={"local_path", "raw_text"},
                capabilities={"io"},
            ),
            WorkflowStep(
                step_id="split_episodes",
                role="preprocess",
                handler=self._memorize_split_episodes,
                requires={"local_path", "modality", "raw_text"},
                produces={"episodes"},
                capabilities={"llm"},
                config={"chat_llm_profile": self.memorize_config.preprocess_llm_profile},
            ),
            WorkflowStep(
                step_id="extract_items",
                role="extract",
                handler=self._memorize_extract_items,
                requires={
                    "episodes",
                    "memory_types",
                    "categories_prompt_str",
                    "modality",
                    "resource_url",
                },
                produces={"segment_plans"},
                capabilities={"llm"},
                config={"chat_llm_profile": self.memorize_config.memory_extract_llm_profile},
            ),
            WorkflowStep(
                step_id="categorize_items",
                role="categorize",
                handler=self._memorize_categorize_items,
                requires={"segment_plans", "store", "local_path", "modality", "user"},
                produces={"resources", "items", "relations", "homeless_item_count"},
                capabilities={"db", "vector"},
                config={"embed_llm_profile": "embedding"},
            ),
            WorkflowStep(
                step_id="dedupe_merge",
                role="dedupe_merge",
                handler=self._memorize_dedupe_merge,
                requires={"items", "relations", "store", "user"},
                produces={"items", "relations"},
                capabilities={"db"},
            ),
            WorkflowStep(
                step_id="persist_index",
                role="persist",
                handler=self._memorize_persist_and_index,
                requires={"items", "relations", "category_ids", "store", "user"},
                produces={"relations", "category_ids"},
                capabilities={"db", "llm"},
                config={"chat_llm_profile": self.memorize_config.category_update_llm_profile},
            ),
            WorkflowStep(
                step_id="build_response",
                role="emit",
                handler=self._memorize_build_response,
                requires={"resources", "items", "relations", "ctx", "store", "category_ids"},
                produces={"response"},
                capabilities=set(),
            ),
        ]
        return steps

    @staticmethod
    def _list_memorize_initial_keys() -> set[str]:
        return {
            "resource_url",
            "modality",
            "memory_types",
            "categories_prompt_str",
            "ctx",
            "store",
            "category_ids",
            "user",
        }

    async def _memorize_ingest_resource(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        if state.get("raw_text") is not None and state.get("local_path") is not None:
            return state

        local_path, raw_text = await self.fs.fetch(state["resource_url"], state["modality"])
        state.update({"local_path": local_path, "raw_text": raw_text})
        return state

    async def _memorize_split_episodes(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        supplied_caption = state.get("supplied_caption")
        if supplied_caption:
            state["episodes"] = [{"text": supplied_caption, "caption": supplied_caption}]
            return state
        llm_client = self._select_chat_client(step_context)
        preprocessed = await self._split_into_episodes(
            local_path=state["local_path"],
            text=state.get("raw_text"),
            modality=state["modality"],
            llm_client=llm_client,
        )
        if not preprocessed:
            preprocessed = [{"text": state.get("raw_text"), "caption": None}]
        state["episodes"] = preprocessed
        return state

    async def _memorize_extract_items(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        input_budget = self._memorize_input_budget()
        llm_client = self._select_chat_client(step_context)
        extract_model = str(getattr(llm_client, "chat_model", "") or "").strip() or None
        episodes = state.get("episodes", [])
        segment_plans: list[dict[str, Any]] = []
        message_happened_at_map = self._extract_message_happened_at_map(state.get("raw_text"))
        conversation_messages = self._extract_conversation_messages(state.get("raw_text"))
        messages_by_index = {idx: msg for idx, msg in conversation_messages}
        speaker_entities = state["store"].entity_repo.list_all(where=state.get("user") or {})
        declared_entity_roster = self._list_declared_relationship_roster(entities=speaker_entities)
        entity_source_speaker_ids = speakers._build_entity_source_speaker_ids(speaker_entities)
        if not episodes:
            state["segment_plans"] = []
            return state
        if len(episodes) > 1:
            msg = f"extract_items expects one episode per call, got {len(episodes)}"
            raise ValueError(msg)
        dossier_embed_client = self._select_embedding_client(
            {"operation": "memorize", "step_id": "dossier_context"}
        )
        scope = state.get("user") or {}
        anchors = await self.ensure_dossier_anchors(scope, embedding_client=dossier_embed_client)
        active = self.list_active_dossiers(scope)
        state["categories_prompt_str"] = "\n".join(
            f"- {category.name}: {category.description}" for category in active if category.anchor_role is None
        )
        state["dossier_context"] = {
            "categories_str": state["categories_prompt_str"],
            "dossier_index": self.build_dossier_index(scope),
            "narrative_self": str(state.get("soul_card") or "").strip() or None,
            "anchor_dossiers": [anchors[role] for role in ("soul", "user")],
            "relevant_dossiers": [],
        }
        prep = episodes[0] if episodes else {}
        text = prep.get("text")
        caption = prep.get("caption")
        _, message_indices = self._prepare_episode(
            modality=state["modality"],
            text=text if isinstance(text, str) else None,
            message_indices=prep.get("message_indices"),
        )
        applicable_types = state["memory_types"]

        segment_messages: list[dict[str, Any]] = []
        for message_idx in message_indices:
            msg = messages_by_index.get(message_idx)
            if msg is None:
                continue
            episode_msg = dict(msg)
            episode_msg["_message_index"] = message_idx
            segment_messages.append(episode_msg)
        speaker_map = self._build_speaker_map(
            segment_messages,
            state.get("user"),
            entity_source_speaker_ids,
        )
        speaker_roster = self._build_speaker_roster_for_segment(
            speaker_map=speaker_map,
            declared_entities=declared_entity_roster,
            segment_text=("\n".join(str(message.get("content") or "") for message in segment_messages)
                          if state["modality"] == "conversation" and segment_messages else text),
        )
        if state["modality"] == "conversation" and segment_messages:
            display_map = speaker_map if speaker_roster or any(not sid for sid, _ in speaker_map.values()) else None
            text = segment_helpers._render_grouped_chat_messages(
                segment_messages, soul_name=str(scope.get("soul_id") or "").strip() or None,
                speaker_map=display_map,
            )

        image_happened_at = state.get("image_happened_at")
        image_day = image_happened_at.date().isoformat() if image_happened_at is not None else None
        if image_day:
            text = f"--- {image_day} ---\n{text}"
        structured_entries = await self._generate_structured_entries(
            modality=state["modality"],
            store=state["store"],
            memory_types=applicable_types,
            text=text,
            categories_prompt_str=state["categories_prompt_str"],
            dossier_context=state.get("dossier_context"),
            speaker_roster=speaker_roster,
            entity_types=_entity_type_suggestions(speaker_entities, scope),
            source_days=(image_day,) if image_day else tuple(
                dict.fromkeys(
                    happened_at.date().isoformat()
                    for message_idx in message_indices
                    if (happened_at := message_happened_at_map.get(message_idx)) is not None
                )
            ),
            llm_client=llm_client,
            user_id=str(scope.get("user_id") or "user"),
            soul_name=str(scope.get("soul_id") or "soul"),
            input_budget=input_budget,
        )
        structured_entries = self._decorate_entries_with_plan_context(
            structured_entries,
            message_indices=message_indices,
        )
        structured_entries = self._prune_extracted_entry_duplicates(
            [self._attribute_memory(entry, speaker_map) for entry in structured_entries],
        )
        plan_message_happened_at_map = {
            message_idx: message_happened_at_map[message_idx]
            for message_idx in message_indices
            if message_idx in message_happened_at_map
        }
        source_day_happened_at: dict[str, Any] = (
            {image_day: image_happened_at} if image_day else {}
        )
        for happened_at in plan_message_happened_at_map.values():
            source_day_happened_at.setdefault(happened_at.date().isoformat(), happened_at)

        segment_id = str(prep.get("segment_id") or "").strip() or None
        if not segment_id:
            conv_id = state.get("conversation_id")
            if conv_id and message_indices:
                segment_id = f"{conv_id}:{message_indices[0]}-{message_indices[-1]}"
            else:
                segment_id = None
        plan: dict[str, Any] = {
            "resource_url": state["resource_url"],
            "text": text,
            "caption": caption,
            "message_indices": message_indices,
            "message_happened_at_map": plan_message_happened_at_map,
            "source_day_happened_at": source_day_happened_at,
            "entries": structured_entries,
            "segment_id": segment_id,
            "memory_retrieve_history": state.get("memory_retrieve_history"),
            "memory_prior_context": state.get("memory_prior_context"),
            "segment_messages": segment_messages,
            "extract_model": extract_model,
        }
        segment_plans.append(plan)

        state["compare_conversation"] = caption if state["modality"] == "image" else text
        state["segment_plans"] = segment_plans
        return state

    def _segment_speakers(
        self, primary: Sequence[Mapping[str, Any]], messages: Sequence[Mapping[str, Any]],
        scope: Mapping[str, Any], source_ids: Mapping[str, str], declared: Sequence[SpeakerRosterEntry],
    ) -> tuple[dict[int, tuple[str, str]], list[SpeakerRosterEntry] | None, dict[int, tuple[str, str]] | None]:
        speaker_map = self._build_speaker_map(primary or messages, scope, source_ids)
        roster = self._build_speaker_roster_for_segment(
            speaker_map=speaker_map, declared_entities=declared,
            segment_text="\n".join(str(message.get("content") or "") for message in primary),
        )
        display = speaker_map if roster or any(not sid for sid, _ in speaker_map.values()) else None
        return speaker_map, roster, display

    async def _memorize_dedupe_merge(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        if not state.get("items") and not state.get("on_dedupe_complete"):
            return state
        state["user_name"] = self.user_config.user_name
        return cast(
            WorkflowState,
            await dedupe._memorize_dedupe_merge(
                cast(dict[str, Any], state),
                step_context,
                select_chat_client=self._select_chat_client,
                profile=self.memorize_config.memory_extract_llm_profile,
                input_budget=self._memorize_input_budget(state.get("enforce_input_budget", False)),
            ),
        )

    @staticmethod
    def _image_retry_state(
        store: Any,
        user_scope: dict[str, Any],
        resource_url: str,
        caption: str | None,
    ) -> tuple[Resource | None, dict[str, MemoryItem], bool]:
        existing = next(
            (
                resource
                for resource in store.resource_repo.list_resources(user_scope).values()
                if resource.url == resource_url and resource.modality == "image"
            ),
            None,
        )
        if existing is None:
            return None, {}, False
        if str(existing.caption or "").strip() != str(caption or "").strip():
            raise ValueError("Completed Resource caption conflicts with retry")
        linked = store.memory_item_repo.list_items(
            {**user_scope, "resource_id": existing.id},
            include_embeddings=False,
        )
        extracted = bool(linked) or bool(store.memory_item_repo.list_items(
            {**user_scope, "resource_id": existing.id},
            include_embeddings=False, include_merged=True, include_superseded=True,
        ))
        return existing, linked, extracted

    async def _prepare_plan(
        self,
        plan: dict[str, Any],
        *,
        modality: str,
        local_path: str | None,
        store: Any,
        embed_client: Any,
        user_scope: dict[str, Any],
        conversation_id: str | None,
    ) -> dict[str, Any]:
        if plan.get("context_only"):
            return {}

        source_day_happened_at = plan.get("source_day_happened_at")
        raw_episodes = plan.get("episodes") or []
        if raw_episodes:
            if not isinstance(source_day_happened_at, Mapping):
                raise ValueError("episode plan missing source day map")
            for row in raw_episodes:
                if persistence._resolve_entry_happened_at(row["day"], source_day_happened_at) is None:
                    raise ValueError("episode plan missing a dated source")

        existing_resource: Resource | None = None
        linked: dict[str, MemoryItem] = {}
        extracted = False
        if modality == "image":
            existing_resource, linked, extracted = self._image_retry_state(
                store, user_scope, str(plan["resource_url"]), plan.get("caption"),
            )
        prepared: dict[str, Any] = {"existing_resource": existing_resource, "linked": linked, "extracted": extracted}
        if existing_resource is not None and extracted:
            return prepared

        episode_local_path = local_path or str(plan["resource_url"])
        if (
            modality in {"conversation", "text", "document"}
            and not plan.get("segment_messages")
            and isinstance(plan.get("text"), str)
            and plan["text"].strip()
        ):
            episode_local_path = str(pathlib.Path(self.fs.base) / f"{pathlib.Path(plan['resource_url']).stem}.txt")
        if existing_resource is None:
            prepared["resource_kwargs"] = await persistence._prepare_resource_with_caption(
                resource_url=plan["resource_url"],
                modality=modality,
                local_path=episode_local_path,
                caption=plan.get("caption"),
                embed_client=embed_client,
                select_embedding_client=self._select_embedding_client,
                user=user_scope,
                segment_id=str(plan.get("segment_id") or "").strip() or None,
                conversation_id=conversation_id,
                memory_retrieve_history=plan.get("memory_retrieve_history"),
                memory_prior_context=plan.get("memory_prior_context"),
            )
        episode_texts = [f"{str(row['title']).strip()}: {str(row['item']).strip()}" for row in raw_episodes]
        prepared["episode_texts"] = episode_texts
        prepared["episode_embeddings"] = await embed_client.embed(episode_texts) if episode_texts else []
        prepared["items"] = await persistence._prepare_memory_items(
            structured_entries=plan.get("entries") or [],
            embed_client=embed_client,
            enable_confidence_normalization=self.memorize_config.enable_confidence_normalization,
            normalize_confidence=self._normalize_confidence,
        )
        return prepared

    def _process_plan(
        self,
        plan: dict[str, Any],
        *,
        modality: str,
        store: Any,
        prepared: dict[str, Any],
        user_scope: dict[str, Any],
        conversation_id: str | None,
        items: list[MemoryItem],
        relations: list[CategoryItem],
        candidate_work: list[Any] | None = None,
        pending_segment_ids: list[str],
        session: Any,
    ) -> tuple[list[Resource], int]:
        if plan.get("context_only"):
            return [], 0

        segment_messages = plan.get("segment_messages") or []
        if (
            modality in {"conversation", "text", "document"}
            and not segment_messages
            and isinstance(plan.get("text"), str)
            and plan["text"].strip()
        ):
            episode_file = pathlib.Path(prepared["resource_kwargs"]["local_path"])
            episode_file.parent.mkdir(parents=True, exist_ok=True)
            episode_file.write_text(plan["text"], encoding="utf-8")

        segment_id = str(plan.get("segment_id") or "").strip() or None
        source_day_happened_at = plan.get("source_day_happened_at")
        raw_episodes = plan.get("episodes") or []
        item_proposals: list[tuple[MemoryItem, Sequence[str]]] = []
        existing_resource = prepared["existing_resource"]
        linked = prepared["linked"]
        if existing_resource is not None and prepared["extracted"]:
            items.extend(linked.values())
            return [existing_resource], 0

        res = existing_resource
        if res is None:
            if modality == "conversation" and "segment_raw_text" in plan:
                source_file = pathlib.Path(prepared["resource_kwargs"]["local_path"])
                if source_file.is_file():
                    stored = json.loads(source_file.read_text(encoding="utf-8"))
                    stored_rows = stored.get("content") if isinstance(stored, dict) else stored
                    if isinstance(stored_rows, list):
                        accepted = json.loads(plan["segment_raw_text"])
                        accepted_rows = accepted.get("content") if isinstance(accepted, dict) else accepted
                        if (not isinstance(accepted_rows, list)
                                or any(not isinstance(row, dict) for row in accepted_rows)
                                or len(accepted_rows) != len(stored_rows)):
                            raise ValueError("Saved conversation requires its complete accepted message rows")
                        source_file.write_text(json.dumps({
                            "content": accepted_rows,
                            "segment_background_context": plan["segment_background_context"],
                            "segment_background_conversation_ids": list(dict.fromkeys(
                                str(row.get("source_conversation_id") or row.get("conversation_id") or "")
                                for row in plan["segment_background_context_rows"]
                            )),
                        }, ensure_ascii=False), encoding="utf-8")
            res = store.resource_repo.create_resource(**prepared["resource_kwargs"], session=session)

        if raw_episodes:
            episode_texts = prepared["episode_texts"]
            episode_embeddings = prepared["episode_embeddings"]
            for row, full_item, episode_embedding in zip(raw_episodes, episode_texts, episode_embeddings, strict=True):
                title = str(row["title"]).strip()
                episode_summary = str(row["summary"]).strip()
                episode_categories = list(row["categories"])
                happened_at_value = persistence._resolve_entry_happened_at(row["day"], source_day_happened_at)
                extra_payload: dict[str, Any] = {
                    "episode_item_title": title,
                    "episode_summary": episode_summary,
                }
                if segment_id:
                    extra_payload["segment_id"] = segment_id
                if episode_categories:
                    extra_payload["episode_categories"] = episode_categories
                summary_item = store.memory_item_repo.create_item(
                    resource_id=res.id,
                    memory_type="episode",
                    source_role="environment",
                    summary=full_item,
                    embedding=episode_embedding,
                    user_data=dict(user_scope or {}),
                    conversation_id=conversation_id,
                    segment_id=segment_id,
                    source_message_ids=list(plan.get("message_indices") or []),
                    happened_at=happened_at_value,
                    extra=extra_payload,
                    session=session,
                )
                items.append(summary_item)
                item_proposals.append((summary_item, episode_categories))

        entries, item_embeddings = prepared["items"]
        if segment_id:
            pending_segment_ids.append(segment_id)
        if not entries:
            filed_relations, candidates = self.file_category_proposals(
                store=store,
                item_proposals=item_proposals,
                where=user_scope,
                session=session,
            )
            relations.extend(filed_relations)
            if candidate_work is not None:
                candidate_work.extend(candidates)
            return [res], 0

        mem_items, homeless_delta = persistence._persist_memory_items(
            resource_id=res.id,
            structured_entries=entries,
            store=store,
            item_embeddings=item_embeddings,
            user=user_scope,
            conversation_id=conversation_id,
            segment_id=segment_id,
            extract_model=str(plan.get("extract_model") or "").strip() or None,
            source_day_happened_at=source_day_happened_at,
            session=session,
        )
        items.extend(mem_items)
        item_proposals.extend(
            (item, entry.categories)
            for item, entry in zip(mem_items, entries, strict=True)
        )
        filed_relations, candidates = self.file_category_proposals(
            store=store,
            item_proposals=item_proposals,
            where=user_scope,
            session=session,
        )
        relations.extend(filed_relations)
        if candidate_work is not None:
            candidate_work.extend(candidates)
        return [res], homeless_delta

    async def _memorize_categorize_items(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        embed_client = self._select_embedding_client(step_context)
        store = state["store"]
        modality = state["modality"]
        local_path = state["local_path"]
        resources: list[Resource] = []
        items: list[MemoryItem] = []
        relations: list[CategoryItem] = []
        candidate_work: list[Any] = []
        pending_segment_ids: list[str] = []
        user_scope = state.get("user", {})
        homeless_item_count = 0

        common = dict(
            modality=modality,
            store=store,
            user_scope=user_scope,
            conversation_id=state.get("conversation_id"),
            items=items,
            relations=relations,
            candidate_work=candidate_work,
            pending_segment_ids=pending_segment_ids,
        )

        prepared_plans = [
            await self._prepare_plan(
                plan, modality=modality, local_path=local_path, store=store,
                embed_client=embed_client, user_scope=user_scope,
                conversation_id=state.get("conversation_id"),
            )
            for plan in state.get("segment_plans", [])
        ]
        with store._sessions.session() as session:
            try:
                for plan, prepared in zip(state.get("segment_plans", []), prepared_plans, strict=True):
                    plan_resources, delta = self._process_plan(plan, prepared=prepared, session=session, **common)
                    resources.extend(plan_resources)
                    homeless_item_count += delta
                on_saved = state.get("on_segment_saved")
                if on_saved is not None and resources:
                    on_saved(session, state["segment_plans"][0]["resource_url"], pending_segment_ids)
                session.commit()
            except Exception:
                session.rollback()
                raise

        state.update({
            "resources": resources,
            "items": items,
            "relations": relations,
            "homeless_item_count": homeless_item_count,
            "active_candidate_work_committed": bool(candidate_work),
            "category_ids": list(dict.fromkeys(relation.category_id for relation in relations)),
            "pending_segment_ids": list(dict.fromkeys(x for x in pending_segment_ids if x)),
        })
        return state

    async def _memorize_persist_and_index(
        self, state: WorkflowState, step_context: Any, *, enforce_input_budget: bool = False,
    ) -> WorkflowState:
        if not state.get("items") and not state.get("active_candidate_work_committed"):
            return state
        enforce_input_budget = enforce_input_budget or self.memorize_config.enforce_input_budget
        self._memorize_input_budget(enforce_input_budget)
        store = state["store"]
        scope = state.get("user") or {}
        cluster_size = int(getattr(self.memorize_config, "dynamic_category_cluster_size", 10) or 10)
        bundles = await self.prepare_dynamic_category_review(
            store=store,
            where=scope,
            cluster_size=cluster_size,
        )
        category_ids = set(state.get("category_ids") or [])
        while bundles:
            bundle = bundles.pop(0)
            decision = await self.generate_dynamic_category_review(
                bundle,
                **({"input_budget": model_input_budget(self, self.memorize_config.category_update_llm_profile)}
                   if enforce_input_budget else {}),
            )
            proposed_embedding = None
            if decision.get("action") == "create":
                embed_client = self._select_embedding_client(
                    {"operation": "dossier", "step_id": "dynamic_review_create"}
                )
                [proposed_embedding] = await embed_client.embed(
                    [category_identity_text(decision["name"], decision["description"])]
                )
            session_cm = self._sqlite_write_session(store)
            if session_cm is None:
                raise RuntimeError("Dynamic dossier review requires a caller-owned write session")
            with session_cm as session:
                result = self.apply_dynamic_category_review(
                    store=store,
                    where=scope,
                    bundle=bundle,
                    decision=decision,
                    session=session,
                    proposed_embedding=proposed_embedding,
                )
                session.commit()
            target = result.get("target_dossier")
            if target is not None and result["status"] in {"created", "existing"}:
                category_ids.add(target.id)
            state.setdefault("relations", []).extend(result.get("relations") or [])
            if result["status"] == "created" and bundles:
                bundles = await self.prepare_dynamic_category_review(
                    store=store, where=scope, cluster_size=cluster_size,
                )
        state["category_ids"] = sorted(category_ids)
        return state

    async def resume_memorize_segment(
        self, *, segment_id: str, phase: str, user: Mapping[str, Any],
        on_dedupe_complete: Callable[[Any], None], enforce_input_budget: bool = False,
        soul_card: str | None = None,
    ) -> None:
        if phase not in {"dedupe", "review"}:
            raise ValueError(f"Unknown Memorize recovery phase: {phase}")
        self._validate_memorize_scope(dict(user))
        self._memorize_input_budget(enforce_input_budget)
        store = self._get_database()
        where = {**user, "segment_id": segment_id}
        resources = store.resource_repo.list_resources(where)
        if len(resources) != 1:
            raise RuntimeError(f"Memorize recovery requires exactly one scoped Resource for segment {segment_id}")
        await self._resume_memorize_postprocessing(
            where=where, user=user, phase=phase, on_dedupe_complete=on_dedupe_complete,
            enforce_input_budget=enforce_input_budget, resource=next(iter(resources.values())), soul_card=soul_card,
        )

    async def _resume_memorize_postprocessing(
        self, *, where: Mapping[str, Any], user: Mapping[str, Any], phase: str,
        on_dedupe_complete: Callable[[Any], None] | None = None,
        resource: Resource, soul_card: str | None = None,
        enforce_input_budget: bool = False,
    ) -> None:
        store = self._get_database()
        items = store.memory_item_repo.list_items(
            where, include_merged=True, include_superseded=True,
        )
        conversation = resource.caption
        if phase == "dedupe" and items and resource.modality == "conversation":
            saved = json.loads(pathlib.Path(resource.local_path).read_text(encoding="utf-8"))
            messages = [dict(row, _message_index=i) for i, row in enumerate(saved["content"])]
            primary = [row for row in messages if row.get("event_kind") != "image"
                       and self._message_is_primary_for_memorize(row)]
            entities = store.entity_repo.list_all(where=user)
            _, _, display = self._segment_speakers(
                primary, messages, user, speakers._build_entity_source_speaker_ids(entities),
                self._list_declared_relationship_roster(entities=entities),
            )
            conversation = "\n\n".join(part for part in (
                saved["segment_background_context"],
                segment_helpers._render_grouped_chat_messages(primary, soul_name=user["soul_id"], speaker_map=display),
            ) if part)
        state: WorkflowState = {
            "store": store, "user": dict(user),
            "compare_conversation": conversation, "soul_card": soul_card,
            "enforce_input_budget": enforce_input_budget,
            "items": sorted(items.values(), key=lambda item: item.memory_ref),
            "relations": [], "category_ids": [], "active_candidate_work_committed": True,
            "on_dedupe_complete": on_dedupe_complete,
        }
        if phase == "dedupe":
            state = await self._memorize_dedupe_merge(state, {"step_id": "dedupe_merge"})
        await self._memorize_persist_and_index(
            state, {"step_id": "persist_index"}, enforce_input_budget=enforce_input_budget,
        )

    def _memorize_build_response(self, state: WorkflowState, step_context: Any) -> WorkflowState:
        store = state["store"]
        resources = [self._model_dump_without_embeddings(r) for r in state.get("resources", [])]
        active_items = [item for item in state.get("items", []) if not dedupe._is_merged_item(item)]
        active_item_ids = {getattr(item, "id", None) for item in active_items}
        items = [self._model_dump_without_embeddings(item) for item in active_items]
        relations = [
            rel.model_dump() for rel in state.get("relations", []) if getattr(rel, "item_id", None) in active_item_ids
        ]
        category_ids = state.get("category_ids") or []
        category_pool = store.memory_category_repo.list_categories(state.get("user") or {})
        categories = [
            self._model_dump_without_embeddings(category_pool[c])
            for c in category_ids
            if c in category_pool
        ]

        if len(resources) == 1:
            response = {
                "resource": resources[0],
                "items": items,
                "categories": categories,
                "relations": relations,
                "pending_segment_ids": state.get("pending_segment_ids", []),
            }
        else:
            response = {
                "resources": resources,
                "items": items,
                "categories": categories,
                "relations": relations,
                "pending_segment_ids": state.get("pending_segment_ids", []),
            }
        state["response"] = response
        return state

    async def _create_resource_with_caption(
        self,
        *,
        resource_url: str,
        modality: str,
        local_path: str,
        caption: str | None,
        store: Database,
        user: Mapping[str, Any] | None = None,
        conversation_id: str | None = None,
    ) -> Resource:
        return cast(
            Resource,
            await persistence._create_resource_with_caption(
                resource_url=resource_url,
                modality=modality,
                local_path=local_path,
                caption=caption,
                store=store,
                embed_client=None,
                select_embedding_client=self._select_embedding_client,
                user=user,
                segment_id=None,
                conversation_id=conversation_id,
                memory_retrieve_history=None,
                memory_prior_context=None,
            ),
        )

    @staticmethod
    def _sqlite_write_session(store: Database) -> Any | None:
        return persistence._sqlite_write_session(store)

    def _resolve_memory_types(self) -> list[MemoryType]:
        configured_types = self.memorize_config.memory_types or DEFAULT_MEMORY_TYPES
        return [cast(MemoryType, mtype) for mtype in configured_types]

    @staticmethod
    def _resolve_custom_prompt(prompt: str | CustomPrompt, templates: Mapping[str, str]) -> str:
        if isinstance(prompt, str):
            return prompt
        valid_blocks = [
            (block.ordinal, name, block.prompt or templates.get(name))
            for name, block in prompt.items()
            if (block.ordinal >= 0 and (block.prompt or templates.get(name)))
        ]
        if not valid_blocks:
            return ""
        sorted_blocks = sorted(valid_blocks)
        return "\n\n".join(block for (_, _, block) in sorted_blocks if block is not None)

    async def _generate_structured_entries(
        self,
        *,
        modality: str,
        store: Database,
        memory_types: list[MemoryType],
        text: str | None,
        categories_prompt_str: str,
        dossier_context: Mapping[str, Any] | None = None,
        speaker_roster: Sequence[SpeakerRosterEntry] | None = None,
        entity_types: Sequence[str] = (),
        source_days: Sequence[str] | None = None,
        llm_client: Any | None = None,
        user_id: str = "user",
        soul_name: str = "soul",
        input_budget: int | None = None,
    ) -> list[StructuredMemoryEntry]:
        if not memory_types or not text:
            return []
        client = llm_client or self._select_chat_client(None)
        entries = await self._generate_entries_from_text(
            resource_text=text,
            store=store,
            memory_types=memory_types,
            categories_prompt_str=categories_prompt_str,
            dossier_context=dossier_context,
            speaker_roster=speaker_roster,
            entity_types=entity_types,
            source_days=source_days,
            default_source_message_ids=self._extract_message_indices(text)
            if modality == "conversation"
            else None,
            llm_client=client,
            user_id=user_id, soul_name=soul_name,
            input_budget=input_budget,
        )
        if modality == "image" and source_days and any(entry.memory_date not in source_days for entry in entries):
            raise ValueError("image memory day must match a source day")
        return entries

    async def _route_segment(
        self,
        segment_text: str,
        memory_types: list[MemoryType],
        *,
        source_days: Sequence[str],
        categories_prompt_str: str = "",
        llm_client: Any | None = None,
        soul_card: str | None = None,
        input_budget: int | None = None,
    ) -> tuple[list[MemoryType], list[dict[str, Any]]]:
        if not source_days:
            raise ValueError("router requires at least one source day")
        client = llm_client or self._select_chat_client(None)
        prompt = render_router_prompt(
            segment_text, memory_types, router_episode_guidance(self._estimate_text_tokens(segment_text)),
            categories_prompt_str, soul_card,
        )
        if input_budget is not None and estimate_prompt_tokens(prompt) > input_budget:
            raise ValueError(f"Memorize router prompt exceeds model input budget ({input_budget} tokens)")
        def _parse_router_raw(r: str) -> tuple[list[MemoryType], list[dict[str, Any]]]:
            if isinstance(r, str):
                r = re.sub(r"^\s*```(?:json)?\s*", "", r, count=1, flags=re.IGNORECASE)
                r = re.sub(r"\s*```\s*$", "", r, count=1)
            try:
                payload = json.loads(r)
            except (json.JSONDecodeError, TypeError):
                payload = json.loads(self._extract_json_blob(r))
            if not isinstance(payload, dict):
                raise ValueError("router payload must be an object")

            excluded_types = payload.get("excluded_types", [])
            if not isinstance(excluded_types, list) or any(not isinstance(value, str) for value in excluded_types):
                raise ValueError("router excluded_types must be a string list")
            configured = set(memory_types)
            excluded = {value for value in excluded_types if value in configured}
            if configured and excluded == configured:
                logger.warning("Router excluded every configured memory type; extracting all types")
                excluded.clear()
            routed_types = [memory_type for memory_type in memory_types if memory_type not in excluded]

            raw_episodes = payload.get("episodes")
            if not isinstance(raw_episodes, list) or not raw_episodes:
                raise ValueError("router episodes must be a non-empty list")
            episodes: list[dict[str, Any]] = []
            for row in raw_episodes:
                if not isinstance(row, Mapping):
                    raise ValueError("router episode must be an object")
                title = row.get("title")
                summary = row.get("episode_summary")
                item = row.get("episode_item")
                if not isinstance(title, str) or not title.strip():
                    raise ValueError("router episode title must be non-blank")
                if not isinstance(summary, str) or not summary.strip():
                    raise ValueError("router episode_summary must be non-blank")
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("router episode_item must be a non-blank string")
                normalized_summary = summary.strip()
                normalized_item = item.strip()
                raw_categories = row.get("categories")
                if not isinstance(raw_categories, list) or not raw_categories:
                    raise ValueError("router categories must be a non-empty string list")
                distinct_categories: dict[str, str] = {}
                for category in raw_categories:
                    normalized = normalize_category_name(category)
                    if normalized:
                        distinct_categories.setdefault(normalized, category.strip())
                    if len(distinct_categories) == 3:
                        break
                episode_categories = list(distinct_categories.values())
                if not episode_categories:
                    raise ValueError("router categories must contain a non-blank string")
                day = persistence.experience_day(row.get("day"), source_days)
                episodes.append(
                    {
                        "title": title.strip(),
                        "summary": normalized_summary,
                        "item": normalized_item,
                        "categories": episode_categories,
                        "day": day.isoformat(),
                    }
                )
            return routed_types, episodes

        raw = await client.chat(prompt)
        try:
            return _parse_router_raw(raw)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._dump_unparseable_reply(raw, "router", attempt=1)
            raise ValueError(f"Router reply invalid: {exc}") from exc

    def _dump_unparseable_reply(self, reply: str, memory_type: str, attempt: int) -> None:
        import datetime
        try:
            dump_dir = pathlib.Path(self.fs.base) / "extraction_dumps"
            dump_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
            dump_path = dump_dir / f"{ts}_{memory_type}_attempt{attempt}.txt"
            dump_path.write_text(reply, encoding="utf-8")
            logger.error("Unparseable LLM reply dumped to %s", dump_path)
        except (OSError, TypeError, ValueError) as exc:
            logger.error("Failed to dump unparseable extraction reply: %s", exc)

    def _prepare_entry_prompts(
        self,
        *,
        resource_text: str,
        memory_types: list[MemoryType],
        categories_prompt_str: str,
        dossier_context: Mapping[str, Any] | None = None,
        speaker_roster: Sequence[SpeakerRosterEntry] | None = None,
        entity_types: Sequence[str] = (),
        target_items_by_type: Mapping[str, str] | None = None,
        input_budget: int | None = None,
        user_id: str = "user",
        soul_name: str = "soul",
    ) -> list[tuple[MemoryType, str]]:
        soul_context_str = self._format_soul_context_for_prompt(dossier_context)
        typed_prompts = [
            (mtype, self._build_memory_type_prompt(
                memory_type=mtype,
                resource_text=resource_text,
                categories_str=categories_prompt_str,
                soul_context_str=soul_context_str,
                speaker_roster=speaker_roster,
                entity_types=entity_types,
                target_items=(target_items_by_type or {}).get(mtype, ""),
                user_id=user_id, soul_name=soul_name,
            ))
            for mtype in memory_types
        ]
        valid_pairs = [(mtype, prompt) for mtype, prompt in typed_prompts if prompt.strip()]
        if input_budget is not None:
            for mtype, prompt in valid_pairs:
                if estimate_prompt_tokens(prompt) > input_budget:
                    raise ValueError(f"Memorize {mtype} prompt exceeds model input budget ({input_budget} tokens)")
        return valid_pairs

    async def _generate_entries_from_text(
        self,
        *,
        resource_text: str,
        store: Database,
        memory_types: list[MemoryType],
        categories_prompt_str: str,
        dossier_context: Mapping[str, Any] | None = None,
        speaker_roster: Sequence[SpeakerRosterEntry] | None = None,
        entity_types: Sequence[str] = (),
        default_source_message_ids: list[int] | None = None,
        source_days: Sequence[str] | None = None,
        llm_client: Any | None = None,
        target_items_by_type: Mapping[str, str] | None = None,
        input_budget: int | None = None,
        prepared_prompts: list[tuple[MemoryType, str]] | None = None,
        user_id: str = "user",
        soul_name: str = "soul",
    ) -> list[StructuredMemoryEntry]:
        if not memory_types:
            return []
        valid_pairs = prepared_prompts if prepared_prompts is not None else self._prepare_entry_prompts(
            resource_text=resource_text, memory_types=memory_types, categories_prompt_str=categories_prompt_str,
            dossier_context=dossier_context, speaker_roster=speaker_roster, entity_types=entity_types,
            target_items_by_type=target_items_by_type, input_budget=input_budget,
            user_id=user_id, soul_name=soul_name,
        )
        client = llm_client or self._select_chat_client(None)
        tasks = [client.chat(prompt) for _, prompt in valid_pairs]
        responses = list(await asyncio.gather(*tasks))
        entries: list[StructuredMemoryEntry] = []
        for (mtype, _prompt), response in zip(valid_pairs, responses, strict=True):
            try:
                entries.extend(self._parse_structured_entries(
                    [mtype], [response],
                    default_source_message_ids=default_source_message_ids,
                    speaker_roster=speaker_roster,
                    source_days=source_days,
                ))
            except ValueError as exc:
                self._dump_unparseable_reply(response, mtype, attempt=1)
                snippet = repr(response[:200])
                raise ValueError(
                    f"Extraction reply invalid for memory_type={mtype}: {exc}; reply={snippet}"
                ) from exc
        return self._prune_extracted_entry_duplicates(entries)

    @staticmethod
    def _normalize_category_name(raw: str) -> str | None:
        return normalize_category_name(raw)

    def _parse_structured_entries(
        self,
        memory_types: list[MemoryType],
        responses: Sequence[str],
        *,
        default_source_message_ids: list[int] | None = None,
        speaker_roster: Sequence[SpeakerRosterEntry] | None = None,
        source_days: Sequence[str] | None = None,
    ) -> list[StructuredMemoryEntry]:
        entries: list[StructuredMemoryEntry] = []
        for mtype, response in zip(memory_types, responses, strict=True):
            parsed = self._parse_memory_type_response_xml(response)
            for entry in parsed:
                content = (entry.get("content") or "").strip()
                if not content:
                    continue
                memory_date = str(entry.get("day") or "").strip() or None
                if source_days:
                    persistence.experience_day(memory_date, source_days)
                source_role_raw = entry.get("source_role")
                source_role = None
                if isinstance(source_role_raw, str):
                    normalized_role = source_role_raw.strip().lower()
                    if normalized_role in {"soul", "user", "peer", "entity", "environment"}:
                        source_role = normalized_role
                parsed_speaker_id, parsed_speaker_label = self._parse_speaker_ref(
                    entry.get("speaker_ref"),
                    speaker_roster,
                )

                confidence = None
                confidence_raw = entry.get("confidence")
                if confidence_raw is not None:
                    try:
                        parsed_confidence = float(confidence_raw)
                    except (TypeError, ValueError):
                        parsed_confidence = None
                    if parsed_confidence is not None and 0.0 <= parsed_confidence <= 1.0:
                        confidence = parsed_confidence

                source_message_ids = self._dedupe_message_indices(default_source_message_ids or [])

                reflection_salience = self._normalize_reflection_salience(entry.get("reflection_salience"))
                emotional_intensity = self._normalize_reflection_salience(entry.get("emotional_intensity"))
                entities = entry.get("entities")
                raw_cats = [c for c in (entry.get("categories", []) or []) if isinstance(c, str)]
                cat_names = []
                seen = set()
                for c in raw_cats:
                    n = self._normalize_category_name(c)
                    if n and n not in seen:
                        cat_names.append(n)
                        seen.add(n)
                entries.append(
                    StructuredMemoryEntry(
                        mtype,
                        content,
                        cat_names,
                        source_role,
                        confidence,
                        source_message_ids,
                        reflection_salience,
                        emotional_intensity,
                        entities,
                        parsed_speaker_id,
                        parsed_speaker_label,
                        memory_date,
                        bool(str(entry.get("speaker_ref") or "").strip()) and parsed_speaker_id is None,
                    )
                )
        return self._prune_extracted_entry_duplicates(entries)

    def _prune_extracted_entry_duplicates(
        self,
        entries: list[StructuredMemoryEntry],
    ) -> list[StructuredMemoryEntry]:
        seen_exact: set[tuple[str, str | None, str | None, bool, str]] = set()
        kept: list[StructuredMemoryEntry] = []
        for entry in entries:
            normalized_summary = re.sub(r"\s+", " ", (entry.content or "").strip())
            exact_key = (
                entry.memory_type,
                entry.source_role,
                entry.speaker_id,
                entry.speaker_ref_invalid,
                normalized_summary.casefold(),
            )
            if dedupe._dedupe_speaker_id(entry) is not None:
                if exact_key in seen_exact:
                    continue
                seen_exact.add(exact_key)

            kept.append(entry._replace(content=normalized_summary))

        return kept

    def _decorate_entries_with_plan_context(
        self,
        entries: list[StructuredMemoryEntry],
        *,
        message_indices: list[int],
    ) -> list[StructuredMemoryEntry]:
        return cast(list[StructuredMemoryEntry], speakers._decorate_entries_with_plan_context(entries, message_indices=message_indices))


    def file_category_proposals(
        self,
        *,
        store: Database,
        item_proposals: Sequence[tuple[MemoryItem, Sequence[str]]],
        where: Mapping[str, Any],
        session: Any,
    ) -> tuple[list[Any], list[Any]]:
        return categories.file_category_proposals(
            store=store,
            item_proposals=item_proposals,
            where=where,
            session=session,
        )

    async def prepare_dynamic_category_review(
        self,
        *,
        store: Database,
        where: Mapping[str, Any],
        cluster_size: int,
        cosine_threshold: float = 0.75,
    ) -> list[dict[str, Any]]:
        return await categories.prepare_dynamic_category_review(
            store=store,
            where=where,
            cluster_size=cluster_size,
            search_dossiers=self.search_dossiers,
            cosine_threshold=cosine_threshold,
        )

    async def generate_dynamic_category_review(
        self,
        bundle: Mapping[str, Any],
        *,
        chat_client: Any | None = None,
        input_budget: int | None = None,
    ) -> dict[str, Any]:
        if input_budget is None and self.memorize_config.enforce_input_budget:
            input_budget = model_input_budget(self, self.memorize_config.category_update_llm_profile)
        return await categories.generate_dynamic_category_review(
            bundle=bundle,
            select_chat_client=self._select_chat_client,
            profile=self.memorize_config.category_update_llm_profile,
            chat_client=chat_client,
            input_budget=input_budget,
        )

    def apply_dynamic_category_review(
        self,
        *,
        store: Database,
        where: Mapping[str, Any],
        bundle: Mapping[str, Any],
        decision: Mapping[str, Any],
        session: Any,
        proposed_embedding: Sequence[float] | None = None,
        near_duplicate_threshold: float = 0.95,
    ) -> dict[str, Any]:
        return categories.apply_dynamic_category_review(
            store=store,
            where=where,
            bundle=bundle,
            decision=decision,
            session=session,
            proposed_embedding=proposed_embedding,
            near_duplicate_threshold=near_duplicate_threshold,
        )

    async def _split_into_episodes(
        self, *, local_path: str, text: str | None, modality: str, llm_client: Any | None = None
    ) -> list[dict[str, Any]]:
        return await segment_helpers._split_into_episodes(
            local_path=local_path,
            text=text,
            modality=modality,
            memorize_config=self.memorize_config,
            preprocess_prompts=PREPROCESS_PROMPTS,
            resolve_custom_prompt=self._resolve_custom_prompt,
            prepare_audio_text=self._prepare_audio_text,
            modality_requires_text=self._modality_requires_text,
            dispatch_preprocessor=self._dispatch_preprocessor,
            llm_client=llm_client,
        )

    async def _prepare_audio_text(self, local_path: str, text: str | None, llm_client: Any | None = None) -> str | None:
        return await segment_helpers._prepare_audio_text(
            local_path,
            text,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "audio_transcription"}
            ),
        )

    def _modality_requires_text(self, modality: str) -> bool:
        return segment_helpers._modality_requires_text(modality)

    async def _dispatch_preprocessor(
        self,
        *,
        modality: str,
        local_path: str,
        text: str | None,
        template: str,
        llm_client: Any | None = None,
    ) -> list[dict[str, Any]]:
        return await segment_helpers._dispatch_preprocessor(
            modality=modality,
            local_path=local_path,
            text=text,
            template=template,
            llm_client=llm_client,
            preprocess_video=self._preprocess_video,
            preprocess_image=self._preprocess_image,
            preprocess_document=self._preprocess_document,
            preprocess_audio=self._preprocess_audio,
        )

    async def _preprocess_video(
        self, local_path: str, template: str, llm_client: Any | None = None
    ) -> list[dict[str, str | None]]:
        return await segment_helpers._preprocess_video(
            local_path=local_path,
            template=template,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "video_preprocess"}
            ),
            parse_multimodal_response=self._parse_multimodal_response,
        )

    async def _preprocess_image(
        self, local_path: str, template: str, llm_client: Any | None = None
    ) -> list[dict[str, str | None]]:
        return await segment_helpers._preprocess_image(
            local_path=local_path,
            template=template,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "image_preprocess"}
            ),
            parse_multimodal_response=self._parse_multimodal_response,
        )

    async def _preprocess_document(
        self, text: str, template: str, llm_client: Any | None = None
    ) -> list[dict[str, str | None]]:
        return await segment_helpers._preprocess_document(
            text=text,
            template=template,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "document_preprocess"}
            ),
            escape_prompt_value=self._escape_prompt_value,
            parse_multimodal_response=self._parse_multimodal_response,
        )

    async def _preprocess_audio(
        self, text: str, template: str, llm_client: Any | None = None
    ) -> list[dict[str, str | None]]:
        return await segment_helpers._preprocess_audio(
            text=text,
            template=template,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "audio_preprocess"}
            ),
            escape_prompt_value=self._escape_prompt_value,
            parse_multimodal_response=self._parse_multimodal_response,
        )


    @staticmethod
    def _format_soul_context_for_prompt(
        dossier_context: Mapping[str, Any] | None,
    ) -> str:
        if not dossier_context:
            return "No prior knowledge about these participants exists yet."
        sections: list[str] = []
        narrative = str(dossier_context.get("narrative_self") or "").strip()
        if narrative:
            sections.append(f"## Your character, personality, and voice\n{narrative}")
        for category in dossier_context.get("anchor_dossiers") or []:
            prose = str(category.summary or "").strip()
            body = "\n".join(part for part in (category.description.strip(), prose) if part)
            sections.append(f"## Anchor dossier: {category.name}\n{body}")
        index = str(dossier_context.get("dossier_index") or "").strip()
        if index:
            sections.append(f"## Dossier index\n{index}")
        for category in dossier_context.get("relevant_dossiers") or []:
            prose = str(category.summary or "").strip()
            body = "\n".join(part for part in (category.description.strip(), prose) if part)
            sections.append(f"## Relevant dossier: {category.name}\n{body}")
        return "\n\n".join(sections)

    @staticmethod
    def _estimate_text_tokens(text: str) -> int:
        return segment_helpers._estimate_text_tokens(text)

    def _memory_type_target_items(self) -> str:
        return memory_type_target_items(getattr(self.memorize_config, "min_chunk_tokens", 4000))

    @staticmethod
    def _message_is_primary_for_memorize(message: Mapping[str, Any]) -> bool:
        return segment_helpers._message_is_primary_for_memorize(message)

    @staticmethod
    def _message_index_for_sort(message: Mapping[str, Any]) -> int:
        return segment_helpers._message_index_for_sort(message)

    async def summarize_background_chat_rollup(
        self,
        *,
        prior_summary: str | None,
        messages: Sequence[Mapping[str, Any]],
        llm_client: Any | None = None,
        soul_name: str | None = None,
    ) -> str:
        return await segment_helpers._summarize_background_rollup(
            prior_summary=prior_summary,
            messages=messages,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "background_rollup"}
            ),
            soul_name=soul_name,
        )

    async def _summarize_background_groups_batched(
        self,
        *,
        grouped_messages: Mapping[str, Sequence[Mapping[str, Any]]],
        group_order: Sequence[str],
        llm_client: Any | None = None,
        soul_name: str | None = None,
    ) -> dict[str, str]:
        return await segment_helpers._summarize_background_groups_batched(
            grouped_messages=grouped_messages,
            group_order=group_order,
            llm_client=llm_client or self._select_chat_client(
                {"operation": "memorize", "step_id": "background_batch_summary"}
            ),
            extract_json_blob=self._extract_json_blob,
            soul_name=soul_name,
        )

    async def _render_episode_with_background_context(
        self,
        *,
        background_messages: Sequence[Mapping[str, Any]],
        prior_rows: Sequence[Mapping[str, Any]] = (),
        llm_client: Any | None = None,
        soul_name: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        return await segment_helpers._render_episode_with_background_context(
            background_messages=background_messages,
            prior_rows=prior_rows,
            llm_client=llm_client,
            summarize_background_groups_batched=self._summarize_background_groups_batched,
            memorize_config=self.memorize_config,
            soul_name=soul_name,
        )

    def _render_episode_with_summary_rows(
        self,
        *,
        primary_messages: Sequence[Mapping[str, Any]],
        summary_rows: Sequence[Mapping[str, Any]],
        soul_name: str | None = None,
    ) -> str:
        return segment_helpers._render_episode_with_summary_rows(
            primary_messages=primary_messages,
            summary_rows=summary_rows,
            soul_name=soul_name,
        )

    @staticmethod
    def _normalize_confidence(
        entries: list[StructuredMemoryEntry],
        target_mean: float = 0.70,
        target_std: float = 0.15,
        compression_threshold: float = 0.08,
    ) -> list[StructuredMemoryEntry]:
        raw = [e.confidence for e in entries if e.confidence is not None]
        if len(raw) < 6 or min(raw) == max(raw):
            return entries
        mean = sum(raw) / len(raw)
        std = math.sqrt(sum((v - mean) ** 2 for v in raw) / len(raw))
        if std >= compression_threshold:
            return entries
        result: list[StructuredMemoryEntry] = []
        for entry in entries:
            if entry.confidence is None:
                result.append(entry)
                continue
            normalized = round(target_mean + (entry.confidence - mean) / std * target_std, 2)
            if 0.0 <= normalized <= 1.0:
                result.append(entry._replace(confidence=normalized))
            else:
                result.append(entry._replace(confidence=None))
        return result

    def _build_memory_type_prompt(
        self,
        *,
        memory_type: MemoryType,
        resource_text: str,
        categories_str: str,
        soul_context_str: str,
        speaker_roster: Sequence[SpeakerRosterEntry] | None = None,
        entity_types: Sequence[str] = (),
        target_items: str = "",
        user_id: str = "user",
        soul_name: str = "soul",
    ) -> str:
        return render_memory_type_prompt(
            memorize_config=self.memorize_config, memory_type=memory_type, resource_text=resource_text,
            categories_str=categories_str, soul_context_str=soul_context_str, speaker_roster=speaker_roster,
            entity_types=entity_types,
            target_items=target_items, soul_name=soul_name,
            user_id=user_id if self.user_config.user_name is None else self.user_config.user_name,
        )
    @staticmethod
    def _dedupe_message_indices(values: Sequence[int | float | str]) -> list[int]:
        return parsing._dedupe_message_indices(values)

    @staticmethod
    def _extract_message_indices(text: str | None) -> list[int]:
        return parsing._extract_message_indices(text)

    @staticmethod
    def _extract_conversation_messages(raw_text: Any) -> list[tuple[int, dict[str, Any]]]:
        return parsing._extract_conversation_messages(raw_text)

    def _extract_message_happened_at_map(self, raw_text: Any) -> dict[int, Any]:
        return parsing._extract_message_happened_at_map(raw_text)

    def _list_declared_relationship_roster(
        self,
        entities: Sequence[Any],
    ) -> list[SpeakerRosterEntry]:
        return speakers._list_declared_relationship_roster(
            entities=entities,
            roster_entry_factory=lambda speaker_id, speaker_label, coarse_role: SpeakerRosterEntry(
                speaker_id, speaker_label, coarse_role
            ),
        )

    def _build_speaker_roster_for_segment(
        self,
        *,
        speaker_map: Mapping[int, tuple[str, str]] | None,
        declared_entities: Sequence[SpeakerRosterEntry] | None,
        segment_text: Any,
    ) -> list[SpeakerRosterEntry] | None:
        return speakers._build_speaker_roster_for_segment(
            speaker_map=speaker_map,
            declared_entities=declared_entities,
            segment_text=segment_text,
            roster_entry_factory=lambda speaker_id, speaker_label, coarse_role: SpeakerRosterEntry(
                speaker_id, speaker_label, coarse_role
            ),
        )

    @staticmethod
    def _format_speaker_roster_block_for_prompt(
        speaker_roster: Sequence[SpeakerRosterEntry] | None,
    ) -> str:
        return speakers._format_speaker_roster_block_for_prompt(speaker_roster)

    @staticmethod
    def _sanitize_prompt_label(label: str) -> str:
        return speakers._sanitize_prompt_label(label)

    @staticmethod
    def _parse_speaker_ref(
        raw: Any,
        roster: Sequence[SpeakerRosterEntry] | None,
    ) -> tuple[str | None, str | None]:
        return speakers._parse_speaker_ref(raw, roster)

    def _build_speaker_map(
        self,
        segment_messages: Sequence[Mapping[str, Any]],
        scope: Mapping[str, Any] | None,
        entity_source_speaker_ids: Mapping[str, str] | None = None,
    ) -> dict[int, tuple[str, str]]:
        return speakers._build_speaker_map(
            segment_messages, scope, entity_source_speaker_ids
        )

    def _attribute_memory(
        self,
        memory: StructuredMemoryEntry,
        speaker_map: Mapping[int, tuple[str, str]] | None,
    ) -> StructuredMemoryEntry:
        return cast(StructuredMemoryEntry, speakers._attribute_memory(memory, speaker_map))

    def _resolve_entry_happened_at(
        self,
        memory_date: str | None,
        source_day_happened_at: Mapping[str, Any] | None,
    ) -> Any | None:
        return persistence._resolve_entry_happened_at(memory_date, source_day_happened_at)

    def _prepare_episode(
        self,
        *,
        modality: str,
        text: str | None,
        message_indices: Any = None,
    ) -> tuple[str | None, list[int]]:
        return segment_helpers._prepare_episode(
            modality=modality,
            text=text,
            message_indices=message_indices,
            dedupe_message_indices=self._dedupe_message_indices,
            extract_message_indices=self._extract_message_indices,
        )

    def _parse_multimodal_response(self, raw: str, content_tag: str, caption_tag: str) -> tuple[str | None, str | None]:
        return segment_helpers._parse_multimodal_response(
            raw,
            content_tag,
            caption_tag,
            extract_tag_content=self._extract_tag_content,
        )

    @staticmethod
    def _extract_tag_content(raw: str, tag: str) -> str | None:
        return segment_helpers._extract_tag_content(raw, tag)

    def _parse_memory_type_response_xml(self, raw: str) -> list[dict[str, Any]]:
        return parsing._parse_memory_type_response_xml(raw)
