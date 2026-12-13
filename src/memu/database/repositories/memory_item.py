from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from types import EllipsisType
from typing import Any, Protocol, runtime_checkable

from memu.database.models import MemoryItem, MemoryType


@runtime_checkable
class MemoryItemRepo(Protocol):
    """Repository contract for memory items."""

    items: dict[str, MemoryItem]

    def get_item(self, item_id: str, *, include_superseded: bool = False) -> MemoryItem | None: ...

    def allocate_memory_ref(self, where: Mapping[str, Any], session: Any | None = None) -> int: ...

    def get_item_by_memory_ref(self, memory_ref: int, where: Mapping[str, Any]) -> MemoryItem | None: ...

    def list_items(
        self,
        where: Mapping[str, Any] | None = None,
        *,
        include_superseded: bool = False,
        include_merged: bool = False,
        include_embeddings: bool = True,
        session: Any | None = None,
    ) -> dict[str, MemoryItem]: ...

    def list_recent_items(
        self,
        where: Mapping[str, Any] | None = None,
        *,
        limit: int,
        include_superseded: bool = False,
    ) -> dict[str, MemoryItem]: ...

    def list_canvas_items(
        self,
        where: Mapping[str, Any] | None = None,
        *,
        limit: int,
    ) -> tuple[dict[str, MemoryItem], int]: ...

    def list_items_by_ids(
        self,
        item_ids: set[str],
        where: Mapping[str, Any] | None = None,
        *,
        include_superseded: bool = False,
        include_merged: bool = False,
        include_embeddings: bool = False,
        session: Any | None = None,
    ) -> dict[str, MemoryItem]: ...

    def clear_items(self, where: Mapping[str, Any] | None = None) -> dict[str, MemoryItem]: ...

    def approve_item(
        self,
        item_id: str,
        where: Mapping[str, Any] | None = None,
        *,
        expected_summary: str | None = None,
        session: Any | None = None,
    ) -> MemoryItem: ...

    def hard_delete_item(
        self,
        item_id: str,
        where: Mapping[str, Any] | None = None,
        *,
        session: Any | None = None,
    ) -> MemoryItem: ...

    def create_item(
        self,
        *,
        resource_id: str | None = None,
        memory_type: MemoryType,
        summary: str,
        embedding: list[float],
        user_data: dict[str, Any],
        extra: dict[str, Any] | None = None,
        source_role: str | None = None,
        speaker_id: str | None = None,
        speaker_label: str | None = None,
        confidence: float | None = None,
        source_message_ids: list[int] | None = None,
        happened_at: datetime | None = None,
        reflection_salience: float | None = None,
        emotional_intensity: float | None = None,
        conversation_id: str | None = None,
        segment_id: str | None = None,
        unresolved: str | None = None,
        session: Any | None = None,
    ) -> MemoryItem: ...

    def update_item(
        self,
        *,
        item_id: str,
        memory_type: MemoryType | None = None,
        summary: str | None = None,
        embedding: list[float] | None = None,
        extra: dict[str, Any] | None = None,
        merged_into: str | None = None,
        unresolved: str | None = None,
        session: Any | None = None,
    ) -> MemoryItem: ...

    def replace_speaker_id(
        self,
        old_speaker_id: str,
        new_speaker_id: str,
        where: Mapping[str, Any],
        session: Any,
    ) -> int: ...

    def list_by_speaker_id(
        self,
        speaker_id: str,
        where: Mapping[str, Any],
        session: Any,
    ) -> list[MemoryItem]: ...

    def category_evidence_at(self, category_id: str, scope: Mapping[str, Any], session: Any) -> datetime | None: ...

    def update_summary_with_history(
        self,
        *,
        item_id: str,
        summary: str | None,
        embedding: list[float] | None,
        memory_type: MemoryType | None = None,
        attribution: tuple[str | None, str | None, str | None] | None = None,
        happened_at: datetime | None | EllipsisType = ...,
        where: Mapping[str, Any] | None = None,
        edited_by: str | None = None,
        approved: bool = False,
        expected_summary: str | None = None,
        session: Any,
    ) -> MemoryItem: ...

    def vector_search_items(
        self,
        query_vec: list[float],
        top_k: int,
        where: Mapping[str, Any] | None = None,
        *,
        ranking: str = "similarity",
        recency_decay_days: float = 30.0,
        fts_query: str | None = None,
        fts_enabled: bool = False,
        fts_top_k: int = 20,
        rrf_k: int = 60,
        include_superseded: bool = False,
        exclude_prompt_only: bool = False,
    ) -> list[tuple[str, float]]: ...

    def refresh_model_score_calibration(self, *, model: str, session: Any | None = None) -> dict[str, int]: ...
