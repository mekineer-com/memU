from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from memu.database.models import Triple


@runtime_checkable
class TripleRepo(Protocol):
    """Repository contract for triple (edge) records."""

    def add(
        self,
        triple: Triple,
        user_data: Mapping[str, Any] | None = None,
        session: Any | None = None,
    ) -> Triple: ...

    def get_edges_from(
        self,
        subject_id: str,
        predicate: str | None = None,
        current_only: bool = True,
        where: Mapping[str, Any] | None = None,
        as_of: datetime | None = None,
    ) -> list[Triple]: ...

    def get_edges_to(
        self,
        object_id: str,
        predicate: str | None = None,
        current_only: bool = True,
        where: Mapping[str, Any] | None = None,
        as_of: datetime | None = None,
    ) -> list[Triple]: ...

    def list_edges_for_memories(
        self,
        memory_ids: Collection[str],
        predicates: Collection[str],
        where: Mapping[str, Any] | None = None,
        *,
        current_only: bool = True,
        session: Any | None = None,
    ) -> list[Triple]: ...

    def invalidate(
        self,
        subject_id: str,
        predicate: str,
        object_id: str,
        scope: Mapping[str, Any] | None = None,
        session: Any | None = None,
    ) -> None: ...

    def replace_entity_id(
        self,
        discarded_id: str,
        canonical_id: str,
        where: Mapping[str, Any],
        session: Any,
    ) -> int: ...

    def list_entity_references(
        self,
        entity_id: str,
        where: Mapping[str, Any],
        session: Any,
    ) -> list[Triple]: ...

    def delete_entity_references(
        self, entity_id: str, where: Mapping[str, Any], session: Any,
    ) -> None: ...

    def resolved_memory_edges(
        self,
        predicates: Collection[str] | None,
        where: Mapping[str, Any] | None,
        *,
        session: Any | None = None,
        as_of: datetime | None = None,
    ) -> list[tuple[str, str, str]]:
        """Scoped (subject, predicate, object) links through surviving endpoints."""
        ...

    def get_connected_memory_edges(
        self,
        memory_ids: list[str],
        predicates: list[str] | None = None,
        max_per_source: int = 3,
        where: Mapping[str, Any] | None = None,
        as_of: datetime | None = None,
        eligible_ids: set[str] | None = None,
    ) -> list[tuple[str, str, str]]:
        """Return ``(connected_id, predicate, seed_id)`` tuples for memories
        linked to any of ``memory_ids`` via one of ``predicates``.  seed_id
        is the source memory in ``memory_ids`` that this edge attaches to.
        For the five semantic recall predicates, the returned predicate reads
        connected-to-seed (outgoing asymmetric edges use inverse labels).
        ``predicates`` filters stored labels, not the returned inverse labels.
        When supplied, only ``eligible_ids`` count toward the neighbor quota.
        """
        ...
