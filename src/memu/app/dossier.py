from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import EllipsisType
from typing import TYPE_CHECKING, Any, Literal, cast

from memu.app.category_summary_journal import append_category_summary_journal
from memu.app.dossier_revision import (
    MEMORY_REF_PATTERN,
    label_sections,
)
from memu.database.models import CategoryItem, DossierKind, MemoryCategory, MemoryItem
from memu.database.vector import cosine_topk, reciprocal_rank_fusion
from memu.utils.taxonomy import (
    DOSSIER_KINDS,
    category_identity_text,
    dossier_scope as _scope,
    embedding_vector as _embedding_vector,
    normalize_category_name,
)

if TYPE_CHECKING:
    from memu.app.settings import MemorizeConfig, RetrieveConfig, UserConfig
    from memu.database.interfaces import Database

DOSSIER_INDEX_LIMIT = 20
RELEVANT_DOSSIERS_PER_EPISODE = 3
# Marcos' reminder: a category is a dossier.
AnchorRole = Literal["soul", "user"]
logger = logging.getLogger(__name__)


class DossierRevisionStaleError(RuntimeError):
    pass


def _validate_dossier_rename(current: MemoryCategory, name: str, categories: Mapping[str, MemoryCategory]) -> None:
    if current.anchor_role is not None:
        if name != current.name:
            raise ValueError("Dossier anchors cannot be renamed")
        return
    normalized = normalize_category_name(name)
    if normalized is None:
        raise ValueError("Dossier title must contain letters or digits")
    if any(category.id != current.id and category.anchor_role is None
           and normalize_category_name(category.name) == normalized for category in categories.values()):
        raise ValueError(f"Duplicate normalized dossier title in scope: {normalized}")


def _activity_key(category: MemoryCategory) -> tuple[int, float, str, str]:
    happened = category.last_evidence_at
    if happened is None:
        return (1, 0.0, category.name.casefold(), category.id)
    if happened.tzinfo is None:
        happened = happened.replace(tzinfo=UTC)
    return (0, -happened.timestamp(), category.name.casefold(), category.id)


def _timestamp(value: datetime) -> float:
    return (value if value.tzinfo is not None else value.replace(tzinfo=UTC)).timestamp()


def _membership_needs_review(relation: CategoryItem) -> bool:
    return relation.atomic_pending or relation.reviewed_at is None or _timestamp(relation.updated_at) > _timestamp(relation.reviewed_at)


def _item_time(item: MemoryItem) -> datetime:
    return item.happened_at or item.created_at


def _item_sort_key(item: MemoryItem) -> tuple[float, int, str]:
    return (_timestamp(_item_time(item)), int(item.memory_ref or 0), item.id)


def _continuity_item_sort_key(item: MemoryItem) -> tuple[float, float, int, str]:
    return (
        _timestamp(_item_time(item)),
        _timestamp(item.created_at),
        int(item.memory_ref or 0),
        item.id,
    )


def _load_linked_items(
    store: Database,
    relations: Sequence[CategoryItem],
    scope: Mapping[str, str],
    *,
    session: Any | None = None,
) -> tuple[dict[str, MemoryItem], set[str]]:
    item_ids = {relation.item_id for relation in relations}
    if not item_ids:
        return {}, set()
    items = store.memory_item_repo.list_items_by_ids(
        item_ids,
        scope,
        include_superseded=True,
        include_merged=True,
        session=session,
    )
    missing = item_ids - items.keys()
    if missing:
        raise KeyError(f"Dossier memberships reference missing memories: {sorted(missing)}")
    active_ids = store.memory_item_repo.list_items_by_ids(item_ids, scope, session=session).keys()
    return items, item_ids - active_ids


class _DossierLineage:
    """Project current changes onto surviving endpoints without rewriting stored history."""

    def __init__(
        self, store: Database, scope: Mapping[str, str], items: Mapping[str, MemoryItem],
        *, refs: set[int] | None = None, segments: Sequence[str] = (), session: Any | None = None,
    ) -> None:
        def load(**filters: Any) -> dict[str, MemoryItem]:
            return store.memory_item_repo.list_items(
                {**scope, **filters}, include_superseded=True, include_merged=True,
                include_embeddings=False, session=session,
            )

        self.items = dict(items)
        if refs:
            self.items.update(load(memory_ref__in=refs))
        if segments:
            self.items.update(load(segment_id__in=segments))

        # Include aliases on both ends: a progression can predate a merge or correction.
        edges = {}
        pending = set(self.items)
        while pending:
            related = {self.items[mid].merged_into for mid in pending if self.items[mid].merged_into}
            for edge in store.triple_repo.list_edges_for_memories(
                pending, ["superseded_by", "evolved_into"], scope, session=session,
            ):
                if edge.subject_kind != "memory" or edge.object_kind != "memory":
                    continue
                if edge.subject_id in pending or edge.predicate == "superseded_by":
                    related.update((edge.subject_id, edge.object_id))
                    edges[edge.id] = edge
            batch = load(merged_into__in=pending)
            if missing := related - self.items.keys():
                batch.update(load(id__in=missing))
            pending = batch.keys() - self.items.keys()
            self.items.update(batch)

        self.replacements = {
            item.id: (item.merged_into, _timestamp(item.updated_at))
            for item in self.items.values() if item.merged_into
        }
        scoped_edges = [
            edge for edge in edges.values()
            if edge.subject_id in self.items and edge.object_id in self.items
        ]
        for edge in scoped_edges:
            if edge.predicate == "superseded_by":
                self.replacements[edge.subject_id] = (edge.object_id, _timestamp(edge.created_at))

        self.progressions: dict[str, dict[str, float]] = {}
        for edge in scoped_edges:
            if edge.predicate != "evolved_into":
                continue
            old, old_at = self.survivor(edge.subject_id)
            new, new_at = self.survivor(edge.object_id)
            if old == new or "narrative_self" in (self.items[old].memory_type, self.items[new].memory_type):
                continue
            targets = self.progressions.setdefault(old, {})
            # A historical link is traversable, but is not new evidence.
            added = 0 if (edge.properties or {}).get("historical") else _timestamp(edge.created_at)
            targets[new] = max(targets.get(new, 0), added, old_at, new_at)

    def survivor(self, item_id: str) -> tuple[str, float]:
        seen: set[str] = set()
        changed_at = 0.0
        while item_id in self.replacements:
            if item_id in seen:
                raise ValueError(f"Invalid replacement lineage at {item_id}")
            seen.add(item_id)
            item_id, replaced_at = self.replacements[item_id]
            changed_at = max(changed_at, replaced_at)
        return item_id, changed_at

    def evidence_ids(self, segment_ids: Sequence[str]) -> set[str]:
        selected = set(segment_ids)
        if not selected:
            return set()
        ids = {item.id for item in self.items.values() if item.segment_id in selected}
        for item_id in list(ids):
            current = self.items[item_id]
            seen: set[str] = set()
            while current.merged_into:
                if current.id in seen or current.merged_into not in self.items:
                    raise ValueError(f"Invalid merged memory lineage at {current.id}")
                seen.add(current.id)
                current = self.items[current.merged_into]
                ids.add(current.id)
        # Only replacements defer cleanup of their predecessors, never life changes.
        while predecessors := {old for old, (new, _) in self.replacements.items() if new in ids and old not in ids}:
            ids.update(predecessors)
        return ids

    def changes(self, roots: set[str], excluded: set[str]) -> dict[tuple[str, str, str], float]:
        changes: dict[tuple[str, str, str], float] = {}
        pending = roots - excluded
        seen: set[str] = set()
        while pending:
            old = pending.pop()
            seen.add(old)
            if old in self.replacements:
                new, changed_at = self.survivor(old)
                if new in excluded:
                    continue
                if not self.items[old].merged_into:
                    changes[old, "superseded_by", new] = changed_at
                if new not in seen:
                    pending.add(new)
                continue
            for new, changed_at in self.progressions.get(old, {}).items():
                if new not in excluded:
                    changes[old, "evolved_into", new] = changed_at
                    if new not in seen:
                        pending.add(new)
        return changes

    def citation_review(
        self, cited_ids: set[str], relations: Sequence[CategoryItem],
        selected: set[str] | None, excluded: set[str],
    ) -> tuple[dict[str, float], set[str]]:
        # A different revision can finish while an import is pending. Track the
        # citation's own review, not the last time the dossier as a whole ran.
        reviewed = {row.item_id: _timestamp(row.reviewed_at) for row in relations if row.reviewed_at}
        due: dict[str, float] = {}
        deferred: set[str] = set()
        for root in (cited_ids & self.progressions.keys()) - excluded:
            changes = self.changes({root}, excluded)
            for (old, _, new), at in changes.items():
                if at > reviewed.get(root, 0) and (selected is None or old in selected or new in selected):
                    due[root] = min(at, due.get(root, at))
            if excluded and any(
                at > reviewed.get(root, 0) and pair not in changes
                for pair, at in self.changes({root}, set()).items()
            ):
                deferred.add(root)
        return due, deferred


def _content_text(category: MemoryCategory) -> str:
    identity = category_identity_text(category.name, category.description)
    summary = str(category.summary or "").strip()
    return f"{identity}\n{summary}" if summary else identity


def _render_index_field(value: str) -> str:
    return " ".join(value.split())


def _render_dossier_index_line(category: MemoryCategory) -> str:
    name = _render_index_field(category.name)
    description = _render_index_field(category.description)
    return f"- {name}: {description}" if description else f"- {name}"


def _validate_anchors(
    anchors: Mapping[str, MemoryCategory], expected: Mapping[str, str]
) -> None:
    for role, category in anchors.items():
        if (
            role not in expected
            or category.name != expected[cast(AnchorRole, role)]
            or category.kind != "lore"
        ):
            raise ValueError(f"Invalid {role} dossier anchor for scope")


def select_active_dossiers(categories: Sequence[MemoryCategory], limit_per_kind: int) -> list[MemoryCategory]:
    active = [category for category in categories if category.anchor_role is not None]
    limit = max(0, int(limit_per_kind))
    selected: list[MemoryCategory] = []
    overflow: list[MemoryCategory] = []
    for kind in DOSSIER_KINDS:
        evidenced = sorted(
            (category for category in categories if category.kind == kind
             and category.anchor_role is None and category.last_evidence_at is not None),
            key=_activity_key,
        )
        selected.extend(evidenced[:limit])
        overflow.extend(evidenced[limit:])
    capacity = limit * len(DOSSIER_KINDS)
    remaining = max(0, capacity - len(selected))
    selected.extend(sorted(overflow, key=_activity_key)[:remaining])
    active.extend(selected)
    return sorted(active, key=_activity_key)


def render_dossier_index(dossiers: Sequence[MemoryCategory]) -> str:
    rows = [category for category in dossiers if category.anchor_role is None][:DOSSIER_INDEX_LIMIT]
    return "\n".join(_render_dossier_index_line(category) for category in rows)


class DossierMixin:
    if TYPE_CHECKING:
        user_config: UserConfig
        memorize_config: MemorizeConfig
        retrieve_config: RetrieveConfig
        _dossier_content_embedding_cache: dict[str, tuple[str, list[float]]]
        _get_database: Callable[[], Database]
        _select_chat_client: Callable[..., Any]
        _select_embedding_client: Callable[[Mapping[str, Any] | None], Any]
        _sqlite_write_session: Callable[[Database], Any | None]

    def _expected_anchor_names(self, scope: Mapping[str, str]) -> dict[AnchorRole, str]:
        user_name = self.user_config.user_name
        expected: dict[AnchorRole, str] = {
            "soul": scope["soul_id"],
            "user": scope["user_id"] if user_name is None else user_name,
        }
        if any(name.casefold() == expected["soul"].casefold() for name in (scope["user_id"], expected["user"])):
            raise ValueError("Dossier soul and user identities must differ")
        return expected

    async def ensure_dossier_anchors(
        self,
        where: Mapping[str, Any],
        *,
        embedding_client: Any | None = None,
    ) -> dict[str, MemoryCategory]:
        scope = _scope(where)
        expected = self._expected_anchor_names(scope)

        store = self._get_database()
        categories = store.memory_category_repo.list_categories(scope)
        anchors = {
            cast(str, category.anchor_role): category
            for category in categories.values()
            if category.anchor_role is not None
        }
        _validate_anchors(anchors, expected)

        missing = [(role, name) for role, name in expected.items() if role not in anchors]
        for role, name in missing:
            collision = next((cat for cat in categories.values() if cat.name.casefold() == name.casefold()), None)
            if collision is not None:
                raise ValueError(f"Cannot seed {role} dossier anchor; title already exists in scope: {name}")

        if not missing:
            return anchors

        descriptions = {
            role: f"Identity, history, relationships, and lived experience of {name}."
            for role, name in missing
        }
        texts = [category_identity_text(name, descriptions[role]) for role, name in missing]
        client = embedding_client or self._select_embedding_client(
            {"operation": "dossier", "step_id": "seed_anchors"}
        )
        embeddings = await client.embed(texts)
        if len(embeddings) != len(missing):
            raise ValueError("Anchor embedding response count does not match input")

        vectors = [
            _embedding_vector(raw, label=f"{role} anchor")
            for (role, _), raw in zip(missing, embeddings, strict=True)
        ]
        session_cm = self._sqlite_write_session(store)
        if session_cm is None:
            raise RuntimeError("Dossier anchor seeding requires SQLite")
        with session_cm as session:
            for (role, name), embedding in zip(missing, vectors, strict=True):
                anchor = store.memory_category_repo.get_or_create_category(
                    name=name,
                    description=descriptions[role],
                    embedding=embedding,
                    user_data=scope,
                    kind="lore",
                    lore_subtype="person",
                    anchor_role=role,
                    session=session,
                )
                if anchor.anchor_role != role or anchor.kind != "lore":
                    raise ValueError(f"Cannot seed {role} dossier anchor; title was claimed concurrently")
                anchors[role] = anchor
            session.commit()
        return anchors

    async def prepare_dossier_update(
        self,
        category_id: str,
        where: Mapping[str, Any],
        *,
        name: str | None = None,
        description: str | None = None,
        summary: str | None = None,
        kind: DossierKind | None | EllipsisType = ...,
        lore_subtype: str | None | EllipsisType = ...,
        entity_id: str | None | EllipsisType = ...,
        last_evidence_at: datetime | None | EllipsisType = ...,
        last_revised_at: datetime | None | EllipsisType = ...,
        embedding_client: Any | None = None,
    ) -> dict[str, Any]:
        scope = _scope(where)
        store = self._get_database()
        categories = store.memory_category_repo.list_categories(scope)
        current = categories.get(category_id)
        if current is None:
            raise KeyError(f"Dossier with id {category_id} not found in scope")

        final_name = current.name if name is None else name.strip()
        if not final_name:
            raise ValueError("Dossier title is required")
        if name is not None:
            _validate_dossier_rename(current, final_name, categories)
        final_description = current.description if description is None else description.strip()
        final_summary = summary.strip() if summary is not None else None
        if final_summary and label_sections(final_summary) is None:
            final_summary = f"## unlabeled\n{final_summary}"
        final_kind = current.kind if kind is ... else kind
        if final_kind is not None and final_kind not in DOSSIER_KINDS:
            raise ValueError(f"Invalid dossier kind: {final_kind}")
        if current.anchor_role is not None:
            if final_kind != "lore":
                raise ValueError("Dossier anchors must remain Lore dossiers")

        final_identity = category_identity_text(final_name, final_description)
        embedding = None
        if category_identity_text(current.name, current.description) != final_identity:
            client = embedding_client or self._select_embedding_client(
                {"operation": "dossier", "step_id": "update_identity"}
            )
            raw_embeddings = await client.embed([final_identity])
            if len(raw_embeddings) != 1:
                raise ValueError("Dossier embedding response count does not match input")
            embedding = _embedding_vector(raw_embeddings[0], label="dossier identity")

        return {
            "name": final_name if name is not None else None,
            "description": final_description if description is not None else None,
            "summary": final_summary,
            "embedding": embedding,
            "kind": kind,
            "lore_subtype": lore_subtype,
            "entity_id": entity_id,
            "last_evidence_at": last_evidence_at,
            "last_revised_at": last_revised_at,
            "source_identity": category_identity_text(current.name, current.description),
            "source_summary": current.summary,
        }

    def write_dossier_update(
        self, category_id: str, where: Mapping[str, Any], prepared: dict[str, Any], *, session: Any
    ) -> tuple[MemoryCategory, MemoryCategory]:
        scope = _scope(where)
        store = self._get_database()
        category_filter = scope if prepared["name"] is not None else {**scope, "id": category_id}
        categories = store.memory_category_repo.list_categories(category_filter, session=session)
        current = categories.get(category_id)
        if current is None:
            raise KeyError(f"Dossier with id {category_id} not found in scope")
        description = prepared["description"]
        if (
            category_identity_text(current.name, current.description) != prepared["source_identity"]
            or current.summary != prepared["source_summary"]
        ):
            raise DossierRevisionStaleError("summary_snapshot_stale")
        if prepared["name"] is not None:
            _validate_dossier_rename(current, prepared["name"], categories)
        if prepared["summary"] is not None:
            refs = set(self.extract_memory_refs(prepared["summary"]))
            cited = store.memory_item_repo.list_items(
                {**scope, "memory_ref__in": refs}, include_superseded=True,
                include_merged=True, include_embeddings=False, session=session,
            ) if refs else {}
            missing = refs - {item.memory_ref for item in cited.values()}
            if missing:
                raise ValueError(f"Memory citations not found in scope: {sorted(missing)}")
            if current.anchor_role is not None and cited:
                members = {relation.item_id for relation in store.category_item_repo.list_relations(
                    {**scope, "category_id": category_id}, session=session,
                )}
                if cited.keys() - members:
                    raise ValueError("Anchor citations must be anchor memberships")
        changes = {key: prepared[key] for key in (
            "name", "description", "summary", "embedding", "kind", "lore_subtype",
            "entity_id", "last_evidence_at", "last_revised_at",
        )}
        updated = store.memory_category_repo.update_category(
            category_id=category_id,
            previous_description=current.description if description is not None and description != current.description else None,
            previous_summary=current.summary if prepared["summary"] is not None else None,
            where=scope,
            session=session,
            **changes,
        )
        return updated, current

    def list_due_dossiers(
        self,
        where: Mapping[str, Any],
        *,
        segment_ids: Sequence[str] | None = None,
        excluded_segment_ids: Sequence[str] = (),
        include_reviewed_changes: bool = False,
    ) -> list[MemoryCategory]:
        scope = _scope(where)
        store = self._get_database()
        categories = store.memory_category_repo.list_categories(scope)
        relations = store.category_item_repo.list_relations(scope)
        linked_items, inactive_ids = _load_linked_items(store, relations, scope)
        category_refs = {
            category.id: set(self.extract_memory_refs(category.summary or ""))
            for category in categories.values()
            if category.kind in DOSSIER_KINDS and category.anchor_role is None
        }
        refs = {ref for values in category_refs.values() for ref in values}
        lineage = _DossierLineage(
            store, scope, linked_items, refs=refs, segments=[*(segment_ids or ()), *excluded_segment_ids],
        )
        cited_items = {item.id: item for item in lineage.items.values() if item.memory_ref in refs}
        inactive_ids |= cited_items.keys() - store.memory_item_repo.list_items_by_ids(set(cited_items), scope).keys()
        evidence_ids = lineage.evidence_ids(segment_ids) if segment_ids is not None else None
        excluded_ids = lineage.evidence_ids(excluded_segment_ids)

        actionable: list[tuple[float, MemoryCategory]] = []
        for category in categories.values():
            if category.kind not in DOSSIER_KINDS or category.anchor_role is not None:
                continue
            category_relations = [
                relation for relation in relations if relation.category_id == category.id
            ]
            cited_ids = {item.id for item in cited_items.values() if item.memory_ref in category_refs[category.id]}
            due_changes, deferred = lineage.citation_review(
                cited_ids, category_relations, None if include_reviewed_changes else evidence_ids, excluded_ids,
            )
            due_relations = [
                relation for relation in category_relations
                if relation.item_id not in excluded_ids and relation.item_id not in deferred
                and (_membership_needs_review(relation) or relation.item_id in inactive_ids)
                and (evidence_ids is None or relation.item_id in evidence_ids or (
                    include_reviewed_changes and (
                        relation.atomic_pending or relation.item_id in inactive_ids or relation.reviewed_at is not None
                        or not linked_items[relation.item_id].segment_id
                    )
                ))
            ]
            due_citations = [
                cited_items[item_id] for item_id in (cited_ids & inactive_ids) - excluded_ids
                if evidence_ids is None or item_id in evidence_ids or include_reviewed_changes
            ]
            if due_relations or due_citations or due_changes:
                actionable.append(
                    (min([_timestamp(relation.updated_at) for relation in due_relations]
                         + [_timestamp(item.updated_at) for item in due_citations]
                         + list(due_changes.values())), category)
                )

        actionable.sort(
            key=lambda row: (
                row[0],
                str(row[1].kind),
                row[1].name.casefold(),
                row[1].id,
            )
        )
        return [category for _timestamp_value, category in actionable]

    @staticmethod
    def extract_memory_refs(text: str) -> list[int]:
        tokens = MEMORY_REF_PATTERN.findall(text or "")
        return list(dict.fromkeys(DossierMixin.parse_memory_ref(token) for token in tokens))

    def prepare_dossier_revision(
        self,
        category_id: str,
        where: Mapping[str, Any],
        *,
        segment_ids: Sequence[str] | None = None,
        excluded_segment_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        scope = _scope(where)
        store = self._get_database()
        category = store.memory_category_repo.list_categories(scope).get(category_id)
        if category is None or category.kind not in DOSSIER_KINDS:
            raise KeyError(f"Dossier with id {category_id} not found in scope")

        relations = [
            relation
            for relation in store.category_item_repo.list_relations(scope)
            if relation.category_id == category.id
        ]
        linked_items, linked_inactive_ids = _load_linked_items(store, relations, scope)
        refs = set(self.extract_memory_refs(category.summary or ""))
        lineage = _DossierLineage(
            store, scope, linked_items, refs=refs, segments=[*(segment_ids or ()), *excluded_segment_ids],
        )
        evidence_ids = lineage.evidence_ids(segment_ids) if segment_ids is not None else None
        excluded_evidence = lineage.evidence_ids(excluded_segment_ids)
        cleanup_inactive_ids = linked_inactive_ids - excluded_evidence

        anchors = store.memory_category_repo.list_anchor_categories(scope)
        _validate_anchors(anchors, self._expected_anchor_names(scope))
        if set(anchors) != {"soul", "user"}:
            raise ValueError("Dossier revision requires seeded soul and user anchors")

        by_ref = {item.memory_ref: item for item in lineage.items.values()}
        cited_items: dict[str, MemoryItem] = {}
        for memory_ref in refs:
            item = by_ref.get(memory_ref)
            if item is None:
                raise KeyError(f"Memory reference [M{memory_ref}] not found in scope")
            cited_items[item.id] = item

        cited_inactive_ids = cited_items.keys() - store.memory_item_repo.list_items_by_ids(set(cited_items), scope).keys()
        repair_inactive_ids = cleanup_inactive_ids | (cited_inactive_ids - excluded_evidence)
        due_changes, deferred = lineage.citation_review(set(cited_items), relations, evidence_ids, excluded_evidence)
        pending_ids = {
            relation.item_id for relation in relations if _membership_needs_review(relation)
            and (evidence_ids is None or relation.item_id in evidence_ids)
        } - excluded_evidence - deferred
        if not pending_ids and not repair_inactive_ids and not due_changes:
            raise ValueError(f"Dossier {category_id} is not due for revision")

        # Mandatory evidence is independent of similarity, including when top_k is zero.
        roots = set(cited_items) | pending_ids | repair_inactive_ids
        changes = lineage.changes(roots, excluded_evidence)
        candidate_ids = {lineage.survivor(item_id)[0] for item_id in repair_inactive_ids}
        for old, _, new in changes:
            candidate_ids.update((old, new))
        candidate_ids -= excluded_evidence | roots

        top_k = max(0, int(self.retrieve_config.item.top_k))
        if top_k:
            query = _embedding_vector(category.embedding, label=f"dossier {category.id} identity")
            excluded_ids = set(linked_items) | set(cited_items) | excluded_evidence
            hits = store.memory_item_repo.vector_search_items(
                query,
                top_k + len(excluded_ids),
                scope,
                ranking="similarity",
                exclude_prompt_only=True,
            )
            candidate_ids.update([item_id for item_id, _score in hits if item_id not in excluded_ids][:top_k])
        candidate_items = store.memory_item_repo.list_items_by_ids(candidate_ids, scope)
        missing = candidate_ids - candidate_items.keys()
        if missing:
            raise KeyError(f"Dossier candidate memories disappeared: {sorted(missing)}")

        all_shown_items = {
            **cited_items,
            **candidate_items,
            **{item_id: linked_items[item_id] for item_id in pending_ids | cleanup_inactive_ids},
        }
        missing_refs = sorted(
            item_id
            for item_id, item in all_shown_items.items()
            if item.memory_ref is None
        )
        if missing_refs:
            raise ValueError(f"Dossier revision memories lack stable references: {missing_refs}")

        active_shown_ids = store.memory_item_repo.list_items_by_ids(set(all_shown_items), scope).keys()
        shown_inactive_ids = set(all_shown_items) - active_shown_ids
        return {
            "dossier": category,
            "memory_changes": sorted(
                (all_shown_items[old].memory_ref, predicate, all_shown_items[new].memory_ref)
                for old, predicate, new in changes
            ),
            "reviewed_change_item_ids": sorted(due_changes),
            "change_tokens": sorted(lineage.changes(roots, set()).items()),
            "category_updated_at": category.updated_at,
            "relation_tokens": sorted(
                (relation.id, relation.created_at, relation.updated_at, relation.reviewed_at, relation.atomic_pending) for relation in relations
            ),
            "linked_item_ids": sorted(linked_items),
            "linked_inactive_item_ids": sorted(linked_inactive_ids),
            "cited_unlinked_item_ids": sorted(set(cited_items) - set(linked_items)),
            "shown_inactive_item_ids": sorted(shown_inactive_ids),
            "shown_item_tokens": sorted(
                (
                    item.id,
                    item.updated_at,
                    item.memory_ref,
                    item.merged_into,
                )
                for item in all_shown_items.values()
            ),
            "cited_items": sorted(cited_items.values(), key=_item_sort_key),
            "pending_items": sorted(
                (linked_items[item_id] for item_id in pending_ids), key=_item_sort_key
            ),
            "cleanup_items": sorted(
                (all_shown_items[item_id] for item_id in shown_inactive_ids - excluded_evidence),
                key=_item_sort_key,
            ),
            "candidate_items": sorted(candidate_items.values(), key=_item_sort_key),
            "excluded_review_item_ids": sorted(excluded_evidence | deferred),
            "target_words": (
                500
                if category.anchor_role is not None
                else int(self.memorize_config.category_summary_target_words)
            ),
        }

    def prepare_anchor_revision(
        self,
        role: AnchorRole,
        where: Mapping[str, Any],
        actionable_item_ids: Sequence[str],
    ) -> dict[str, Any]:
        if role not in {"soul", "user"}:
            raise ValueError(f"Invalid anchor role: {role}")
        scope = _scope(where)
        store = self._get_database()
        anchors = store.memory_category_repo.list_anchor_categories(scope)
        _validate_anchors(anchors, self._expected_anchor_names(scope))
        if set(anchors) != {"soul", "user"}:
            raise ValueError("Anchor revision requires seeded soul and user anchors")
        anchor = anchors[role]

        relations = [
            relation
            for relation in store.category_item_repo.list_relations(scope)
            if relation.category_id == anchor.id
        ]
        linked_items, linked_inactive_ids = _load_linked_items(store, relations, scope)
        actionable_ids = set(actionable_item_ids)
        if len(actionable_ids) != len(actionable_item_ids):
            raise ValueError("Anchor revision evidence contains duplicate memories")
        active_actionable = store.memory_item_repo.list_items_by_ids(actionable_ids, scope)
        if set(active_actionable) != actionable_ids:
            raise ValueError("Anchor revision evidence contains inactive or wrong-scope memories")

        cited_items: dict[str, MemoryItem] = {}
        for memory_ref in self.extract_memory_refs(anchor.summary or ""):
            item = store.memory_item_repo.get_item_by_memory_ref(memory_ref, scope)
            if item is None or item.id not in linked_items:
                raise ValueError(f"Anchor citation [M{memory_ref}] is not an anchor membership")
            cited_items[item.id] = item
        shown_items = {
            **cited_items,
            **active_actionable,
            **{item_id: linked_items[item_id] for item_id in linked_inactive_ids},
        }
        missing_refs = sorted(item.id for item in shown_items.values() if item.memory_ref is None)
        if missing_refs:
            raise ValueError(f"Anchor revision memories lack stable references: {missing_refs}")

        return {
            "dossier": anchor,
            "category_updated_at": anchor.updated_at,
            "relation_tokens": sorted(
                (relation.id, relation.created_at, relation.updated_at, relation.reviewed_at, relation.atomic_pending) for relation in relations
            ),
            "linked_item_ids": sorted(linked_items),
            "linked_inactive_item_ids": sorted(linked_inactive_ids),
            "cited_unlinked_item_ids": [],
            "shown_inactive_item_ids": sorted(linked_inactive_ids),
            "shown_item_tokens": sorted(
                (item.id, item.updated_at, item.memory_ref, item.merged_into)
                for item in shown_items.values()
            ),
            "cited_items": sorted(cited_items.values(), key=_item_sort_key),
            "pending_items": [],
            "cleanup_items": sorted(
                (linked_items[item_id] for item_id in linked_inactive_ids),
                key=_item_sort_key,
            ),
            "candidate_items": sorted(active_actionable.values(), key=_item_sort_key),
            "actionable_item_ids": sorted(actionable_ids),
            "narrow_stale_validation": True,
        }

    def prepare_anchor_continuity_context(
        self,
        where: Mapping[str, Any],
    ) -> dict[str, list[Any]]:
        scope = _scope(where)
        dossiers = [
            dossier
            for dossier in self.list_active_dossiers(scope)
            if dossier.anchor_role is None
        ]
        episodes = sorted(
            (
                item
                for item in self._get_database().memory_item_repo.list_items(
                    scope,
                    include_embeddings=False,
                ).values()
                if item.memory_type == "episode"
            ),
            key=_continuity_item_sort_key,
        )
        missing_refs = [item.id for item in episodes if not item.memory_ref]
        if missing_refs:
            raise ValueError(f"Anchor continuity episodes lack stable references: {missing_refs}")
        return {"dossiers": dossiers, "episodes": episodes}

    async def apply_dossier_revision(
        self,
        bundle: Mapping[str, Any],
        decision: Mapping[str, Any],
        where: Mapping[str, Any],
        *,
        embedding_client: Any | None = None,
        _allow_empty_text: bool = False,
        _journal_actor: str = "dossier_revision",
    ) -> MemoryCategory:
        prepared = await self.prepare_dossier_revision_apply(
            bundle, decision, where,
            embedding_client=embedding_client, _allow_empty_text=_allow_empty_text,
        )
        return self._apply_prepared_dossier_revision(
            bundle, prepared, _journal_actor=_journal_actor,
        )

    async def prepare_dossier_revision_apply(
        self,
        bundle: Mapping[str, Any],
        decision: Mapping[str, Any],
        where: Mapping[str, Any],
        *,
        embedding_client: Any | None = None,
        _allow_empty_text: bool = False,
    ) -> dict[str, Any]:
        scope = _scope(where)
        dossier = bundle["dossier"]
        if not isinstance(dossier, MemoryCategory):
            raise ValueError("Dossier revision bundle has no dossier")
        if decision.get("dossier_id") != dossier.id:
            raise ValueError("Dossier revision id does not match bundle")

        description = decision.get("description")
        prose = decision.get("resulting_prose")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Dossier revision description is required")
        if not isinstance(prose, str):
            raise ValueError("Dossier revision prose is required")
        description = description.strip()

        def decision_ids(key: str) -> set[str]:
            raw = decision.get(key)
            if not isinstance(raw, list) or any(not isinstance(value, str) or not value for value in raw):
                raise ValueError(f"Invalid dossier revision {key}")
            values = set(raw)
            if len(values) != len(raw):
                raise ValueError(f"Duplicate dossier revision {key}")
            return values

        add_ids = decision_ids("add_item_ids")
        remove_ids = decision_ids("remove_item_ids")
        cleanup_ids = decision_ids("cleanup_item_ids")
        cited_ids = decision_ids("cited_item_ids")
        snapshot_linked_ids = set(bundle["linked_item_ids"])
        provisional_members = (snapshot_linked_ids | add_ids) - remove_ids - cleanup_ids

        embedding: list[float] | None = None
        if (provisional_members or _allow_empty_text) and description != dossier.description:
            client = embedding_client or self._select_embedding_client(
                {"operation": "dossier", "step_id": "update_identity"}
            )
            raw_embeddings = await client.embed([category_identity_text(dossier.name, description)])
            if len(raw_embeddings) != 1:
                raise ValueError("Dossier embedding response count does not match input")
            embedding = _embedding_vector(raw_embeddings[0], label="dossier identity")

        return {
            "scope": scope, "dossier": dossier, "description": description,
            "prose": prose, "add_ids": add_ids, "remove_ids": remove_ids,
            "cleanup_ids": cleanup_ids, "cited_ids": cited_ids,
            "embedding": embedding, "allow_empty_text": _allow_empty_text,
        }

    def _apply_prepared_dossier_revision(
        self, bundle: Mapping[str, Any], prepared: Mapping[str, Any],
        *, _journal_actor: str,
    ) -> MemoryCategory:
        session_cm = self._sqlite_write_session(self._get_database())
        if session_cm is None:
            raise RuntimeError("Dossier revision apply requires SQLite")
        with session_cm as session:
            committed = self.write_dossier_revision(bundle, prepared, session=session)
            session.commit()
        return self.finish_dossier_revision(bundle, committed, prepared["scope"], _journal_actor=_journal_actor)

    def write_dossier_revision(
        self, bundle: Mapping[str, Any], prepared: Mapping[str, Any], *, session: Any,
    ) -> MemoryCategory:
        store = self._get_database()
        scope = prepared["scope"]
        dossier = prepared["dossier"]
        description, prose = prepared["description"], prepared["prose"]
        add_ids, remove_ids = prepared["add_ids"], prepared["remove_ids"]
        cleanup_ids, cited_ids = prepared["cleanup_ids"], prepared["cited_ids"]
        embedding = prepared["embedding"]
        _allow_empty_text = prepared["allow_empty_text"]
        current = store.memory_category_repo.list_categories(scope, session=session).get(dossier.id)
        if current is None or current.kind not in DOSSIER_KINDS:
            raise DossierRevisionStaleError("Dossier revision target changed")
        relations = [
            relation
            for relation in store.category_item_repo.list_relations(scope, session=session)
            if relation.category_id == current.id
        ]
        linked_items, linked_inactive_ids = _load_linked_items(
            store,
            relations,
            scope,
            session=session,
        )

        shown_tokens = list(bundle["shown_item_tokens"])
        expected_inactive_ids = set(bundle["shown_inactive_item_ids"])
        if bundle.get("narrow_stale_validation"):
            validation_ids = add_ids | cited_ids | cleanup_ids
            shown_tokens = [token for token in shown_tokens if token[0] in validation_ids]
            expected_inactive_ids &= validation_ids
        shown_ids = {token[0] for token in shown_tokens}
        shown_items = store.memory_item_repo.list_items_by_ids(
            shown_ids,
            scope,
            include_superseded=True,
            include_merged=True,
            session=session,
        )
        active_shown_ids = set(
            store.memory_item_repo.list_items_by_ids(shown_ids, scope, session=session)
        )
        current_shown_tokens = sorted(
            (item.id, item.updated_at, item.memory_ref, item.merged_into)
            for item in shown_items.values()
        )
        current_relation_tokens = sorted(
            (relation.id, relation.created_at, relation.updated_at, relation.reviewed_at, relation.atomic_pending) for relation in relations
        )
        stale = (
            current.updated_at != bundle["category_updated_at"]
            or current_relation_tokens != list(bundle["relation_tokens"])
            or linked_inactive_ids != set(bundle["linked_inactive_item_ids"])
            or current_shown_tokens != shown_tokens
            or shown_ids - active_shown_ids != expected_inactive_ids
        )
        if not stale and "change_tokens" in bundle:
            roots = {item.id for key in ("cited_items", "pending_items", "cleanup_items") for item in bundle[key]}
            lineage = _DossierLineage(store, scope, {mid: shown_items[mid] for mid in roots}, session=session)
            stale = sorted(lineage.changes(roots, set()).items()) != bundle["change_tokens"]
        if stale:
            raise DossierRevisionStaleError("Dossier revision snapshot changed")

        excluded_inactive_ids = linked_inactive_ids & set(bundle.get("excluded_review_item_ids", ()))
        if cleanup_ids != linked_inactive_ids - excluded_inactive_ids:
            raise ValueError("Dossier cleanup decisions do not match inactive memberships")
        linked_active_ids = set(linked_items) - linked_inactive_ids
        removable_ids = (linked_active_ids | set(bundle["cited_unlinked_item_ids"])) & active_shown_ids
        if not remove_ids <= (shown_ids & removable_ids):
            raise ValueError("Dossier removal includes an unshown or inactive membership")
        allowed_add_ids = {
            item.id for item in bundle["candidate_items"]
        } | set(bundle["cited_unlinked_item_ids"]) | (shown_ids & linked_active_ids)
        if not add_ids <= allowed_add_ids:
            raise ValueError("Dossier addition includes an unshown candidate")
        if add_ids & remove_ids:
            raise ValueError("Dossier memory cannot be both added and removed")

        resulting_members = (set(linked_items) | add_ids) - remove_ids - cleanup_ids
        shown_by_ref = {
            item.memory_ref: item.id
            for item in shown_items.values()
            if item.memory_ref is not None
        }
        try:
            prose_cited_ids = {
                shown_by_ref[memory_ref] for memory_ref in self.extract_memory_refs(prose)
            }
        except KeyError as exc:
            raise ValueError("Dossier prose cites a memory outside review context") from exc
        if prose_cited_ids != cited_ids:
            raise ValueError("Dossier citations changed after generation")
        if not cited_ids <= resulting_members:
            raise ValueError("Dossier prose cites a removed or unlinked memory")
        active_members = store.memory_item_repo.list_items_by_ids(
            resulting_members,
            scope,
            session=session,
        )
        # Retained historical citations may attach, but stay unreviewed until import.
        deferred_cited_ids = (
            (shown_ids - active_shown_ids) & set(bundle.get("excluded_review_item_ids", ()))
            & set(bundle["cited_unlinked_item_ids"]) & cited_ids
        )
        if set(active_members) != resulting_members - excluded_inactive_ids - deferred_cited_ids:
            raise ValueError("Dossier result contains an inactive or wrong-scope memory")
        if resulting_members and not prose.strip():
            raise ValueError("A dossier with members requires nonblank prose")

        for item_id in remove_ids | cleanup_ids:
            store.category_item_repo.unlink_item_category(
                item_id,
                current.id,
                scope,
                session=session,
            )
        for item_id in add_ids:
            store.category_item_repo.link_item_category(
                item_id,
                current.id,
                scope,
                session=session,
            )

        final_items = store.memory_item_repo.list_items_by_ids(
            resulting_members,
            scope,
            session=session,
        )
        last_evidence_at = (
            max((_item_time(item) for item in final_items.values()), default=None)
        )
        completed_at = datetime.now(UTC)
        store.category_item_repo.mark_reviewed(
            current.id,
            ({item.id for item in bundle["pending_items"]} | add_ids | set(bundle.get("reviewed_change_item_ids", ())))
            - set(bundle.get("excluded_review_item_ids", ())),
            scope,
            reviewed_at=completed_at,
            session=session,
        )
        description_changed = (bool(resulting_members) or _allow_empty_text) and description != current.description
        prose_changed = prose != str(current.summary or "")
        update: dict[str, Any] = {
            "category_id": current.id,
            "last_evidence_at": last_evidence_at,
            "last_revised_at": completed_at,
            "where": scope,
            "session": session,
        }
        if description_changed:
            update.update(
                description=description,
                previous_description=current.description,
                embedding=embedding,
            )
        if prose_changed:
            update.update(summary=prose)
            if current.summary is not None:
                update["previous_summary"] = current.summary
        committed = store.memory_category_repo.update_category(**update)
        return committed

    def finish_dossier_revision(
        self, bundle: Mapping[str, Any], committed: MemoryCategory, where: Mapping[str, Any],
        *, _journal_actor: str = "dossier_revision",
    ) -> MemoryCategory:
        scope = _scope(where)
        prose_before = str(bundle["dossier"].summary or "")
        prose_changed = str(committed.summary or "") != prose_before
        if prose_changed:
            try:
                append_category_summary_journal(
                    category_id=committed.id,
                    summary_before=prose_before,
                    summary_after=str(committed.summary or ""),
                    scope=scope,
                    edited_by=_journal_actor,
                )
            except Exception:
                logger.exception("Failed to journal committed dossier revision %s", committed.id)
        return committed

    async def prepare_anchor_revision_apply(
        self,
        bundle: Mapping[str, Any],
        decision: Mapping[str, Any],
        where: Mapping[str, Any],
        *,
        embedding_client: Any | None = None,
    ) -> dict[str, Any]:
        anchor = bundle.get("dossier")
        if not isinstance(anchor, MemoryCategory) or anchor.anchor_role not in {"soul", "user"}:
            raise ValueError("Anchor revision bundle has no dossier anchor")
        if decision.get("anchor_role") != anchor.anchor_role:
            raise ValueError("Anchor revision role does not match bundle")
        return await self.prepare_dossier_revision_apply(
            bundle,
            decision,
            where,
            embedding_client=embedding_client,
            _allow_empty_text=True,
        )

    def list_active_dossiers(self, where: Mapping[str, Any]) -> list[MemoryCategory]:
        scope = _scope(where)
        store = self._get_database()
        anchors = store.memory_category_repo.list_anchor_categories(scope)
        _validate_anchors(anchors, self._expected_anchor_names(scope))
        categories = list(anchors.values()) + [
            category for kind in DOSSIER_KINDS
            for category in store.memory_category_repo.list_categories_by_activity(scope, kind=kind)
        ]
        return select_active_dossiers(categories, self.memorize_config.active_dossiers_per_kind)

    def list_inactive_dossiers(self, where: Mapping[str, Any]) -> list[MemoryCategory]:
        scope = _scope(where)
        store = self._get_database()
        active_ids = {category.id for category in self.list_active_dossiers(scope)}
        inactive = [
            category
            for category in store.memory_category_repo.list_categories(scope).values()
            if category.kind in DOSSIER_KINDS and category.anchor_role is None and category.id not in active_ids
        ]
        return sorted(inactive, key=_activity_key)

    def build_dossier_index(
        self,
        where: Mapping[str, Any],
        *,
        dossiers: Sequence[MemoryCategory] | None = None,
    ) -> str:
        rows = list(dossiers) if dossiers is not None else self.list_active_dossiers(where)
        return render_dossier_index(rows)

    def require_dossier_cutover_ready(self, where: Mapping[str, Any]) -> None:
        scope = _scope(where)
        store = self._get_database()
        memories = store.memory_item_repo.list_items(scope, include_embeddings=False)
        categories = store.memory_category_repo.list_categories(scope)
        relations = store.category_item_repo.list_relations(scope)
        if not memories and not categories and not relations:
            return

        refs = [item.memory_ref for item in memories.values()]
        if any(isinstance(ref, bool) or not isinstance(ref, int) or ref < 1 for ref in refs):
            raise ValueError("Dossier cutover requires a positive [M#] reference on every active memory")
        if len(refs) != len(set(refs)):
            raise ValueError("Dossier cutover requires unique [M#] references within the scope")

        invalid_kind = next((category for category in categories.values() if category.kind not in DOSSIER_KINDS), None)
        if invalid_kind is not None:
            raise ValueError(f"Dossier cutover found invalid kind on category: {invalid_kind.name}")
        anchor_rows = [category for category in categories.values() if category.anchor_role is not None]
        if sorted(category.anchor_role for category in anchor_rows) != ["soul", "user"]:
            raise ValueError("Dossier cutover requires exactly one soul anchor and one user anchor")
        anchors = {cast(str, category.anchor_role): category for category in anchor_rows}
        _validate_anchors(anchors, self._expected_anchor_names(scope))

        related_items = store.memory_item_repo.list_items_by_ids(
            {relation.item_id for relation in relations},
            scope,
            include_superseded=True,
            include_merged=True,
        )
        for relation in relations:
            if relation.category_id not in categories or relation.item_id not in related_items:
                raise ValueError(f"Dossier cutover found dangling or cross-scope relation: {relation.id}")

    async def select_memorize_dossier_context(
        self,
        episodes: Sequence[Mapping[str, Any]],
        where: Mapping[str, Any],
        *,
        narrative_self: str | None,
        embedding_client: Any | None = None,
    ) -> dict[str, Any]:
        scope = _scope(where)
        if not episodes:
            raise ValueError("Memorize dossier context requires at least one episode")

        episode_texts: list[str] = []
        for episode in episodes:
            if not isinstance(episode, Mapping):
                raise ValueError("Each episode must be a mapping")
            title = episode.get("title")
            summary = episode.get("summary")
            if not isinstance(title, str) or not title.strip():
                raise ValueError("Each episode requires a nonblank title")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError("Each episode requires a nonblank summary")
            episode_texts.append(category_identity_text(title, summary))

        anchors = await self.ensure_dossier_anchors(scope, embedding_client=embedding_client)
        client = embedding_client or self._select_embedding_client(
            {"operation": "dossier", "step_id": "memorize_context"}
        )
        raw_embeddings = await client.embed(episode_texts)
        if len(raw_embeddings) != len(episode_texts):
            raise ValueError("Episode embedding response count does not match input")
        query_embeddings = [
            _embedding_vector(raw, label=f"episode {index + 1}")
            for index, raw in enumerate(raw_embeddings)
        ]

        store = self._get_database()
        active = self.list_active_dossiers(scope)
        anchor_ids = {category.id for category in anchors.values()}
        active_candidates = [category for category in active if category.id not in anchor_ids]
        active_by_id = {category.id: category for category in active_candidates}
        active_ids = {category.id for category in active}
        inactive = sorted(
            [
                category
                for category in store.memory_category_repo.list_categories(scope).values()
                if category.kind in DOSSIER_KINDS
                and category.anchor_role is None
                and category.id not in active_ids
            ],
            key=_activity_key,
        )

        relevant: list[MemoryCategory] = []
        selected_ids: set[str] = set()
        for query in query_embeddings:
            identity = await self.search_dossiers(
                query,
                where=scope,
                view="identity",
                activity="active",
                limit=RELEVANT_DOSSIERS_PER_EPISODE,
                min_score=-1.0,
                categories=active_candidates,
            )
            content = await self.search_dossiers(
                query,
                where=scope,
                view="content",
                activity="active",
                limit=RELEVANT_DOSSIERS_PER_EPISODE,
                min_score=-1.0,
                embedding_client=client,
                categories=active_candidates,
            )
            ranked = reciprocal_rank_fusion(
                [(category.id, score) for category, score in identity],
                [(category.id, score) for category, score in content],
            )
            for category_id, _score in ranked[:RELEVANT_DOSSIERS_PER_EPISODE]:
                if category_id not in selected_ids:
                    relevant.append(active_by_id[category_id])
                    selected_ids.add(category_id)

        inactive_by_id = {category.id: category for category in inactive}
        inactive_rankings: list[list[tuple[str, float]]] = []
        for query in query_embeddings:
            hits = await self.search_dossiers(
                query,
                where=scope,
                view="identity",
                activity="inactive",
                limit=10,
                min_score=-1.0,
                categories=inactive,
            )
            inactive_rankings.append([(category.id, score) for category, score in hits])
        inactive_ids = [
            category_id
            for category_id, _score in reciprocal_rank_fusion(*inactive_rankings)[:10]
        ]

        category_lines = [f"- {_render_index_field(category.name)}" for category in active_candidates]
        category_lines.extend(
            _render_dossier_index_line(inactive_by_id[category_id]) for category_id in inactive_ids
        )
        narrative = (
            narrative_self.strip()
            if isinstance(narrative_self, str) and narrative_self.strip()
            else None
        )
        return {
            "categories_str": "\n".join(category_lines),
            "dossier_index": self.build_dossier_index(scope, dossiers=active),
            "narrative_self": narrative,
            "anchor_dossiers": [anchors[role] for role in ("soul", "user")],
            "relevant_dossiers": relevant,
        }

    async def search_dossiers(
        self,
        query_embedding: Sequence[float],
        *,
        where: Mapping[str, Any],
        view: Literal["identity", "content"],
        activity: Literal["active", "inactive", "all"],
        limit: int,
        min_score: float,
        embedding_client: Any | None = None,
        categories: Sequence[MemoryCategory] | None = None,
    ) -> list[tuple[MemoryCategory, float]]:
        if view not in {"identity", "content"}:
            raise ValueError(f"Unknown dossier search view: {view}")
        if activity not in {"active", "inactive", "all"}:
            raise ValueError(f"Unknown dossier activity set: {activity}")
        if view == "content" and activity != "active":
            raise ValueError("Dossier content search is limited to active dossiers")
        if limit < 1:
            raise ValueError("Dossier search limit must be positive")
        if not math.isfinite(min_score) or not -1.0 <= min_score <= 1.0:
            raise ValueError("Dossier search min_score must be between -1 and 1")

        query = _embedding_vector(query_embedding, label="query")
        scope = _scope(where)
        search_categories = list(categories) if categories is not None else None
        if search_categories is None:
            store = self._get_database()
            if activity == "active":
                search_categories = self.list_active_dossiers(scope)
            elif activity == "inactive":
                search_categories = self.list_inactive_dossiers(scope)
            else:
                search_categories = [
                    category
                    for category in store.memory_category_repo.list_categories(scope).values()
                    if category.kind in DOSSIER_KINDS
                ]
        if not search_categories:
            return []

        corpus: list[tuple[str, list[float]]] = []
        if view == "identity":
            for category in search_categories:
                if category.embedding is None:
                    raise ValueError(f"Dossier {category.id} is missing its identity embedding")
                corpus.append((category.id, _embedding_vector(category.embedding, label=f"dossier {category.id}")))
        else:
            cache = self._dossier_content_embedding_cache
            missing: list[tuple[str, str]] = []
            for category in search_categories:
                text = _content_text(category)
                cached = cache.get(category.id)
                if cached is None or cached[0] != text:
                    missing.append((category.id, text))
            if missing:
                client = embedding_client or self._select_embedding_client(
                    {"operation": "dossier", "step_id": "content_embedding"}
                )
                raw_embeddings = await client.embed([text for _, text in missing])
                if len(raw_embeddings) != len(missing):
                    raise ValueError("Dossier content embedding response count does not match input")
                for (category_id, text), raw_embedding in zip(missing, raw_embeddings, strict=True):
                    cache[category_id] = (
                        text,
                        _embedding_vector(raw_embedding, label=f"dossier {category_id} content"),
                    )
            corpus = [(category.id, cache[category.id][1]) for category in search_categories]

        wrong_dimension = [category_id for category_id, vector in corpus if len(vector) != len(query)]
        if wrong_dimension:
            raise ValueError(
                f"Dossier embedding dimension mismatch for: {', '.join(sorted(wrong_dimension))}"
            )

        category_by_id = {
            category.id: (
                category.model_copy(
                    update={
                        "summary": None,
                        "previous_description": None,
                        "approved_description": None,
                        "previous_summary": None,
                        "approved_summary": None,
                    }
                )
                if view == "identity"
                else category
            )
            for category in search_categories
        }
        scored = cosine_topk(query, corpus, k=len(corpus))
        results = [
            (category_by_id[category_id], score)
            for category_id, score in scored
            if score >= min_score
        ]
        results.sort(key=lambda hit: (-hit[1], hit[0].name.casefold(), hit[0].id))
        return results[:limit]

    @staticmethod
    def format_memory_ref(value: int | MemoryItem) -> str:
        memory_ref = value.memory_ref if isinstance(value, MemoryItem) else value
        if isinstance(memory_ref, bool) or not isinstance(memory_ref, int) or memory_ref < 1:
            raise ValueError("Memory reference must be a positive integer")
        return f"[M{memory_ref}]"

    @staticmethod
    def parse_memory_ref(value: str) -> int:
        match = MEMORY_REF_PATTERN.fullmatch(value)
        if match is None:
            raise ValueError(f"Invalid memory reference: {value}")
        return int(match.group(0)[2:-1])

    def resolve_memory_ref(self, value: int | str, where: Mapping[str, Any]) -> MemoryItem:
        if isinstance(value, str):
            memory_ref = self.parse_memory_ref(value)
        else:
            self.format_memory_ref(value)
            memory_ref = value
        scope = _scope(where)
        item = self._get_database().memory_item_repo.get_item_by_memory_ref(memory_ref, scope)
        if item is None:
            raise KeyError(f"Memory reference [M{memory_ref}] not found in scope")
        return item


__all__ = ["DossierMixin", "DossierRevisionStaleError"]
