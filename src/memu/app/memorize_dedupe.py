from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from graphlib import TopologicalSorter
from typing import Any

from defusedxml import ElementTree

from memu.app.dossier import DossierMixin
from memu.app.dossier_revision import estimate_prompt_tokens
from memu.app.memorize_speakers import _sanitize_prompt_label
from memu.database.models import MemoryItem, Triple
from memu.prompts import DEFAULT_MEMORY_TYPES, compare_memories
from memu.utils.xml import xml_fragment

_ATTRIBUTES = {
    "merged_into": ("duplicate", "keep"),
    "superseded_by": ("wrong", "correct"),
    "evolved_into": ("earlier", "later"),
    "conflicts_with": ("between", "and"),
    "part_of": ("memory", "episode"),
}
_Connection = tuple[str, str, str]


def _is_merged_item(item: Any) -> bool:
    merged_into = getattr(item, "merged_into", None)
    return isinstance(merged_into, str) and merged_into.strip() != ""


def _dedupe_speaker_id(item: Any) -> str | None:
    raw = getattr(item, "speaker_id", None)
    if not isinstance(raw, str):
        return None
    value = raw.strip()
    return value or None


def _cited_memory_refs(store: Any, scope: Mapping[str, Any], *, session: Any | None = None) -> set[int]:
    return {
        ref
        for category in store.memory_category_repo.list_categories(scope, session=session).values()
        for ref in DossierMixin.extract_memory_refs(category.summary or "")
    }


def _comparison_set(
    state: dict[str, Any], scope: dict[str, str],
) -> tuple[dict[str, MemoryItem], dict[str, list[str]]]:
    repo = state["store"].memory_item_repo
    ids = {item.id for item in state["items"]}
    ordinary = {**scope, "memory_type__in": [*DEFAULT_MEMORY_TYPES, "episode"]}
    new = repo.list_items_by_ids(ids, ordinary, include_embeddings=True)
    past_where = {**ordinary, "id__not_in": ids}
    matches = {}
    for item in new.values():
        if not item.embedding or not any(item.embedding):
            raise ValueError("Compare requires a nonzero memory embedding")
        hits = repo.vector_search_items(query_vec=item.embedding, top_k=3, where=past_where)
        matches[item.id] = [hit_id for hit_id, _ in hits]
    past = repo.list_items_by_ids({mid for group in matches.values() for mid in group}, past_where)
    return {**new, **past}, matches


def _render_memories(items: dict[str, MemoryItem], matches: dict[str, list[str]]) -> str:
    lines = []
    for item in sorted(items.values(), key=lambda row: (row.id not in matches, row.memory_ref or 0)):
        mid = item.id
        ref = DossierMixin.format_memory_ref(item)
        label = "New" if mid in matches else "Past"
        day = item.happened_at.date().isoformat() if item.happened_at else "date unknown"
        source = item.source_role or "unknown"
        if item.speaker_label:
            source += f" ({_sanitize_prompt_label(item.speaker_label)})"
        line = f"{ref} {label} | {day} | {item.memory_type} | {source} | {item.summary}"
        refs = [DossierMixin.format_memory_ref(items[m]) for m in matches.get(mid, ()) if m in items]
        if refs:
            line += " Matches: " + ", ".join(refs)
        lines.append(line)
    return "\n".join(lines)


def _parse_connections(
    raw: str, items: dict[str, MemoryItem], matches: dict[str, list[str]],
) -> list[_Connection]:
    try:
        root = ElementTree.fromstring(xml_fragment(raw, "connections"), forbid_dtd=True)
    except (ValueError, ElementTree.ParseError) as exc:
        raise ValueError("Unreadable Compare response") from exc
    if root.tag != "connections" or root.attrib or (root.text or "").strip() or any(
        (node.tail or "").strip() for node in root
    ):
        raise ValueError("Expected a Compare connections document")
    by_ref = {DossierMixin.format_memory_ref(item): item for item in items.values()}
    pairs: dict[frozenset[str], set[_Connection]] = defaultdict(set)
    readable = not len(root)
    for node in root:
        attrs = _ATTRIBUTES.get(node.tag)
        if not attrs or node.attrib.keys() != set(attrs) or len(node) or (node.text or "").strip():
            continue
        readable = True
        left, right = (by_ref.get(node.attrib[key]) for key in attrs)
        if left is None or right is None or left.id == right.id:
            continue
        a, b = left.id, right.id
        both_new = a in matches and b in matches
        if not (both_new or b in matches.get(a, ()) or a in matches.get(b, ())):
            continue
        if node.tag == "part_of":
            if not both_new or left.memory_type not in DEFAULT_MEMORY_TYPES or right.memory_type != "episode":
                continue
        if node.tag == "merged_into" and "episode" in (left.memory_type, right.memory_type):
            continue
        if node.tag == "superseded_by" and left.memory_type == "episode":
            continue
        if node.tag == "conflicts_with":
            a, b = sorted((a, b))
        pairs[frozenset((a, b))].add((a, node.tag, b))

    if not readable:
        raise ValueError("Unreadable Compare decisions")
    # Contradictory directions or predicates invalidate this pair, not the reply.
    return [next(iter(options)) for options in pairs.values() if len(options) == 1]


async def _compare(
    state: dict[str, Any], scope: dict[str, str], items: dict[str, MemoryItem], matches: dict[str, list[str]],
    select_chat_client: Callable[..., Any], profile: str, input_budget: int | None,
) -> list[_Connection]:
    conversation = state["compare_conversation"]
    if not conversation or not conversation.strip():
        raise ValueError("Compare requires the saved conversation or caption")
    system = compare_memories.SYSTEM_PROMPT.format(
        soul_name=scope["soul_id"], user_name=state.get("user_name") or scope["user_id"],
    )
    prompt = compare_memories.USER_PROMPT.format(
        narrative_self=state.get("soul_card") or "", conversation=conversation,
        memories=_render_memories(items, matches),
    )
    limit = input_budget if input_budget is not None else 100_000
    if estimate_prompt_tokens(system + "\n" + prompt) > limit:
        raise ValueError(f"Compare prompt exceeds model input budget ({limit} tokens)")
    client = select_chat_client(
        {"operation": "memorize", "step_id": "compare_memories", "enforce_input_budget": input_budget is not None},
        profile=profile,
    )
    raw = await client.chat(prompt, system_prompt=system)
    return _parse_connections(str(raw or ""), items, matches)


def _apply_connections(
    store: Any, scope: dict[str, str], session: Any, items: dict[str, MemoryItem], pairs: list[_Connection],
) -> set[str]:
    fresh = store.memory_item_repo.list_items_by_ids(
        {mid for a, _, b in pairs for mid in (a, b)}, where=scope, session=session,
    )
    unchanged = {mid for mid, item in fresh.items() if item.updated_at == items[mid].updated_at}
    pairs = [(a, tag, b) for a, tag, b in pairs if a in unchanged and b in unchanged]
    cited = _cited_memory_refs(store, scope, session=session) if any(
        tag == "merged_into" for _, tag, _ in pairs
    ) else set()
    corrections = {}
    keepers = defaultdict(set)
    links = []
    for a, tag, b in pairs:
        if tag == "superseded_by":
            corrections.setdefault(a, b)
        elif tag == "merged_into":
            if fresh[a].memory_ref in cited:
                if fresh[b].memory_ref in cited:
                    continue
                a, b = b, a
            keepers[a].add(b)
        else:
            links.append((a, tag, b))

    def save(a: str, tag: str, b: str) -> None:
        store.triple_repo.add(
            Triple(
                subject_id=a, subject_kind="memory", predicate=tag, object_id=b, object_kind="memory",
                source_memory_id=a if tag == "part_of" else b,
                properties={"source": "compare"} if tag == "evolved_into" else {},
            ),
            user_data=scope, session=session,
        )

    # The first correction wins over merges. Correction cycles have no surviving claim.
    successors = {a: {b} for a, b in corrections.items()}
    retired = set()
    progression = defaultdict(set)
    for a, b in corrections.items():
        if _reaches(successors, b, a):
            continue
        save(a, "superseded_by", b)
        retired.add(a)
        # Proposed links can still name either side of a corrected endpoint.
        progression[a].add(b)
        progression[b].add(a)

    keepers = {a: targets for a, targets in keepers.items() if a not in corrections and len(targets) == 1}
    if keepers or any(tag == "evolved_into" for _, tag, _ in links):
        for a, _, b in store.triple_repo.resolved_memory_edges(["evolved_into"], scope, session=session):
            progression[a].add(b)
    for a, tag, b in links:
        if tag == "evolved_into":
            if _reaches(progression, b, a):
                continue
            progression[a].add(b)
        save(a, tag, b)

    if keepers:
        merges = {}
        order = TopologicalSorter()
        for a, targets in keepers.items():
            b, = targets
            if _reaches(keepers, b, a):
                continue
            # Apply A -> B before B -> C so transferred dossier evidence is rechecked.
            merges[a] = b
            order.add(b, a)
        for redundant_id in order.static_order():
            if redundant_id not in merges:
                continue
            survivor_id = merges[redundant_id]
            if survivor_id in retired or _reaches(progression, redundant_id, survivor_id) or _reaches(
                progression, survivor_id, redundant_id,
            ):
                continue
            if store.memory_item_repo.merge_candidates_conflict(
                redundant_id, survivor_id, where=scope, session=session,
            ):
                continue
            store.memory_item_repo.update_item(item_id=redundant_id, merged_into=survivor_id, session=session)
            retired.add(redundant_id)
            progression[redundant_id].add(survivor_id)
            progression[survivor_id].add(redundant_id)
    return retired


def _reaches(edges: dict[str, set[str]], start: str, end: str) -> bool:
    pending, seen = {start}, set()
    while pending:
        mid = pending.pop()
        if mid == end:
            return True
        seen.add(mid)
        pending.update(edges.get(mid, set()) - seen)
    return False


async def _memorize_dedupe_merge(
    state: dict[str, Any],
    step_context: Any,
    *,
    select_chat_client: Callable[..., Any],
    profile: str,
    input_budget: int | None,
) -> dict[str, Any]:
    from memu.app.memorize_persistence import _sqlite_write_session

    user = state.get("user") or {}
    scope = {key: str(user.get(key) or "").strip() for key in ("user_id", "soul_id")}
    pairs = []
    if state.get("items") and all(scope.values()):
        items, matches = _comparison_set(state, scope)
        if len(items) >= 2:
            pairs = await _compare(state, scope, items, matches, select_chat_client, profile, input_budget)
    on_complete = state.get("on_dedupe_complete")
    if not pairs and on_complete is None:
        return state
    store = state["store"]
    session_cm = _sqlite_write_session(store)
    if session_cm is None:
        raise RuntimeError("Compare requires SQLite")
    with session_cm as session:
        session.connection().exec_driver_sql("BEGIN IMMEDIATE")
        retired = _apply_connections(store, scope, session, items, pairs) if pairs else set()
        if on_complete is not None:
            on_complete(session)
        session.commit()

    if retired:
        state["items"] = [item for item in state["items"] if item.id not in retired]
        state["relations"] = [rel for rel in state.get("relations") or [] if rel.item_id not in retired]
    return state
