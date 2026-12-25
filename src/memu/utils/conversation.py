from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time, timezone
from itertools import groupby
from typing import Any


def format_conversation_for_preprocess(raw_text: str) -> str:
    """
    Normalize a conversation into a line-based format suitable for LLM preprocessing prompts.

    Supported input formats:
    - A JSON list of messages: [{"role": "...", "content": "...", "created_at": "..."}]
    - A JSON dict with a "content" list: {"content": [ ...messages... ]}

    Output format:
    - One message per line
    - The display speaker is included in square brackets: "[user]" / "[soul]" etc.

    Notes:
    - This function expects conversation data to be JSON.
    - Newlines in message content are collapsed to spaces to keep one message per line.
    """
    stripped = (raw_text or "").strip()
    if not stripped:
        return ""

    parsed = _try_parse_json(stripped)
    if parsed is None:
        # Conversation inputs are expected to be JSON. If invalid, return original text.
        return raw_text
    messages = _extract_messages(parsed)
    if messages is None:
        return raw_text
    return format_chat_messages(
        messages,
        default_role="user",
        collapse_newlines=True,
        strip_output=False,
    )


def _try_parse_json(text: str) -> Any | None:
    if not text:
        return None
    if not (text.startswith("[") or text.startswith("{")):
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _extract_messages(payload: Any) -> list[dict[str, Any]] | None:
    if isinstance(payload, list):
        return [m for m in payload if isinstance(m, dict)]
    if isinstance(payload, dict):
        content = payload.get("content")
        if isinstance(content, list):
            return [m for m in content if isinstance(m, dict)]
    return None


def display_speaker_label(
    message: Mapping[str, Any],
    *,
    soul_name: str | None = None,
    default_role: str = "unknown",
) -> str:
    explicit = str(message.get("name") or message.get("speaker") or "").strip()
    if explicit:
        return explicit
    role_value = str(message.get("role") or default_role).strip().lower() or default_role
    if role_value == "assistant":
        return str(soul_name or "").strip() or "soul"
    return role_value or default_role


def _extract_text_content(content: Any, *, collapse_newlines: bool = False, strip_content: bool = True) -> str:
    if isinstance(content, dict):
        text = content.get("text", "")
    elif isinstance(content, str):
        text = content
    else:
        text = "" if content is None else str(content)
    raw = str(text)
    if collapse_newlines:
        # Keep preprocessor inputs one-line so message index parsing stays stable.
        raw = " ".join(raw.splitlines())
    return raw.strip() if strip_content else raw


def format_speaker_message(
    message: Mapping[str, Any],
    *,
    soul_name: str | None = None,
    default_role: str = "unknown",
    separator: str = " ",
    collapse_newlines: bool = False,
    strip_content: bool = True,
) -> str:
    label = display_speaker_label(message, soul_name=soul_name, default_role=default_role)
    label = _extract_text_content(label, collapse_newlines=True)
    content = _extract_text_content(message.get("content"), collapse_newlines=collapse_newlines, strip_content=strip_content)
    return f"[{label}]{separator}{content}"


_NUMERIC_LIKE_RE = re.compile(r"^[0-9+\-() .]+$")


def normalize_whatsapp_identifier(value: str) -> str:
    normalized = (
        str(value or "")
        .strip()
        .replace("+", "", 1)
        .split(":", 1)[0]
        .split("@", 1)[0]
    )
    if not normalized or "/" in normalized or "\\" in normalized:
        return ""
    if normalized in {".", ".."}:
        return ""
    return normalized


def _conversation_kind_and_key(conversation_id: str) -> tuple[str, str]:
    cid = str(conversation_id or "").strip()
    if cid.startswith("activity:dm:"):
        return ("activity_dm", cid[len("activity:dm:"):].strip())
    if cid.startswith("whatsapp:group:"):
        return ("whatsapp_group", cid[len("whatsapp:group:"):].strip())
    if cid.startswith("whatsapp:dm:"):
        return ("whatsapp_dm", cid[len("whatsapp:dm:"):].strip())
    if cid.startswith("chat:atomic-"):
        return ("atomic_dm", cid[len("chat:atomic-"):].strip() or "atomic")
    if cid.startswith("mentra:"):
        return ("mentra_dm", cid[len("mentra:"):].strip() or "Iris")
    if cid.startswith("replika:dm:"):
        return ("replika_dm", cid[len("replika:dm:"):].split(":", 1)[0].strip() or "Replika")
    if cid.startswith("import:dm:"):
        return ("import_dm", cid[len("import:dm:"):])
    if cid.startswith("sillytavern:"):
        return ("sillytavern_dm", cid[len("sillytavern:"):].strip() or "sillytavern")
    if cid.startswith("integrity:"):
        return ("sillytavern_dm", cid)
    if cid.startswith("chat:"):
        return ("sillytavern_dm", cid)
    if cid == "sillytavern":
        return ("sillytavern_dm", "sillytavern")
    return ("sillytavern_dm", cid or "sillytavern")


def _lookup_whatsapp_name(key: str, names: Mapping[str, str]) -> str:
    key_norm = normalize_whatsapp_identifier(key)
    candidates: list[str] = []
    seen: set[str] = set()

    def _push(candidate_key: str) -> None:
        value = str(names.get(candidate_key) or "").strip()
        if value and value not in seen:
            seen.add(value)
            candidates.append(value)

    if key:
        _push(key)
    if key_norm:
        _push(key_norm)
        _push(f"{key_norm}@s.whatsapp.net")
        _push(f"{key_norm}@lid")

    if not candidates:
        return ""

    def _score(name: str) -> tuple[int, int, int]:
        normalized_name = normalize_whatsapp_identifier(name)
        same_as_key = int(bool(key_norm) and normalized_name == key_norm)
        numeric_like = int(bool(_NUMERIC_LIKE_RE.fullmatch(name)))
        return (same_as_key, numeric_like, len(name))

    return min(candidates, key=_score)


def _conversation_heading(
    kind: str,
    key: str,
    names: Mapping[str, str] | None = None,
    chat_name: str | None = None,
) -> str:
    names = names or {}
    if kind == "whatsapp_group":
        pretty = _lookup_whatsapp_name(key, names) or str(chat_name or "").strip() or key or "group"
        return _extract_text_content(f"[group][{pretty}]", collapse_newlines=True)
    if kind == "whatsapp_dm":
        pretty = _lookup_whatsapp_name(key, names) or str(chat_name or "").strip() or key or "contact"
        return _extract_text_content(f"[dm][{pretty}]", collapse_newlines=True)
    if kind == "sillytavern_dm":
        pretty = (chat_name or "").strip() or key or "sillytavern"
        return _extract_text_content(f"[dm][{pretty}]", collapse_newlines=True)
    if kind == "atomic_dm":
        pretty = (chat_name or "").strip() or key or "Atomic"
        return _extract_text_content(f"[dm][{pretty}]", collapse_newlines=True)
    if kind == "mentra_dm":
        return "[dm][Iris]"
    if kind == "replika_dm":
        return _extract_text_content(f"[dm][{(chat_name or '').strip() or key or 'Replika'}]", collapse_newlines=True)
    if kind == "import_dm":
        return _extract_text_content(f"[dm][{(chat_name or '').strip() or key}]", collapse_newlines=True)
    return _extract_text_content(f"[dm][{key or 'sillytavern'}]", collapse_newlines=True)


def _conversation_section_title(kind: str) -> str:
    if kind.startswith("activity_"):
        return "My Activities:"
    if kind.startswith("sillytavern_"):
        return "My SillyTavern Conversations:"
    if kind.startswith("atomic_"):
        return "My Memory Map Conversations:"
    if kind.startswith("mentra_"):
        return "My Video Conversations:"
    if kind.startswith("replika_"):
        return "My Replika Conversation:"
    if kind.startswith("whatsapp_"):
        return "My WhatsApp Conversations:"
    return "My SillyTavern Conversations:"


def format_chat_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    soul_name: str | None = None,
    default_role: str = "unknown",
    separator: str = " ",
    collapse_newlines: bool = False,
    time_label_resolver: Callable[[Mapping[str, Any]], str | None] | None = None,
    blank_line_before_time_label: bool = False,
    strip_output: bool = True,
    strip_content: bool = True,
) -> str:
    lines: list[str] = []
    last_time_label: str | None = None
    for message in messages:
        if time_label_resolver is not None:
            time_label = time_label_resolver(message)
            if time_label and time_label != last_time_label:
                if blank_line_before_time_label and lines:
                    lines.append("")
                lines.append(f"--- {time_label} ---")
                last_time_label = time_label
        lines.append(
            format_speaker_message(
                message,
                soul_name=soul_name,
                default_role=default_role,
                separator=separator,
                collapse_newlines=collapse_newlines,
                strip_content=strip_content,
            )
        )
    rendered = "\n".join(lines)
    return rendered.strip() if strip_output else rendered


def _local_now(now: datetime | None = None) -> datetime:
    # Derive from UTC first so DST transitions on the host TZ never produce ambiguous times.
    anchor = now if isinstance(now, datetime) else datetime.now(timezone.utc).astimezone()
    if anchor.tzinfo is None:
        return anchor.replace(tzinfo=timezone.utc).astimezone()
    return anchor.astimezone()


def _elapsed_calendar_months(older: datetime, newer: datetime) -> int:
    months = ((newer.year - older.year) * 12) + (newer.month - older.month)
    if newer.day < older.day:
        months -= 1
    return max(0, months)


def memory_timestamp(day: date | None) -> datetime | None:
    if day is None:
        return None
    happened_at = datetime.combine(day, time.min)
    # SQLite rereads interpret event times in local time.
    try:
        happened_at.astimezone()
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("day cannot be represented in local time") from exc
    return happened_at


def parse_happened_at(raw: Any) -> datetime | None:
    parsed: datetime | None = None
    if isinstance(raw, datetime):
        parsed = raw
    elif isinstance(raw, (int, float)) and math.isfinite(raw):
        epoch = float(raw)
        if abs(epoch) > 1_000_000_000_000:
            epoch = epoch / 1000.0
        try:
            parsed = datetime.fromtimestamp(epoch)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(raw, str):
        text = str(raw or "").strip()
        if not text:
            return None
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            try:
                numeric = float(text)
            except ValueError:
                return None
            return parse_happened_at(numeric)
        normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    if parsed is None:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone()
    return parsed.replace(tzinfo=None)


def format_relative_time_label(happened_at: Any, *, now: datetime | None = None) -> str | None:
    happened = parse_happened_at(happened_at)
    if happened is None:
        return None
    anchor = _local_now(now)
    day_delta = (anchor.date() - happened.date()).days

    if day_delta >= 0:
        if day_delta == 0:
            return "today"
        if day_delta == 1:
            return "yesterday"
        if day_delta <= 6:
            return happened.strftime("%A")
        if day_delta <= 13:
            return f"last {happened.strftime('%A')}"
        if day_delta <= 29:
            weeks = max(1, day_delta // 7)
            return f"{weeks} week{'s' if weeks != 1 else ''} ago"
        months = _elapsed_calendar_months(happened, anchor)
        if months < 1:
            months = 1
        if months < 12:
            return f"{months} month{'s' if months != 1 else ''} ago"
        years = months // 12
        rem_months = months % 12
        if rem_months:
            return f"{years} year{'s' if years != 1 else ''}, {rem_months} month{'s' if rem_months != 1 else ''} ago"
        return f"{years} year{'s' if years != 1 else ''} ago"

    future_days = abs(day_delta)
    if future_days == 1:
        return "tomorrow"
    if future_days <= 6:
        return happened.strftime("%A")
    if future_days <= 13:
        return f"next {happened.strftime('%A')}"
    if future_days <= 29:
        weeks = max(1, future_days // 7)
        return f"in {weeks} week{'s' if weeks != 1 else ''}"
    months = _elapsed_calendar_months(anchor, happened)
    if months < 1:
        months = 1
    if months < 12:
        return f"in {months} month{'s' if months != 1 else ''}"
    years = months // 12
    rem_months = months % 12
    if rem_months:
        return f"in {years} year{'s' if years != 1 else ''}, {rem_months} month{'s' if rem_months != 1 else ''}"
    return f"in {years} year{'s' if years != 1 else ''}"


def format_dated_relative_time_label(happened_at: Any, *, now: datetime | None = None) -> str | None:
    happened = parse_happened_at(happened_at)
    relative = format_relative_time_label(happened, now=now) if happened is not None else None
    return f"{happened.date().isoformat()} ({relative})" if happened is not None and relative else None


def _mentra_user_source_label(message: Mapping[str, Any]) -> str | None:
    return {"glasses": "Smartglasses", "phone": "Phone", "bluetooth": "Phone", "bluetoothClassic": "Phone"}.get(
        message.get("mic_source")
    )


def format_grouped_chat_history(
    messages: Sequence[Mapping[str, Any]],
    *,
    background_context_rows: Sequence[Mapping[str, Any]] | None = None,
    whatsapp_names: Mapping[str, str] | None = None,
    time_label_resolver: Callable[[Any], str | None] | None = None,
    soul_name: str | None = None,
    current_conversation_id: str | None = None,
    current_chat_label: str | None = None,
    mark_current_chat: bool = True,
) -> str:
    by_conversation: dict[str, list[Mapping[str, Any]]] = {}
    for msg in messages:
        cid = str(msg.get("conversation_id") or "").strip() or "unknown"
        by_conversation.setdefault(cid, []).append(msg)
    summaries: dict[str, list[Mapping[str, Any]]] = {}
    for row in background_context_rows or []:
        if row.get("raw") is not True and not str(row.get("summary") or "").strip():
            continue
        cid = str(row.get("source_conversation_id") or row.get("conversation_id") or "").strip() or "unknown"
        by_conversation.setdefault(cid, [])
        if row.get("raw") is True:
            by_conversation[cid].append(row)
        else:
            summaries.setdefault(cid, []).append(row)
    if current_conversation_id is not None:
        by_conversation.setdefault(current_conversation_id, [])

    sections: dict[str, list[tuple[bool, str, str]]] = {}
    current_section: str | None = None
    for cid, rows in by_conversation.items():
        context_rows = summaries.get(cid, [])
        kind, key = _conversation_kind_and_key(cid)
        section_key = _conversation_section_title(kind)
        if kind == "import_dm":
            label = str((rows or context_rows)[0].get("app_label") or "").strip() if rows or context_rows else ""
            label = _extract_text_content(label, collapse_newlines=True)
            if not label:
                raise ValueError("Imported conversations require their chat-app label")
            section_key = f"My {label} Conversations:"
        entries = sections.setdefault(section_key, [])
        is_current = cid == current_conversation_id
        if is_current:
            current_section = section_key
        chat_name = ""
        for msg in reversed([*context_rows, *rows]):
            candidate = str(msg.get("chat_name") or "").strip()
            if candidate:
                chat_name = candidate
                break
        display_blocks = [(rows, context_rows)]
        if kind == "mentra_dm":
            display_blocks = [(list(group), []) for _, group in groupby(
                rows, key=lambda msg: str(msg.get("event_id") or "").rsplit(":", 1)[0],
            )]
            if context_rows:
                # Aggregate summaries have no recoverable sitting/source identity.
                display_blocks.insert(0, ([], context_rows))
            if not display_blocks:
                display_blocks = [([], [])]
        blocks: list[str] = []
        newest_ts = ""
        for block_index, (block_rows, block_context) in enumerate(display_blocks):
            heading = _conversation_heading(kind, key, whatsapp_names, chat_name or None)
            previous_source = None
            if kind == "mentra_dm":
                first_user = next((msg for msg in block_rows if msg.get("role") == "user"
                                   and msg.get("event_kind", "transcript") == "transcript"), {})
                if first_user.get("event_id") and (source_label := _mentra_user_source_label(first_user)):
                    heading = f"[dm][{source_label}]"
                    previous_source = source_label
            elif is_current:
                heading = _extract_text_content(current_chat_label, collapse_newlines=True) or heading
            block_is_current = is_current and block_index == len(display_blocks) - 1
            if block_is_current and mark_current_chat and not heading.endswith("\u2190 current chat"):
                heading += " \u2190 current chat"
            conv_lines: list[str] = [heading]
            if (block_rows or block_context) and kind in {"replika_dm", "import_dm"}:
                conv_lines.append(
                    "These conversations took place outside OpenAlma. "
                    f"Although presented as '{section_key.removesuffix(':')}', "
                    "I was speaking there without access to my OpenAlma memories or conversations."
                )
            conv_lines.extend(str(row["summary"]) for row in block_context)
            rendered_rows: list[dict[str, Any]] = []
            for msg in block_rows:
                ts = str(msg.get("received_at") or "")
                if ts > newest_ts:
                    newest_ts = ts
                role = str(msg.get("role") or "").strip()
                speaker = str(msg.get("speaker") or msg.get("name") or "").strip()
                content = str(msg.get("content") or "")
                if kind == "mentra_dm" and role == "user" and msg.get("event_kind", "transcript") == "transcript":
                    source_label = _mentra_user_source_label(msg)
                    if source_label and source_label != previous_source:
                        content = f"[{source_label}] {content}"
                    previous_source = source_label
                rendered_rows.append(
                    {
                        "role": role,
                        "speaker": speaker,
                        "content": content,
                        "received_at": msg.get("source_day") or msg.get("received_at"),
                    }
                )
            rendered = format_chat_messages(
                rendered_rows,
                soul_name=soul_name,
                default_role="unknown",
                strip_content=False,
                strip_output=False,
                time_label_resolver=(
                    (lambda item: time_label_resolver(item.get("received_at")))
                    if time_label_resolver is not None
                    else None
                ),
            )
            if rendered:
                conv_lines.append(rendered)
            elif block_is_current and not block_context:
                conv_lines.append("(none)")
            blocks.append("\n".join(conv_lines))
        entries.append((is_current, newest_ts, "\n\n".join(blocks)))

    lines: list[str] = []
    section_titles = sorted(
        sections,
        key=lambda title: (0 if title == "My Activities:" else 1),
    )
    if current_section is not None:
        section_titles.remove(current_section)
        section_titles.append(current_section)
    for section_title in section_titles:
        entries = sections[section_title]
        if not entries:
            continue
        entries.sort(key=lambda e: (e[0], e[1]))
        blocks = [block for _, _, block in entries]
        if lines:
            lines.append("")
        lines.append(section_title)
        lines.append("")
        lines.append("\n\n".join(blocks))
    return "\n".join(lines)


def conversation_message_indices(raw_text: str) -> list[int]:
    parsed = _try_parse_json((raw_text or "").strip())
    messages = _extract_messages(parsed)
    if messages is None:
        return []
    return list(range(len(messages)))
