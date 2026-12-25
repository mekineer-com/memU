from __future__ import annotations

import re
from collections.abc import Collection


_START = r"(?:[A-Za-z_:]|[^\x00-\x7f])"
_NAME = _START + r"(?:[A-Za-z0-9_.:-]|[^\x00-\x7f])*"
# Shield opaque XML and tag candidates; the caller's parser validates grammar.
XML_TOKEN = re.compile(
    r"(?P<opaque><!\[CDATA\[.*?\]\]>|<!--.*?-->|<\?.*?\?>)"
    rf"""|(?P<tag></?{_NAME}(?=[\s/>])(?:[^<>"']|"[^"]*"|'[^']*')*>)"""
    rf"""|(?P<damaged></?{_NAME}(?=\s+{_NAME}\s*=|[/=>]|[!?"'][^<>]*>)[^<>]*)"""
    rf"|(?P<bare>&(?!{_NAME};|#[^;\s<&]*;)|<)",
    re.DOTALL,
)


def xml_fragment(raw: str, root_tag: str) -> str:
    """Isolate the first complete element, ignoring prose outside the reply."""
    text = str(raw or "").strip()
    start, depth = None, 0
    for match in XML_TOKEN.finditer(text):
        if match.lastgroup != "tag":
            continue
        token = match.group(0)
        name = token.lstrip("</").split(None, 1)[0].rstrip("/>")
        if name != root_tag or (start is None and token.startswith("</")):
            continue
        if start is None:
            start = match.start()
        depth += -1 if token.startswith("</") else 0 if token.endswith("/>") else 1
        if depth == 0:
            return text[start:match.end()]
    raise ValueError(f"Missing <{root_tag}> root")


def has_xml_comments_or_instructions(text: str) -> bool:
    """CDATA is literal prose, not a comment or processing instruction."""
    return any(
        token.lastgroup == "opaque" and token.group(0).startswith(("<!--", "<?"))
        for token in XML_TOKEN.finditer(text)
    )


def escape_xml_prose(text: str, prose_tags: Collection[str]) -> str:
    """Escape bare punctuation in prose, leaving markup and entities to validation."""
    prose_depth = 0

    def escape_prose(match: re.Match[str]) -> str:
        nonlocal prose_depth
        token = match.group(0)
        if match.lastgroup == "tag":
            name = token.lstrip("</").split(None, 1)[0].rstrip("/>")
            if name in prose_tags:
                prose_depth += -1 if token.startswith("</") else 0 if token.endswith("/>") else 1
        elif match.lastgroup == "bare" and prose_depth > 0:
            if token == "&":
                return "&amp;"
            if text[match.end():match.end() + 1] not in {"/", "!", "?"}:
                return "&lt;"
        return token

    return XML_TOKEN.sub(escape_prose, text)
