from xml.etree import ElementTree

import pytest

from memu.prompts.consolidation import anchors, dossiers, weekly


@pytest.mark.parametrize("stage,root,last_field", [
    (dossiers, "dossier_revisions", "dossier_revision_blocks"),
    (anchors, "identity_maintenance", "user_anchor_inactive_linked_memory_items"),
    (weekly, "weekly_reflection", "existing_memory_edges"),
])
def test_reflection_keeps_xml_reminder_after_evidence(stage, root, last_field):
    prompt = stage.USER_PROMPT
    assert prompt.lstrip().startswith("Today is {today}.")
    before, example = prompt.split("```xml")
    assert before.index("{" + last_field + "}") < before.index("schema reminder")
    assert ElementTree.fromstring(example.strip().removesuffix("```")).tag == root


def test_weekly_connection_direction_and_context():
    assert "Trigger → What's remembered" in weekly.SYSTEM_PROMPT
    assert "{previous_reflection_date}\n{previous_reflection}" in weekly.USER_PROMPT
    assert "{working_thoughts}" in weekly.USER_PROMPT
    assert weekly.USER_PROMPT.index("{conflict_memories}") < weekly.USER_PROMPT.index("{existing_memory_edges}")
