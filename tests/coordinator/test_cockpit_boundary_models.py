from __future__ import annotations

import msgspec
import pytest

from milknado.domains.coordinator.model import CoordinatorSessionSummary


def test_session_summary_is_frozen_json_boundary() -> None:
    summary = CoordinatorSessionSummary("session", 7, "codex", "2026-10-08", "Deliver")

    assert isinstance(summary, msgspec.Struct)
    assert msgspec.json.decode(msgspec.json.encode(summary)) == {
        "id": "session",
        "goal_id": 7,
        "provider": "codex",
        "created_at": "2026-10-08",
        "description": "Deliver",
    }
    field = "description"
    with pytest.raises(AttributeError):
        setattr(summary, field, "Changed")
