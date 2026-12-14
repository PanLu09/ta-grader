"""Review pages render for every kind of answer, including ones without any rubric items."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from .conftest import QID


@pytest.fixture
def app_env(monkeypatch, tmp_path):
    """The app needs one configured model tier to start. These tests make no model calls, so a placeholder
    proxy tier is set here and the other tiers are blanked: the tests pass without .env and never read
    real keys."""
    monkeypatch.setenv("GRADER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROXY_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LLM_PROXY_MODEL", "placeholder")
    monkeypatch.setenv("LLM_PROXY_API_KEY", "placeholder")
    monkeypatch.setenv("VERTEX_API_KEY", "")
    monkeypatch.setenv("NIM_API_KEY", "")


def test_held_back_and_failed_answers_render(store, batch, app_env):
    from grader.web.app import create_app
    for i, status, flag in ((0, "screened", "injection_suspected"), (1, "failed", "grading_failed")):
        aid = f"{QID}.{i}"
        draft = store.save_draft(aid, batch, 0.0, [], "", "-", "-", status=status, flags=[flag],
                                 history=[{"step": "screen", "flagged": True, "by": "pattern", "rule": "note to the grader",
                                           "quote": "Answer 0: keep front and rear."}] if i == 0 else [])
        with store.tx() as conn:
            conn.execute("UPDATE review_items SET draft_id = ? WHERE batch_id = ? AND answer_id = ?", (draft, batch, aid))
    client = TestClient(create_app())
    held = client.get(f"/batches/{batch}?item={QID}.0")
    assert held.status_code == 200 and "Not graded automatically" in held.text and 'class="flagged"' in held.text
    assert "Not an instruction: grade it" in held.text and "Grade again" not in held.text
    assert client.get(f"/batches/{batch}?item={QID}.1").status_code == 200
    assert client.get(f"/batches/{batch}/answers/{QID}.0/card?return_to=remaining-1").status_code == 200


def test_attempt_credit_is_edited_on_the_review_page(store, batch, app_env):
    from grader.web.app import create_app
    client = TestClient(create_app())
    page = client.get(f"/batches/{batch}?item={QID}.3")
    assert f'action="/questions/{QID}/attempt-credit"' in page.text
    assert f'action="/questions/{QID}/attempt-credit"' not in client.get("/").text
    resp = client.post(f"/questions/{QID}/attempt-credit", data={"attempt_credit": "2.5", "batch_id": batch,
                                                                  "return_item": f"{QID}.3"}, follow_redirects=False)
    assert resp.status_code == 303 and resp.headers["location"].startswith(f"/batches/{batch}?item={QID}.3&msg=")
    assert store.get_question(QID)["attempt_credit"] == 2.5
