import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


def run_ui(data):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for frontend behavior tests")
    result = subprocess.run([node, str(Path(__file__).with_name("frontend_ask_harness.js"))],
                            input=json.dumps(data), text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("scenario", ["suggestion", "mobile", "actions", "first-send", "busy", "empty", "keyboard"])
def test_new_ui_actions_and_request_guards(scenario):
    run_ui({"scenario": scenario, "status": 200, "body": {"answer": "synthetic answer"}})


def test_destructive_actions_require_confirmation():
    run_ui({"scenario": "cancel", "confirm": False})


@pytest.mark.parametrize("scenario,status", [("usage", 200), ("usage-ask", 200), ("usage-ask", 503)])
def test_usage_panel_and_refresh(scenario, status):
    row = dict(input=100, output=20, total=120, requests=2, unknown_usage=1, unpriced=1, cost_usd="0.00014")
    data = dict(day=row, month=row, storage_ok=True, warning=True, warning_usd="0.0001",
                last=dict(at="2026-12-21", tokens=row, cost_usd="0.00014", failed=False,
                          limits={"remaining_tokens": "50"}))
    run_ui({"scenario": scenario, "usage": data, "body": data if scenario == "usage" else {"answer": "test"}, "status": status})


@pytest.mark.parametrize("requests", [0, 1])
def test_missing_period_measurements_are_not_rendered_as_zero(requests):
    row = dict(input=0, output=0, total=0, requests=requests, unknown_usage=requests,
               unpriced=requests, cost_usd="0")
    run_ui({"scenario": "usage-missing", "usage": dict(day=row, month=row, last=None,
            storage_ok=True, warning=False, warning_usd=None)})


@pytest.mark.parametrize("failure", ["networkError", "invalidJSON"])
def test_ui_handles_transport_and_non_json_failure_without_leaking_data(failure):
    run_ui({failure: True, "status": 200})


def test_copy_clipboard_failure_is_handled():
    run_ui({"clipboardError": True, "highlight": False, "status": 200,
            "body": {"answer": "```python\nprint('<img onerror=alert(1)>')\n```"},
            "codes": ["print('<img onerror=alert(1)>')\n"]})


@pytest.fixture
def web(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_CONVERSATIONS_FILE", str(tmp_path / "synthetic.json"))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "no-index"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    import app
    importlib.reload(app)
    return app, app.app.test_client()


def bootstrap(html):
    return json.loads(html.split('<script id="ui-state" type="application/json">', 1)[1].split('</script>', 1)[0])


def test_ui_is_usable_without_api_and_does_not_claim_verified_index(web, monkeypatch):
    module, client = web
    forbidden = Mock(side_effect=AssertionError("Status must not invoke RAG or OpenAI"))
    monkeypatch.setattr(module, "answer_question", forbidden)
    response = client.get("/")
    data = bootstrap(response.get_data(as_text=True))
    assert response.status_code == 200 and data["ai"]["state"] == "unavailable"
    assert data["model"] == "gpt-4o-mini" and data["preview"] is False
    html = response.get_data(as_text=True)
    assert "Odczyt FAISS nie został jeszcze sprawdzony" in html
    assert "Brak pomiaru" in html and "https://platform.openai.com/settings/organization/billing/overview" in html
    assert "cdn" not in html and 'id="question"' in html
    forbidden.assert_not_called()


@pytest.mark.parametrize("model", ["sk-SECRET-test-key", "<img src=x onerror=alert(1)>", "x" * 100])
def test_model_metadata_does_not_expose_unsafe_configuration(web, monkeypatch, model):
    _, client = web
    monkeypatch.setenv("OPENAI_MODEL", model)
    html = client.get("/").get_data(as_text=True)
    assert bootstrap(html)["model"] is None
    assert model not in html


def test_isolated_preview_cannot_import_engine_or_api_or_read_real_history(tmp_path):
    script = r'''
import builtins, socket
real_import = builtins.__import__
real_open = builtins.open
def guard(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split('.')[0] in {'app','rag_engine','ai_service','openai','sentence_transformers','faiss','PyPDF2'}:
        raise AssertionError('Forbidden preview import: ' + name)
    return real_import(name, globals, locals, fromlist, level)
def guarded_open(path, *args, **kwargs):
    if str(path).endswith(('conversations.json', '.env')):
        raise AssertionError('Forbidden data access')
    return real_open(path, *args, **kwargs)
def no_network(*args, **kwargs):
    raise AssertionError('No network in preview tests')
builtins.__import__ = guard
builtins.open = guarded_open
socket.socket.connect = no_network
import preview_ui
client = preview_ui.create_preview_app().test_client()
assert client.get('/').status_code == 200
page = client.get('/?view=conversation').get_data(as_text=True)
assert 'PODGL' in page and 'demoMessages' in page
assert 'usage' in page and '0.0288' in page
assert client.post('/ask', data={'question':'test'}).status_code == 503
new = client.post('/new_conversation').json
assert client.post('/load_conversation', json={'conversation_id':new['conversation_id']}).json['messages'] == []
assert client.post('/reset').json['status'] == 'reset'
assert client.post('/delete_conversation', json={'conversation_id':new['conversation_id']}).json['status'] == 'deleted'
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
