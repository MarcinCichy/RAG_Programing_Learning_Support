import importlib
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import api_usage as usage
import rag_engine


def sdk_usage():
    return SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120)


@pytest.fixture
def priced(monkeypatch):
    monkeypatch.setenv("RAG_API_INPUT_USD_PER_MILLION", "1")
    monkeypatch.setenv("RAG_API_OUTPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("RAG_API_MONTHLY_WARNING_USD", "0.00014")


def test_counts_cost_warning_and_restart(priced):
    usage.record(sdk_usage(), {"x-ratelimit-remaining-tokens": "99", "authorization": "SECRET"}, "gpt-4o-mini")
    result = usage.snapshot()
    assert result["day"]["total"] == 120
    assert result["day"]["cost_usd"] == "0.00014"
    assert result["warning"] is True
    assert result["last"]["limits"] == {"remaining_tokens": "99"}
    assert "SECRET" not in usage._path.read_text()
    importlib.reload(usage)
    assert usage.snapshot()["day"] == result["day"]
    assert usage.snapshot()["last"] == result["last"]


def test_rollover_and_historical_rates(priced, monkeypatch):
    monkeypatch.setattr(usage, "now", lambda: datetime(2026, 12, 31, tzinfo=timezone.utc))
    usage.record(sdk_usage(), model="gpt-4o-mini")
    monkeypatch.setenv("RAG_API_INPUT_USD_PER_MILLION", "9")
    monkeypatch.setattr(usage, "now", lambda: datetime(2027, 1, 1, tzinfo=timezone.utc))
    assert usage.snapshot()["month"]["requests"] == 0
    usage.record(sdk_usage(), model="gpt-4o-mini")
    assert usage.snapshot()["day"]["cost_usd"] == "0.00094"
    assert len(usage._state["days"]) == 2


@pytest.mark.parametrize("value", [None, SimpleNamespace(prompt_tokens=True, completion_tokens=0, total_tokens=1),
                                  SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=9)])
def test_missing_invalid_usage_is_unknown(value, priced):
    usage.record(value, model="gpt-4o-mini", failed=True)
    data = usage.snapshot()
    assert data["last"]["tokens"] is None and data["last"]["cost_usd"] is None
    assert data["day"]["unknown_usage"] == data["day"]["unpriced"] == 1


@pytest.mark.parametrize("rate", ["NaN", "Infinity", "-1", "SECRET", ""])
def test_invalid_price_is_unavailable(rate, monkeypatch, priced):
    monkeypatch.setenv("RAG_API_INPUT_USD_PER_MILLION", rate)
    usage.record(sdk_usage(), model="gpt-4o-mini")
    assert usage.snapshot()["last"]["cost_usd"] is None


def test_other_model_is_not_mispriced(priced):
    usage.record(sdk_usage(), model="other-model")
    assert usage.snapshot()["day"]["unpriced"] == 1


def test_other_price_model_requires_explicit_rates(monkeypatch):
    monkeypatch.setenv("RAG_API_PRICE_MODEL", "other-model")
    usage.record(sdk_usage(), model="other-model")
    assert usage.snapshot()["last"]["cost_usd"] is None


def test_header_allowlist():
    assert usage.limits({"x-ratelimit-limit-requests": "500", "x-ratelimit-reset-tokens": "1m2.5s",
                         "x-ratelimit-remaining-tokens": "<img onerror=SECRET>",
                         "x-request-id": "SECRET", "authorization": "SECRET"}) == {
        "limit_requests": "500", "reset_tokens": "1m2.5s"}


def test_corrupt_storage_is_preserved(monkeypatch, tmp_path):
    path = tmp_path / "usage.json"
    path.write_text('{"SECRET":')
    usage.record(sdk_usage())
    assert usage.snapshot()["storage_ok"] is False
    assert path.read_text() == '{"SECRET":'
    assert "SECRET" not in json.dumps(usage.snapshot())


def test_write_failure_does_not_break_answer(monkeypatch):
    monkeypatch.setattr(usage.os, "replace", Mock(side_effect=PermissionError("SECRET")))
    usage.record(sdk_usage())
    assert usage.snapshot()["storage_ok"] is False
    assert usage.snapshot()["day"]["total"] == 120


def test_sdk_raw_response_records_even_truncated_answer(monkeypatch, priced):
    result = SimpleNamespace(usage=sdk_usage(), choices=[SimpleNamespace(finish_reason="length")])
    raw = SimpleNamespace(headers={"x-ratelimit-limit-tokens": "1000"}, parse=lambda: result)
    create = Mock(return_value=raw)
    monkeypatch.setattr(rag_engine, "get_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create)))))
    with pytest.raises(ValueError):
        rag_engine.complete([], model="gpt-4o-mini")
    create.assert_called_once()
    assert usage.snapshot()["day"]["total"] == 120
    assert usage.snapshot()["last"]["limits"] == {"limit_tokens": "1000"}


def test_sdk_failure_counts_attempt_and_headers(monkeypatch):
    error = RuntimeError("SECRET")
    error.response = SimpleNamespace(headers={"x-ratelimit-remaining-requests": "0"})
    create = Mock(side_effect=error)
    monkeypatch.setattr(rag_engine, "get_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create)))))
    with pytest.raises(RuntimeError):
        rag_engine.complete([])
    data = usage.snapshot()
    assert data["day"]["requests"] == 1 and data["day"]["unknown_usage"] == 1
    assert data["last"]["limits"] == {"remaining_requests": "0"}
    assert "SECRET" not in json.dumps(data)


def test_status_endpoint_is_local(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_CONVERSATIONS_FILE", str(tmp_path / "history.json"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import app
    importlib.reload(app)
    monkeypatch.setattr(rag_engine, "get_client", Mock(side_effect=AssertionError("No SDK on status")))
    response = app.app.test_client().get("/api/usage")
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    assert response.json["day"]["requests"] == 0


def test_real_sdk_with_offline_transport(monkeypatch, priced):
    import httpx
    from openai import OpenAI
    calls = []
    def respond(request):
        calls.append(request)
        return httpx.Response(200, headers={"x-ratelimit-remaining-tokens": "50"}, json={
            "id": "synthetic", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
    with OpenAI(api_key="synthetic-test", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        monkeypatch.setattr(rag_engine, "get_client", lambda: client)
        assert rag_engine.complete([], model="gpt-4o-mini") == "OK"
    assert len(calls) == 1
    assert usage.snapshot()["last"]["tokens"]["total"] == 120
    assert usage.snapshot()["last"]["limits"] == {"remaining_tokens": "50"}


def test_concurrent_recording(priced):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: usage.record(sdk_usage(), model="gpt-4o-mini"), range(20)))
    assert usage.snapshot()["day"]["requests"] == 20
    importlib.reload(usage)
    assert usage.snapshot()["day"]["total"] == 2400
