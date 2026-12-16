"""Real SDK exception objects, mocked transport calls, synthetic conversations only."""
import copy
import importlib
import json
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest

import ai_service
import rag_engine


SECRET = "SECRET-key-auth-header-conversation-error-message"


def status_error(cls, status, code=None, kind=None, shape="flat"):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions",
                            headers={"Authorization": "Bearer " + SECRET}, content=SECRET.encode())
    response = httpx.Response(status, request=request, headers={"x-request-id": SECRET})
    detail = {"message": SECRET, "code": code, "type": kind, "param": SECRET}
    body = {"error": detail} if shape == "nested" else detail
    if shape == "raw":
        body = SECRET
    return cls(SECRET, response=response, body=body)


def connection_error(cls):
    return cls(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions",
                                    headers={"Authorization": "Bearer " + SECRET}))


CASES = [
    (status_error(openai.RateLimitError, 429, "insufficient_quota"), "insufficient_quota", "brak dostępnej kwoty API"),
    (status_error(openai.RateLimitError, 429, "credit_balance_exhausted"), "credit_balance_exhausted", "Brak środków"),
    (status_error(openai.RateLimitError, 429, "organization_spend_limit_exceeded", "insufficient_quota"),
     "organization_spend_limit_exceeded", "wydatków organizacji"),
    (status_error(openai.RateLimitError, 429, "project_spend_limit_exceeded", "insufficient_quota"),
     "project_spend_limit_exceeded", "wydatków projektu"),
    (status_error(openai.RateLimitError, 429, "api_key_spend_limit_exceeded", "insufficient_quota"),
     "api_key_spend_limit_exceeded", "wydatków klucza"),
    (status_error(openai.RateLimitError, 429, "organization_usage_limit_exceeded", "insufficient_quota"),
     "organization_usage_limit_exceeded", "przyznany organizacji limit"),
    (status_error(openai.RateLimitError, 429, "rate_limit_exceeded", "requests"),
     "rate_limit_exceeded", "limit zapytań lub tokenów"),
    (status_error(openai.RateLimitError, 429, "rate_limit_exceeded", "tokens"),
     "rate_limit_exceeded", "limit zapytań lub tokenów"),
    (status_error(openai.RateLimitError, 429, "rate_limit_exceeded", "insufficient_quota"),
     "rate_limit_exceeded", "limit zapytań lub tokenów"),
    (status_error(openai.RateLimitError, 429, "slow_down"), "slow_down", "limit zapytań lub tokenów"),
    (status_error(openai.RateLimitError, 429), None, "nierozpoznany limit API (429)"),
    (status_error(openai.RateLimitError, 429, SECRET, SECRET), None, "nierozpoznany limit API (429)"),
    (status_error(openai.RateLimitError, 429, shape="raw"), None, "nierozpoznany limit API (429)"),
    (status_error(openai.RateLimitError, 429, kind="tokens"), "tokens", "limit zapytań lub tokenów"),
    (status_error(openai.AuthenticationError, 401, "invalid_api_key"), "invalid_api_key", "Klucz OpenAI API jest nieprawidłowy"),
    (status_error(openai.PermissionDeniedError, 403, "permission_denied"), "permission_denied", "Brak uprawnień"),
    (connection_error(openai.APITimeoutError), None, "czas oczekiwania"),
    (connection_error(openai.APIConnectionError), None, "Nie można połączyć"),
    (status_error(openai.InternalServerError, 500, "server_error"), "server_error", "Usługa OpenAI jest chwilowo niedostępna"),
    (status_error(openai.InternalServerError, 503, "service_unavailable"), "service_unavailable", "Usługa OpenAI jest chwilowo niedostępna"),
    (status_error(openai.BadRequestError, 400, kind="invalid_request_error"), "invalid_request_error", "odrzuciło zapytanie"),
    (status_error(openai.NotFoundError, 404, "model_not_found"), "model_not_found", "Nie znaleziono wybranego modelu OpenAI"),
    (RuntimeError(SECRET), None, "Nie udało się wygenerować"),
]


class Array(list):
    def astype(self, dtype):
        return self


@pytest.fixture
def web(monkeypatch, tmp_path):
    path = tmp_path / "synthetic-conversations.json"
    path.write_text(json.dumps({"1": [{"user": "old question", "bot": "old answer"}], "2": []}), encoding="utf-8")
    monkeypatch.setenv("RAG_CONVERSATIONS_FILE", str(path))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "unused-index"))
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    availability = ai_service.availability
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    model = SimpleNamespace(encode=Mock(return_value=Array([[0.0] * 384])))
    index = SimpleNamespace(search=Mock(return_value=([[0.0]], [[0]])))
    monkeypatch.setattr(rag_engine, "get_embedding_model", lambda: model)
    monkeypatch.setattr(ai_service, "get_embedding_model", lambda: model)
    monkeypatch.setattr(ai_service, "_data", (["synthetic book material"], index))
    create = Mock()
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(rag_engine, "get_client", lambda: client)
    import app
    importlib.reload(app)
    browser = app.app.test_client()
    browser.post("/load_conversation", json={"conversation_id": "1"})
    return SimpleNamespace(app=app, browser=browser, path=path, create=create, model=model, index=index,
                           availability=availability)


@pytest.mark.parametrize("error,code,expected", CASES)
def test_sdk_failure_is_clear_safe_and_never_saved_or_retried(web, caplog, error, code, expected):
    web.create.side_effect = error
    before = web.path.read_bytes()
    memory = copy.deepcopy(web.app.conversations)
    with caplog.at_level(logging.WARNING, logger="ai_service"):
        response = web.browser.post("/ask", data={"question": SECRET})
    assert response.status_code == 503
    assert set(response.json) == {"question", "answer"}
    assert response.json["question"] == SECRET  # Existing frontend contract echoes the user's own question.
    assert expected in response.json["answer"] and SECRET not in response.json["answer"]
    assert web.path.read_bytes() == before and web.app.conversations == memory
    assert web.create.call_count == 1
    assert f"exception_type={type(error).__name__}" in caplog.text
    assert f"api_http_status={ai_service.safe_http_status(error)}" in caplog.text
    assert f"error_code={code}" in caplog.text
    assert SECRET not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    if "nierozpoznany" in expected:
        assert "Brak środków" not in response.json["answer"]


@pytest.mark.parametrize("shape", ["flat", "nested"])
@pytest.mark.parametrize("field", ["code", "type"])
def test_structured_fields_are_supported_without_reading_message(shape, field):
    values = {"code": None, "kind": None}
    values["code" if field == "code" else "kind"] = "credit_balance_exhausted"
    error = status_error(openai.RateLimitError, 429, shape=shape, **values)
    assert ai_service.failure_details(error)[1:] == (
        "credit_balance_exhausted", ai_service.ERROR_MESSAGES["credit_balance_exhausted"])


def test_nested_specific_code_wins_over_broad_type():
    error = status_error(openai.RateLimitError, 429, "api_key_spend_limit_exceeded", "insufficient_quota", "nested")
    assert ai_service.failure_details(error)[1:] == (
        "api_key_spend_limit_exceeded", ai_service.ERROR_MESSAGES["api_key_spend_limit_exceeded"])


@pytest.mark.parametrize("value", [None, [], {}, 123, True, SECRET, '<img src=x onerror="alert(1)">'])
def test_unrecognized_or_non_string_identifiers_never_leave_exception(value):
    error = status_error(openai.RateLimitError, 429, code=value, kind=value)
    status, code, message = ai_service.failure_details(error)
    assert status == 429 and code is None
    assert message == ai_service.ERROR_MESSAGES["unknown_limit"]


@pytest.mark.parametrize("where", ["model_init", "model_encode", "index_init", "index_search", "manifest"])
def test_local_failures_are_distinguished_and_skip_api_and_history(web, monkeypatch, caplog, where):
    failure = Mock(side_effect=RuntimeError(SECRET))
    if where == "model_init":
        monkeypatch.setattr(ai_service, "_data", None)
        monkeypatch.setattr(ai_service, "get_embedding_model", failure)
    elif where == "model_encode":
        monkeypatch.setattr(web.model, "encode", failure)
    elif where == "index_init":
        monkeypatch.setattr(ai_service, "_data", None)
        monkeypatch.setattr(ai_service, "load_index", failure)
    elif where == "index_search":
        monkeypatch.setattr(web.index, "search", failure)
    else:
        monkeypatch.setattr(ai_service, "availability", web.availability)
        monkeypatch.setattr(ai_service, "load_manifest", failure)
    before = web.path.read_bytes()
    memory = copy.deepcopy(web.app.conversations)
    with caplog.at_level(logging.WARNING, logger="ai_service"):
        response = web.browser.post("/ask", data={"question": "synthetic question"})
    assert response.status_code == 503
    assert ("lokalnego modelu" if where.startswith("model") else "indeksu FAISS") in response.json["answer"]
    assert web.path.read_bytes() == before and web.app.conversations == memory
    web.create.assert_not_called()
    assert SECRET not in caplog.text and SECRET not in response.json["answer"]


@pytest.mark.parametrize("exception", [rag_engine.EmbeddingModelUnavailableError, rag_engine.EmbeddingModelConfigurationError])
def test_typed_model_failures_are_not_mistaken_for_api_errors(exception):
    assert ai_service.failure_details(exception(SECRET))[2] == ai_service.ERROR_MESSAGES["local_model"]


def test_sdk_automatic_retries_remain_disabled(monkeypatch):
    constructor = Mock(return_value=object())
    monkeypatch.setattr(openai, "OpenAI", constructor)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    rag_engine.get_client.cache_clear()
    try:
        rag_engine.get_client()
        assert constructor.call_args.kwargs["max_retries"] == 0
        assert constructor.call_args.kwargs["timeout"] == 45
    finally:
        rag_engine.get_client.cache_clear()


def test_log_boundary_rejects_untrusted_diagnostic_values(caplog):
    class Unprintable:
        def __str__(self):
            raise AssertionError("Untrusted diagnostic value must not be formatted")
    with caplog.at_level(logging.WARNING, logger="ai_service"):
        ai_service.log_generation_failure(RuntimeError(SECRET), status=Unprintable(), code=Unprintable())
        ai_service.log_generation_failure(RuntimeError(SECRET), status=SECRET, code=SECRET)
    assert SECRET not in caplog.text
    assert caplog.text.count("api_http_status=None error_code=None") == 2
