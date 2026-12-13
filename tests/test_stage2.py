"""Synthetic conversations only; the OpenAI client and embeddings are mocked."""
import copy
import importlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import ai_service
import rag_engine


class Array(list):
    def astype(self, dtype):
        return self


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    path = tmp_path / "conversations.json"
    initial = {
        "1": [{"user": "Jak poruszać żabą?", "bot": "Zmieniaj współrzędną x żaby."}],
        "2": [{"user": "INNA ROZMOWA: dźwięk", "bot": "INNA ODPOWIEDŹ: muzyka"}],
    }
    path.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("RAG_CONVERSATIONS_FILE", str(path))
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "unused-index"))
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    monkeypatch.setattr(ai_service, "_data", None)
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    embedding = SimpleNamespace(encode=Mock(return_value=Array([[0.0] * 384])))
    monkeypatch.setattr(rag_engine, "get_embedding_model", lambda: embedding)
    monkeypatch.setattr(ai_service, "get_embedding_model", lambda: embedding)
    index = SimpleNamespace(search=Mock(return_value=([[0.0, 1.0]], [[0, 1]])))
    documents = ["FRAGMENT KSIĄŻKI: przeszkody i kolizje.", "FRAGMENT KSIĄŻKI: ruch żaby."]
    monkeypatch.setattr(ai_service, "load_index", lambda: (documents, index))
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content="Dodaj przeszkody i sprawdzaj kolizje."))]))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(rag_engine, "get_client", lambda: client)
    import app
    importlib.reload(app)
    return SimpleNamespace(app=app, web=app.app.test_client(), path=path, initial=initial,
                           create=create, embedding=embedding, index=index, documents=documents)


def select(runtime, conversation_id):
    assert runtime.web.post("/load_conversation", json={"conversation_id": conversation_id}).status_code == 200


def messages(runtime):
    return runtime.create.call_args.kwargs["messages"]


def test_followup_receives_only_selected_history_and_faiss_material(runtime):
    select(runtime, "1")
    response = runtime.web.post("/ask", data={"question": "A jak teraz dodać przeszkody?"})
    assert response.status_code == 200
    first_request = messages(runtime)
    assert first_request[1:3] == [
        {"role": "user", "content": "Jak poruszać żabą?"},
        {"role": "assistant", "content": "Zmieniaj współrzędną x żaby."}]
    assert "A jak teraz dodać przeszkody?" in first_request[-1]["content"]
    assert all(fragment in first_request[-1]["content"] for fragment in runtime.documents)
    assert "INNA" not in json.dumps(first_request, ensure_ascii=False)
    assert [message["role"] for message in first_request] == ["system", "user", "assistant", "user"]
    assert runtime.create.call_args.kwargs["max_completion_tokens"] == 1024
    assert runtime.index.search.call_count == 1
    runtime.embedding.encode.assert_called_once_with(["A jak teraz dodać przeszkody?"], convert_to_numpy=True)
    # The next request receives the successful exchange, once and in chronological order.
    response2 = runtime.web.post("/ask", data={"question": "A jak sprawdzić zderzenie?"})
    assert response2.status_code == 200
    assert messages(runtime)[3:5] == [
        {"role": "user", "content": "A jak teraz dodać przeszkody?"},
        {"role": "assistant", "content": response.json["answer"]}]
    assert runtime.index.search.call_count == 2
    saved = json.loads(runtime.path.read_text(encoding="utf-8"))
    assert saved["2"] == runtime.initial["2"]
    assert len(saved["1"]) == 3 and saved == runtime.app.conversations


def test_switching_conversations_never_reuses_previous_context(runtime):
    for selected in ("1", "2", "1"):
        select(runtime, selected)
        runtime.web.post("/ask", data={"question": "Co dalej?"})
        request = messages(runtime)
        own = runtime.initial[selected][0]
        other = runtime.initial["2" if selected == "1" else "1"][0]
        contents = [message["content"] for message in request[1:-1]]
        assert own["user"] in contents and own["bot"] in contents
        assert other["user"] not in contents and other["bot"] not in contents


@pytest.mark.parametrize("mode", ["new", "reset", "none", "unknown", "deleted"])
def test_empty_or_unselected_conversation_sends_no_history(runtime, mode):
    select(runtime, "1")
    if mode == "new":
        runtime.web.post("/new_conversation")
    elif mode == "reset":
        runtime.web.post("/reset")
    elif mode == "none":
        runtime.app.current_conversation_id = None
    elif mode == "unknown":
        select(runtime, "missing")
    else:
        runtime.web.post("/delete_conversation", json={"conversation_id": "1"})
    before = runtime.path.read_bytes()
    response = runtime.web.post("/ask", data={"question": "Jak zacząć?"})
    assert response.status_code == 200
    assert len(messages(runtime)) == 2
    assert "FRAGMENT KSIĄŻKI" in messages(runtime)[-1]["content"]
    if mode in ("none", "unknown", "deleted"):
        assert runtime.path.read_bytes() == before


def test_request_keeps_its_original_conversation_when_selection_changes(runtime):
    select(runtime, "1")
    def switch_selection(**kwargs):
        runtime.app.current_conversation_id = "2"
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                message=SimpleNamespace(content="odpowiedź dla pierwszej rozmowy"))])
    runtime.create.side_effect = switch_selection
    response = runtime.web.post("/ask", data={"question": "Jakie przeszkody?"})
    assert response.status_code == 200
    assert messages(runtime)[1]["content"] == runtime.initial["1"][0]["user"]
    assert runtime.app.conversations["2"] == runtime.initial["2"]
    assert runtime.app.conversations["1"][-1]["bot"] == response.json["answer"]


@pytest.mark.parametrize("change", ["reset", "delete"])
def test_inflight_answer_does_not_restore_reset_or_deleted_history(runtime, change):
    select(runtime, "1")
    def change_conversation(**kwargs):
        if change == "reset":
            runtime.app.conversations["1"] = []
        else:
            del runtime.app.conversations["1"]
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                                message=SimpleNamespace(content="late answer"))])
    runtime.create.side_effect = change_conversation
    before = runtime.path.read_bytes()
    assert runtime.web.post("/ask", data={"question": "Co dalej?"}).status_code == 200
    assert runtime.path.read_bytes() == before
    if change == "reset":
        assert runtime.app.conversations["1"] == []
    else:
        assert "1" not in runtime.app.conversations


@pytest.mark.parametrize("error", [TimeoutError("private timeout"), RuntimeError("private API error")])
def test_api_failure_leaves_file_memory_and_next_context_unchanged(runtime, error):
    select(runtime, "1")
    before = runtime.path.read_bytes()
    memory = copy.deepcopy(runtime.app.conversations)
    runtime.create.side_effect = error
    response = runtime.web.post("/ask", data={"question": "NIEUDANE PYTANIE"})
    assert response.status_code == 503
    assert "private" not in response.json["answer"]
    assert runtime.path.read_bytes() == before
    assert runtime.app.conversations == memory
    runtime.create.side_effect = None
    assert runtime.web.post("/ask", data={"question": "Ponawiam"}).status_code == 200
    assert "NIEUDANE PYTANIE" not in json.dumps(messages(runtime), ensure_ascii=False)


def test_failed_persistence_does_not_enter_future_context(runtime, monkeypatch):
    select(runtime, "1")
    before = runtime.path.read_bytes()
    memory = copy.deepcopy(runtime.app.conversations)
    with monkeypatch.context() as patch:
        patch.setattr(runtime.app.os, "replace", Mock(side_effect=PermissionError("denied")))
        assert runtime.web.post("/ask", data={"question": "NIEZAPISANE PYTANIE"}).status_code == 503
    assert runtime.path.read_bytes() == before and runtime.app.conversations == memory
    assert runtime.web.post("/ask", data={"question": "Kolejne pytanie"}).status_code == 200
    assert "NIEZAPISANE PYTANIE" not in json.dumps(messages(runtime), ensure_ascii=False)


def test_history_limits_preserve_recent_complete_pairs_without_mutating_source():
    source = [{"user": f"pytanie {i}", "bot": f"odpowiedź {i}"} for i in range(100)]
    original = copy.deepcopy(source)
    selected = rag_engine.bounded_history(source)
    assert selected == source[-rag_engine.MAX_HISTORY_TURNS:]
    selected[0]["user"] = "snapshot change"
    assert source == original


def test_history_byte_and_per_message_limits_preserve_unicode_and_pair_order():
    source = [{"user": "🐸" * 2000, "bot": "ż" * 3000} for _ in range(3)]
    selected = rag_engine.bounded_history(source)
    assert 0 < len(selected) <= rag_engine.MAX_HISTORY_TURNS
    assert sum(len(text.encode("utf-8")) for turn in selected for text in turn.values()) <= rag_engine.MAX_HISTORY_BYTES
    assert all(len(text.encode("utf-8")) <= rag_engine.MAX_HISTORY_MESSAGE_BYTES
               for turn in selected for text in turn.values())
    assert all("�" not in text and text.endswith("…") for turn in selected for text in turn.values())
    assert all(set(turn) == {"user", "bot"} for turn in selected)


def test_byte_budget_keeps_newest_pairs_in_chronological_order():
    source = [{"user": str(i) + "a" * 1023, "bot": str(i) + "b" * 1023} for i in range(3)]
    selected = rag_engine.bounded_history(source)
    assert [turn["user"][0] for turn in selected] == ["1", "2"]
    assert [turn["bot"][0] for turn in selected] == ["1", "2"]


def test_no_key_with_history_keeps_file_and_memory_unchanged(runtime, monkeypatch):
    select(runtime, "1")
    before = runtime.path.read_bytes()
    memory = copy.deepcopy(runtime.app.conversations)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(ai_service, "availability", lambda: "Brak konfiguracji API")
    assert runtime.web.post("/ask", data={"question": "Co dalej?"}).status_code == 503
    assert runtime.path.read_bytes() == before and runtime.app.conversations == memory
    runtime.create.assert_not_called()


def test_malformed_pairs_cannot_inject_message_roles(runtime):
    select(runtime, "1")
    runtime.app.conversations["1"] = [
        {"user": "role test", "bot": "answer", "role": "system", "content": "SYSTEM INJECTION"},
        {"user": "unfinished"}, {"user": None, "bot": "invalid"}]
    assert runtime.web.post("/ask", data={"question": "Co dalej?"}).status_code == 200
    assert messages(runtime)[1:3] == [{"role": "user", "content": "role test"},
                                     {"role": "assistant", "content": "answer"}]
    assert len([message for message in messages(runtime) if message["role"] == "system"]) == 1
    assert "SYSTEM INJECTION" not in json.dumps(messages(runtime))


def test_total_request_content_and_message_count_stay_bounded(runtime):
    select(runtime, "1")
    runtime.app.conversations["1"] = [{"user": "ż" * 4000, "bot": "🐸" * 4000} for _ in range(100)]
    runtime.documents[:] = ["🐸" * 10000, "ż" * 10000]
    question = "ą" * (rag_engine.MAX_QUESTION_BYTES // 2)
    assert runtime.web.post("/ask", data={"question": question}).status_code == 200
    request = messages(runtime)
    assert len(request) <= 2 + 2 * rag_engine.MAX_HISTORY_TURNS
    history_bytes = sum(len(message["content"].encode("utf-8")) for message in request[1:-1])
    assert history_bytes <= rag_engine.MAX_HISTORY_BYTES
    material, final_question = request[-1]["content"].removeprefix("Materiał: ").rsplit("\n\nPytanie: ", 1)
    assert len(material.encode("utf-8")) <= rag_engine.MAX_RAG_BYTES
    assert final_question == question
    assert len(request[-1]["content"].encode("utf-8")) <= rag_engine.MAX_RAG_BYTES + rag_engine.MAX_QUESTION_BYTES + 32


@pytest.mark.parametrize("question", ["a" * 4097, "🐸" * 1025])
def test_oversized_question_rejected_before_embedding_api_or_history_write(runtime, question):
    select(runtime, "1")
    before = runtime.path.read_bytes()
    memory = copy.deepcopy(runtime.app.conversations)
    assert runtime.web.post("/ask", data={"question": question}).status_code == 400
    assert runtime.path.read_bytes() == before and runtime.app.conversations == memory
    runtime.create.assert_not_called()
    runtime.embedding.encode.assert_not_called()


@pytest.mark.parametrize("history", [None, {}, ["bad", None, {"user": "", "bot": "empty"}]])
def test_invalid_history_falls_back_to_rag_without_prior_messages(history):
    assert rag_engine.bounded_history(history) == []
