import importlib
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import ai_service
import index_store
import prepare_index as prep
import rag_engine


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("RAG_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("RAG_CONVERSATIONS_FILE", str(tmp_path / "conversations.json"))
    monkeypatch.setattr(ai_service, "_data", None)
    monkeypatch.setattr(ai_service, "get_embedding_model", lambda: object())
    monkeypatch.setattr(rag_engine, "_model", None)
    clear_client = rag_engine.get_client.cache_clear
    clear_client()
    yield
    clear_client()


@pytest.mark.parametrize("configured_api", [False, True])
def test_startup_never_imports_pdf_or_ai_dependencies(tmp_path, monkeypatch, configured_api):
    if configured_api:
        monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    script = r'''
import builtins
import socket
import os
forbidden_operations = []
def no_connection(*args, **kwargs):
    forbidden_operations.append('network connection')
    raise AssertionError('Network connection during startup')
socket.socket.connect = no_connection
socket.create_connection = no_connection
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'openai', 'PyPDF2', 'sentence_transformers', 'faiss',
                              'tiktoken', 'pdf_processor', 'prepare_index'}:
        forbidden_operations.append('import ' + name)
        raise AssertionError('Forbidden startup import: ' + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import app
import main
client = app.app.test_client()
assert client.get('/').status_code == 200
answer = client.post('/ask', data={'question': 'Frogger?'}).json['answer']
assert ('indeksu' if os.getenv('OPENAI_API_KEY') else 'OPENAI_API_KEY') in answer
assert not forbidden_operations, forbidden_operations
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def web(monkeypatch, tmp_path):
    # Synthetic legacy file; no user data are read or modified.
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps({"1": [{"user": "stare", "bot": "dane"}], "3": []}), encoding="utf-8")
    import app
    importlib.reload(app)
    return app, app.app.test_client(), path


def test_all_legacy_routes_and_history_format(web, monkeypatch):
    module, client, path = web
    monkeypatch.setattr(module, "answer_question", lambda _, **kwargs: ai_service.AnswerResult("synthetic answer", True))
    assert client.get("/").status_code == 200
    assert client.post("/load_conversation", json={"conversation_id": "1"}).json["messages"] == [
        {"user": "stare", "bot": "dane"}]
    new = client.post("/new_conversation").json
    assert new["conversation_id"] == "4"  # No overwrite after deleting conversation 2.
    reply = client.post("/ask", data={"question": "Python?"}).json
    assert reply["answer"] == "synthetic answer"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["1"] == [{"user": "stare", "bot": "dane"}]
    assert stored["4"] == [{"user": "Python?", "bot": reply["answer"]}]
    assert client.post("/reset").json == {"status": "reset"}
    assert client.post("/delete_conversation", json={"conversation_id": "4"}).json["status"] == "deleted"
    # Asking after deleting the selected conversation must not crash.
    assert client.post("/ask", data={"question": "Python?"}).status_code == 200
    exit_data = client.post("/exit").json
    assert exit_data["conversation_count"] == 2
    assert exit_data["questions_asked"] == 1
    assert "openai_balance" in exit_data


def test_missing_index_and_invalid_runtime_are_friendly(web, monkeypatch):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    response = client.post("/ask", data={"question": "Frogger?"})
    assert response.status_code == 503 and "indeksu" in response.json["answer"]
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "load_index", Mock(side_effect=RuntimeError("private exception")))
    response = client.post("/ask", data={"question": "Frogger?"})
    answer = response.json["answer"]
    assert response.status_code == 503
    assert "indeksu FAISS" in answer and "private exception" not in answer
    assert path.read_bytes() == before and module.conversations == memory


@pytest.mark.parametrize("key", [None, "", "  "])
def test_ask_without_key_preserves_old_messages_and_skips_ai(web, monkeypatch, key):
    module, client, path = web
    if key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    forbidden = Mock(side_effect=AssertionError("No AI operation is allowed without a key"))
    monkeypatch.setattr(ai_service, "load_index", forbidden)
    monkeypatch.setattr(ai_service, "generate_answer", forbidden)
    monkeypatch.setattr(rag_engine, "get_embedding_model", forbidden)
    monkeypatch.setattr(rag_engine, "get_client", forbidden)
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    monkeypatch.setattr(module, "save_conversations", forbidden)
    client.post("/load_conversation", json={"conversation_id": "1"})
    response = client.post("/ask", data={"question": "Jak stworzyć żabę?"})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json["answer"]
    assert path.read_bytes() == before
    assert module.conversations == memory
    forbidden.assert_not_called()


@pytest.mark.parametrize("request_kwargs", [
    {"data": {}}, {"data": {"question": ""}}, {"data": {"question": " \n\t"}},
    {"json": {"question": None}}, {"json": {"question": ["bad"]}},
    {"data": "not a form", "content_type": "text/plain"},
    {"data": "{bad json", "content_type": "application/json"},
])
def test_invalid_ask_leaves_history_byte_for_byte_unchanged(web, monkeypatch, request_kwargs):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    forbidden = Mock(side_effect=AssertionError("Invalid query must not call AI"))
    monkeypatch.setattr(module, "answer_question", forbidden)
    response = client.post("/ask", **request_kwargs)
    assert response.status_code == 400
    assert isinstance(response.json["answer"], str)
    assert path.read_bytes() == before
    assert module.conversations == memory
    forbidden.assert_not_called()


def test_failed_history_replace_rolls_back_memory_and_preserves_file(web, monkeypatch):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    monkeypatch.setattr(module, "answer_question", lambda _, **kwargs: ai_service.AnswerResult("synthetic answer", True))
    monkeypatch.setattr(module.os, "replace", Mock(side_effect=PermissionError("synthetic denial")))
    response = client.post("/ask", data={"question": "Frogger?"})
    assert response.status_code == 503
    assert "zapisać" in response.json["answer"]
    assert path.read_bytes() == before
    assert module.conversations == memory


@pytest.mark.parametrize("error", [TimeoutError("private error"), RuntimeError("private API error")])
def test_mocked_api_failure_preserves_previous_history(web, monkeypatch, error):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "load_index", lambda: (["synthetic"], object()))
    monkeypatch.setattr(ai_service, "generate_answer", Mock(side_effect=error))
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    save = Mock(side_effect=AssertionError("Failed exchange must not be saved"))
    monkeypatch.setattr(module, "save_conversations", save)
    response = client.post("/ask", data={"question": "Frogger?"})
    assert response.status_code == 503
    expected = "czas oczekiwania" if isinstance(error, TimeoutError) else "Nie udało się wygenerować"
    assert expected in response.json["answer"]
    assert "private error" not in response.json["answer"]
    assert path.read_bytes() == before
    assert module.conversations == memory
    save.assert_not_called()


def test_model_loading_failure_preserves_history(web, monkeypatch):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "load_index", lambda: (["synthetic"], object()))
    monkeypatch.setattr(rag_engine, "get_embedding_model", Mock(side_effect=OSError("private model error")))
    forbidden = Mock(side_effect=AssertionError("Must not call SDK or save"))
    monkeypatch.setattr(rag_engine, "get_client", forbidden)
    monkeypatch.setattr(module, "save_conversations", forbidden)
    response = client.post("/ask", data={"question": "Frogger?"})
    assert response.status_code == 503 and "private model error" not in response.json["answer"]
    assert path.read_bytes() == before and module.conversations == memory
    forbidden.assert_not_called()


@pytest.mark.parametrize("answer", [None, "", " \n"])
def test_empty_generated_response_is_failure_without_history(web, monkeypatch, answer):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    before = path.read_bytes()
    memory = json.loads(json.dumps(module.conversations))
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "load_index", lambda: (["synthetic"], object()))
    monkeypatch.setattr(ai_service, "generate_answer", lambda *a, **kwargs: answer)
    response = client.post("/ask", data={"question": "Frogger?"})
    assert response.status_code == 503
    assert path.read_bytes() == before and module.conversations == memory


def test_success_is_saved_once_without_classifying_response_text(web, monkeypatch):
    module, client, path = web
    client.post("/load_conversation", json={"conversation_id": "1"})
    before = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "load_index", lambda: (["synthetic"], object()))
    # Even a lesson discussing an error message must be treated as a successful answer.
    answer = "Komunikat 'Funkcje AI są niedostępne' oznacza brak konfiguracji."
    monkeypatch.setattr(ai_service, "generate_answer", lambda *a, **kwargs: answer)
    response = client.post("/ask", data={"question": "Wyjaśnij komunikat błędu"})
    assert response.status_code == 200 and response.json["answer"] == answer
    before["1"].append({"user": "Wyjaśnij komunikat błędu", "bot": answer})
    assert json.loads(path.read_text(encoding="utf-8")) == before
    assert module.conversations == before


def test_ask_without_selected_conversation_does_not_write_history(web):
    _, client, path = web
    before = path.read_bytes()
    response = client.post("/ask", data={"question": "Frogger?"})
    assert response.status_code == 503 and "OPENAI_API_KEY" in response.json["answer"]
    assert path.read_bytes() == before


def test_service_loads_runtime_once(monkeypatch):
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    load = Mock(return_value=(["fragment"], object()))
    answer = Mock(return_value="odpowiedź")
    monkeypatch.setattr(ai_service, "load_index", load)
    monkeypatch.setattr(ai_service, "generate_answer", answer)
    assert ai_service.answer_question("pierwsze") == ai_service.AnswerResult("odpowiedź", True)
    assert ai_service.answer_question("drugie") == ai_service.AnswerResult("odpowiedź", True)
    load.assert_called_once()
    assert answer.call_count == 2


@pytest.mark.parametrize("status", [200, 400, 503])
def test_frontend_renders_actual_ask_json_for_success_and_http_errors(web, monkeypatch, status):
    module, client, _ = web
    if status == 200:
        monkeypatch.setattr(module, "answer_question", lambda _, **kwargs: ai_service.AnswerResult("synthetic answer", True))
    response = client.post("/ask", data={"question": "" if status == 400 else "Frogger?"})
    assert response.status_code == status
    assert set(response.json) == {"question", "answer"}
    run_frontend_harness({"status": status, "body": response.json})


def run_frontend_harness(data):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the existing frontend handler")
    result = subprocess.run([node, str(Path(__file__).with_name("frontend_ask_harness.js"))],
                            input=json.dumps(data),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


XSS_PAYLOADS = [
    '<img src=x onerror="globalThis.xss=1">',
    '<svg onload="globalThis.xss=1"></svg>',
    '</code></pre><script>globalThis.xss=1</script>',
    '<a href="javascript:globalThis.xss=1">klik</a>',
    '&lt;img src=x onerror="globalThis.xss=1"&gt;',
    '\"><iframe srcdoc="<script>parent.xss=1</script>"></iframe>',
]


@pytest.mark.parametrize("status", [200, 400, 503])
@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_frontend_ask_displays_untrusted_text_and_code_without_parsing_html(status, payload):
    answer = payload + "\n\n```python\n" + payload + "\n```\nKoniec"
    run_frontend_harness({"status": status, "question": payload + "\nPytanie",
                          "body": {"question": payload, "answer": answer}, "codes": [payload + "\n"]})


@pytest.mark.parametrize("payload", XSS_PAYLOADS)
def test_frontend_history_displays_untrusted_messages_and_code_without_parsing_html(payload):
    run_frontend_harness({"scenario": "history", "status": 200,
                          "body": {"messages": [
                              {"user": payload, "bot": payload + "\nDrugi wiersz"},
                              {"user": payload, "bot": "```python\n" + payload + "\n```"}]},
                          "codes": [payload + "\n"]})


@pytest.mark.parametrize("highlight", [True, False])
def test_frontend_preserves_newlines_multiple_code_blocks_and_optional_highlighting(highlight):
    run_frontend_harness({"status": 200, "highlight": highlight,
                          "body": {"answer": "Pierwszy\n\nDrugi\n```python\nprint('<żaba>')\n```\n"
                                              "Dalej\n```print('dwa')```"},
                          "codes": ["print('<żaba>')\n", "print('dwa')"]})


def test_frontend_unclosed_code_fence_is_safe():
    run_frontend_harness({"status": 200,
                          "body": {"answer": "Przykład\n```python\n" + XSS_PAYLOADS[0]},
                          "codes": [XSS_PAYLOADS[0]]})


def test_frontend_exit_summary_displays_all_response_fields_as_text():
    run_frontend_harness({"scenario": "exit", "status": 200, "body": {
        "message": XSS_PAYLOADS[0], "conversation_count": XSS_PAYLOADS[1],
        "questions_asked": XSS_PAYLOADS[2], "openai_balance": XSS_PAYLOADS[3]}})


def test_home_escapes_untrusted_conversation_identifiers_in_inline_script(web):
    module, client, _ = web
    payload = '</script><img src=x onerror="globalThis.xss=1">'
    module.conversations[payload] = []  # Synthetic in-memory fixture only; no file save.
    module.current_conversation_id = payload
    html = client.get("/").get_data(as_text=True)
    assert payload not in html
    assert r"\u003c/script\u003e" in html


def test_console_prints_result_message(monkeypatch, capsys):
    import main
    questions = iter(["Frogger?", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(questions))
    monkeypatch.setattr(main, "answer_question", lambda _, **kwargs: ai_service.AnswerResult("synthetic error", False, 503))
    main.run_console_interface()
    assert "synthetic error" in capsys.readouterr().out


@pytest.mark.parametrize("kwargs", [{"start_page": 0}, {"end_page": 0},
                                    {"chunk_tokens": 0}, {"input_price": -1}])
def test_invalid_configuration_rejected_before_extraction(monkeypatch, tmp_path, kwargs):
    extract = Mock(side_effect=AssertionError("must not extract"))
    monkeypatch.setattr(prep, "extract_text_from_pdf", extract)
    with pytest.raises(ValueError):
        prep.prepare(args(tmp_path, **kwargs))
    extract.assert_not_called()


def test_empty_pdf_text_never_reaches_ai(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch)
    monkeypatch.setattr(prep, "extract_text_from_pdf", lambda *a: "  \n\n")
    api = Mock(side_effect=AssertionError("must not call API"))
    monkeypatch.setattr(prep, "simplify_text", api)
    with pytest.raises(ValueError, match="nie zawiera tekstu"):
        prep.prepare(args(tmp_path, simplify=True))
    api.assert_not_called()


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)


@pytest.mark.parametrize("text", ["", "   \n", "żółw 🐸 Python\n    print('gra')"])
def test_chunking_unicode_empty_and_token_limits(text):
    chunks = prep.split_text(text, 7, CharacterTokenizer())
    assert all(c.strip() and len(c) <= 7 for c in chunks)
    if text.strip():
        assert "".join(chunks) == text
    else:
        assert chunks == []


def args(tmp_path, **overrides):
    pdf = tmp_path / "synthetic.pdf"
    if not pdf.exists():
        pdf.write_bytes(b"synthetic fixture, not a real PDF")
    values = dict(pdf=str(pdf), start_page=1, end_page=2, chunk_tokens=20,
                  simplify=False, estimate=False, model="test-model", output=str(tmp_path / "index"),
                  input_price=1, output_price=2)
    values.update(overrides)
    return Namespace(**values)


def setup_pipeline(monkeypatch):
    monkeypatch.setattr(prep, "tokenizer_for", lambda _: CharacterTokenizer())
    monkeypatch.setattr(prep, "extract_text_from_pdf", Mock(return_value="print('frog')"))


def test_estimate_no_api_model_index_or_disk_write(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch)
    forbidden = Mock(side_effect=AssertionError("Side effect in estimate"))
    monkeypatch.setattr(prep, "simplify_text", forbidden)
    monkeypatch.setattr(prep, "get_embedding_model", forbidden)
    monkeypatch.setattr(prep, "create_faiss_index", forbidden)
    result = prep.prepare(args(tmp_path, simplify=True, estimate=True))
    assert result["requests"] == 1
    assert result["estimated_cost"] > 0
    assert not (tmp_path / "index").exists()
    forbidden.assert_not_called()


def test_simplify_requires_key_and_explicit_flag(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch)
    api = Mock(side_effect=AssertionError("API must not be called"))
    monkeypatch.setattr(prep, "simplify_text", api)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        prep.prepare(args(tmp_path, simplify=True))
    api.assert_not_called()


class FakeArray(list):
    def astype(self, dtype):
        return self


def fake_runtime(monkeypatch):
    index = SimpleNamespace(d=384, ntotal=1, reconstruct=lambda _: [0.0] * 384,
                            search=lambda query, k: ([[0.0]], [[0]]))
    # isinstance needs a type, so use a tiny class with the attributes above.
    FakeIndex = type("IndexFlatL2", (), {})
    fake_index = FakeIndex()
    fake_index.__dict__.update(index.__dict__)
    def write_index(index, path):
        Path(path).write_bytes(b"synthetic faiss")
    faiss = SimpleNamespace(IndexFlatL2=FakeIndex, read_index=lambda _: fake_index,
                            write_index=write_index)
    monkeypatch.setitem(sys.modules, "faiss", faiss)
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(
        asarray=lambda value, **kw: value, isfinite=lambda value: True))
    return fake_index


def test_prepare_cache_invalidation_and_checksums(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch)
    index = fake_runtime(monkeypatch)
    monkeypatch.setattr(prep, "get_embedding_model", lambda: SimpleNamespace(
        tokenizer=CharacterTokenizer(), max_seq_length=256))
    create = Mock(side_effect=lambda docs: (index, docs))
    monkeypatch.setattr(prep, "create_faiss_index", create)
    simplify = Mock(return_value="prosty kod")
    monkeypatch.setattr(prep, "simplify_text", simplify)
    first = prep.prepare(args(tmp_path))
    assert first["status"] == "prepared"
    simplify.assert_not_called()
    assert prep.prepare(args(tmp_path))["status"] == "cached"
    assert create.call_count == 1
    assert prep.extract_text_from_pdf.call_count == 1
    changed = prep.prepare(args(tmp_path, end_page=1))
    assert changed["fingerprint"] != first["fingerprint"]
    # Reuse older generations as well.
    assert prep.prepare(args(tmp_path))["status"] == "cached"
    folder, _ = index_store.load_manifest(tmp_path / "index")
    (folder / "documents.json").write_text('["tampered"]', encoding="utf-8")
    with pytest.raises(ValueError, match="Uszkodzone"):
        index_store.load_index(tmp_path / "index")


def test_interrupted_simplification_resumes_without_repaying(monkeypatch, tmp_path):
    setup_pipeline(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-placeholder")
    index = fake_runtime(monkeypatch)
    monkeypatch.setattr(prep, "get_embedding_model", lambda: SimpleNamespace(
        tokenizer=CharacterTokenizer(), max_seq_length=256))
    simplify = Mock(return_value="uproszczony kod")
    monkeypatch.setattr(prep, "simplify_text", simplify)
    monkeypatch.setattr(prep, "create_faiss_index", Mock(side_effect=RuntimeError("interrupted")))
    with pytest.raises(RuntimeError):
        prep.prepare(args(tmp_path, simplify=True))
    assert not (tmp_path / "index" / "CURRENT").exists()
    monkeypatch.setattr(prep, "create_faiss_index", lambda docs: (index, docs))
    assert prep.prepare(args(tmp_path, simplify=True))["status"] == "prepared"
    assert simplify.call_count == 1


def test_lazy_embedding_singleton(monkeypatch):
    constructor = Mock(return_value=object())
    monkeypatch.setattr(rag_engine, "load_embedding_model", constructor)
    assert rag_engine.get_embedding_model() is rag_engine.get_embedding_model()
    constructor.assert_called_once()
    assert constructor.call_args.args[1] is True


def test_truncated_simplification_is_not_accepted(monkeypatch):
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="length", message=SimpleNamespace(content="truncated"))]))
    monkeypatch.setattr(rag_engine, "get_client", lambda: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    with pytest.raises(ValueError, match="limit"):
        rag_engine.simplify_text("fragment")


def test_modern_sdk_configurable_model_no_history(monkeypatch):
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Odpowiedź"))])))))
    monkeypatch.setattr(rag_engine, "get_client", lambda: client)
    monkeypatch.setenv("OPENAI_MODEL", "configured-model")
    embedding = SimpleNamespace(encode=lambda *a, **kw: FakeArray([[0.0] * 384]))
    index = SimpleNamespace(search=lambda *a, **kw: ([[0]], [[0, -1]]))
    assert rag_engine.generate_answer("Frogger?", ["materiał"], index, embedding) == "Odpowiedź"
    request = client.chat.completions.create.call_args.kwargs
    assert request["model"] == "configured-model"
    assert len(request["messages"]) == 2
    assert "materiał" in request["messages"][1]["content"]
    assert request["max_completion_tokens"] == 1024


def test_pdf_range_and_empty_pages(monkeypatch, tmp_path):
    from pdf_processor import extract_text_from_pdf
    pdf = tmp_path / "fake.pdf"
    pdf.write_bytes(b"fake")
    pages = [SimpleNamespace(extract_text=lambda: "first"),
             SimpleNamespace(extract_text=lambda: None),
             SimpleNamespace(extract_text=lambda: "third")]
    monkeypatch.setitem(sys.modules, "PyPDF2", SimpleNamespace(PdfReader=lambda _: SimpleNamespace(pages=pages)))
    assert extract_text_from_pdf(pdf, 2, 3) == "\n\nthird"
    with pytest.raises(ValueError):
        extract_text_from_pdf(pdf, 0, 4)


def test_real_faiss_roundtrip_if_installed(tmp_path):
    # Optional integration smoke check. Never downloads models or calls API.
    faiss = pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")
    vectors = np.zeros((2, 384), dtype="float32")
    vectors[1, 0] = 1
    index = faiss.IndexFlatL2(384)
    index.add(vectors)
    path = tmp_path / "test.faiss"
    faiss.write_index(index, str(path))
    restored = faiss.read_index(str(path))
    distances, ids = restored.search(vectors[:1], 1)
    assert ids[0][0] == 0 and distances[0][0] == 0
