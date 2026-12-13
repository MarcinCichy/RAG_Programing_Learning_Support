"""Offline regression tests with synthetic models/documents; no real user data."""
import hashlib
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import ai_service
import index_store
import rag_engine
import rebuild_verified_index as rebuild

OLD_REVISION = "c21050a7ef692090620a6d037dd736908f9c7cf6"


def snapshot_fixture(tmp_path):
    snapshot = tmp_path / "snapshots" / rag_engine.EMBEDDING_REVISION
    snapshot.mkdir(parents=True)
    names = ("config_sentence_transformers.json", "sentence_bert_config.json", "config.json",
             "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors")
    for name in names:
        (snapshot / name).write_text("{}", encoding="utf-8")
    modules = [{"idx": i, "name": str(i), "path": path, "type": "sentence_transformers.models." + kind}
               for i, (path, kind) in enumerate((("", "Transformer"), ("1_Pooling", "Pooling"),
                                                 ("2_Normalize", "Normalize")))]
    (snapshot / "modules.json").write_text(json.dumps(modules), encoding="utf-8")
    (snapshot / "1_Pooling").mkdir()
    (snapshot / "1_Pooling/config.json").write_text(json.dumps(
        {"word_embedding_dimension": 384, "pooling_mode_mean_tokens": True}), encoding="utf-8")
    return snapshot


def test_missing_pinned_revision_does_not_use_other_cached_snapshot(monkeypatch, tmp_path):
    (tmp_path / "snapshots" / OLD_REVISION).mkdir(parents=True)
    download = Mock(side_effect=FileNotFoundError("Pinned revision absent"))
    constructor = Mock(side_effect=AssertionError("Must fail before fallback construction"))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    with pytest.raises(rag_engine.EmbeddingModelUnavailableError):
        rag_engine.load_embedding_model(str(tmp_path), offline=True)
    assert download.call_args.kwargs["revision"] == rag_engine.EMBEDDING_REVISION
    assert download.call_args.kwargs["local_files_only"] is True
    assert download.call_args.kwargs["token"] is False
    constructor.assert_not_called()


@pytest.mark.parametrize("missing", ["modules.json", "1_Pooling/config.json", "model.safetensors"])
def test_incomplete_snapshot_fails_without_mean_pooling_fallback(monkeypatch, tmp_path, missing):
    snapshot = snapshot_fixture(tmp_path)
    (snapshot / missing).unlink()  # Synthetic test fixture only.
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **kw: str(snapshot)))
    constructor = Mock(side_effect=AssertionError("No fallback is allowed"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    with pytest.raises(rag_engine.EmbeddingModelConfigurationError):
        rag_engine.load_embedding_model(offline=True)
    constructor.assert_not_called()


def test_snapshot_must_include_normalize_module(monkeypatch, tmp_path):
    snapshot = snapshot_fixture(tmp_path)
    modules = json.loads((snapshot / "modules.json").read_text(encoding="utf-8"))[:-1]
    (snapshot / "modules.json").write_text(json.dumps(modules), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **kw: str(snapshot)))
    with pytest.raises(rag_engine.EmbeddingModelConfigurationError):
        rag_engine.embedding_snapshot(offline=True)


def test_full_snapshot_is_loaded_by_pinned_local_path(monkeypatch, tmp_path):
    snapshot = snapshot_fixture(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda **kw: str(snapshot)))
    model = SimpleNamespace(_modules={str(i): type(kind, (), {})() for i, kind in enumerate(
        ("Transformer", "Pooling", "Normalize"))}, get_sentence_embedding_dimension=lambda: 384)
    constructor = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    assert rag_engine.load_embedding_model(offline=True) is model
    assert constructor.call_args.args == (str(snapshot),)
    assert constructor.call_args.kwargs["local_files_only"] is True
    assert constructor.call_args.kwargs["trust_remote_code"] is False


def source_fixture(tmp_path, revision=OLD_REVISION, model=rag_engine.EMBEDDING_MODEL):
    import faiss
    config = dict(embedding_model=model, embedding_revision=revision, pipeline=1)
    generation = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    folder = tmp_path / generation
    folder.mkdir()
    vectors = np.zeros((84, 384), dtype="float32")
    vectors[:, 0] = 1
    index = faiss.IndexFlatL2(384)
    index.add(vectors)
    documents = [f"synthetic document {i}" for i in range(84)]
    (folder / "documents.json").write_text(json.dumps(documents), encoding="utf-8")
    faiss.write_index(index, str(folder / "index.faiss"))
    manifest = dict(schema=1, config=config, fingerprint=generation, count=84, dimension=384,
                    sha256={name: index_store.digest(folder / name) for name in ("documents.json", "index.faiss")})
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "CURRENT").write_text(generation, encoding="utf-8")
    return folder, documents, vectors


@pytest.mark.parametrize("revision,model", [(OLD_REVISION, rag_engine.EMBEDDING_MODEL),
                                          (rag_engine.EMBEDDING_REVISION, "other-model")])
def test_runtime_still_rejects_mismatched_index(tmp_path, revision, model):
    source_fixture(tmp_path, revision, model)
    with pytest.raises(ValueError, match="Niezgodny model"):
        index_store.load_index(tmp_path)


def test_comparison_checks_document_84_and_every_coordinate():
    vectors = np.zeros((84, 384), dtype="float32")
    vectors[:, 0] = 1
    candidate = vectors.copy()
    candidate[83, 383] = 5e-7
    report = rebuild.compare_vectors(vectors, candidate)
    assert report["all_match"] and len(report["per_document_max_abs_difference"]) == 84
    assert report["per_document_max_abs_difference"][-1] > 0
    candidate[83, 383] = 1e-4
    with pytest.raises(ValueError, match="comparison failed"):
        rebuild.compare_vectors(vectors, candidate)


def fake_rebuild_model(monkeypatch, tmp_path, vectors):
    snapshot = snapshot_fixture(tmp_path)
    model = SimpleNamespace(_modules={str(i): type(kind, (), {})() for i, kind in enumerate(
        ("Transformer", "Pooling", "Normalize"))}, encode=Mock(return_value=vectors.copy()))
    monkeypatch.setattr(rebuild, "embedding_snapshot", lambda *a, **kw: snapshot)
    monkeypatch.setattr(rebuild, "load_embedding_model", lambda *a, **kw: model)
    return model


def test_rebuild_creates_new_generation_and_preserves_source(monkeypatch, tmp_path):
    root = tmp_path / "index"
    root.mkdir()
    folder, documents, vectors = source_fixture(root)
    original = {name: (folder / name).read_bytes() for name in ("manifest.json", "documents.json", "index.faiss")}
    model = fake_rebuild_model(monkeypatch, tmp_path, vectors)
    result = rebuild.rebuild(root, "synthetic-cache", activate=False)
    assert result["generation"] != folder.name
    assert (root / "CURRENT").read_text() == folder.name
    assert all((folder / name).read_bytes() == value for name, value in original.items())
    model.encode.assert_called_once_with(documents, batch_size=8, convert_to_numpy=True, show_progress_bar=False)
    new_folder, manifest = index_store.load_manifest(root, result["generation"])
    assert manifest["config"]["embedding_revision"] == rag_engine.EMBEDDING_REVISION
    assert manifest["config"]["rebuild"]["source_generation"] == folder.name
    proof = json.loads((new_folder / "verification.json").read_text(encoding="utf-8"))
    assert proof["all_match"] and proof["reencoded"] and proof["documents"] == 84
    assert index_store.load_index(root, result["generation"])[0] == documents
    second = rebuild.rebuild(root, "synthetic-cache", folder.name, activate=True)
    assert second["generation"] == result["generation"]
    assert (root / "CURRENT").read_text() == result["generation"]
    assert all((folder / name).read_bytes() == value for name, value in original.items())


def test_mismatch_does_not_publish_or_change_current(monkeypatch, tmp_path):
    root = tmp_path / "index"
    root.mkdir()
    folder, _, vectors = source_fixture(root)
    vectors[-1, -1] = 0.1
    fake_rebuild_model(monkeypatch, tmp_path, vectors)
    with pytest.raises(ValueError, match="comparison failed"):
        rebuild.rebuild(root, "synthetic-cache", activate=True)
    assert (root / "CURRENT").read_text() == folder.name
    assert sorted(p.name for p in root.iterdir()) == sorted([folder.name, "CURRENT"])


def test_verification_report_checksum_is_validated(monkeypatch, tmp_path):
    root = tmp_path / "index"
    root.mkdir()
    folder, _, vectors = source_fixture(root)
    fake_rebuild_model(monkeypatch, tmp_path, vectors)
    result = rebuild.rebuild(root, "synthetic-cache")
    (root / result["generation"] / "verification.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Uszkodzone"):
        index_store.load_index(root, result["generation"])


@pytest.mark.parametrize("status", [429, 503, "SECRET status"])
def test_diagnostics_log_only_exception_type_and_safe_status(monkeypatch, caplog, status):
    class SyntheticAPIError(RuntimeError):
        status_code = status
        def __str__(self):
            raise AssertionError("Exception text must never be logged")
    error = SyntheticAPIError("SECRET key, SECRET conversation, SECRET request URL")
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "_data", (["synthetic"], object()))
    monkeypatch.setattr(ai_service, "generate_answer", Mock(side_effect=error))
    with caplog.at_level(logging.WARNING, logger="ai_service"):
        result = ai_service.answer_question("SECRET question", history=[{"user": "SECRET", "bot": "SECRET"}])
    assert not result.success and result.http_status == 503
    assert "SyntheticAPIError" in caplog.text
    assert f"api_http_status={status if type(status) is int else None}" in caplog.text
    assert "SECRET" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_service_initializes_model_before_faiss_search(monkeypatch):
    order = []
    monkeypatch.setattr(ai_service, "_data", None)
    monkeypatch.setattr(ai_service, "availability", lambda: None)
    monkeypatch.setattr(ai_service, "get_embedding_model", lambda: order.append("model"))
    def load():
        order.append("index")
        return ["synthetic"], object()
    monkeypatch.setattr(ai_service, "load_index", load)
    monkeypatch.setattr(ai_service, "generate_answer", lambda *a, **kw: "synthetic answer")
    assert ai_service.answer_question("synthetic question").success
    assert order == ["model", "index"]
