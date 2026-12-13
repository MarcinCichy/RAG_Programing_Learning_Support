"""Offline-only: verify every stored vector and rebuild a new immutable generation.

Uses saved documents, never PDF, OpenAI, or conversation files. Run on the preparation machine.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path

from index_store import digest, index_dir, load_index, load_manifest
from prepare_index import package_versions, write_json
from rag_engine import EMBEDDING_MODEL, EMBEDDING_REVISION, embedding_snapshot, load_embedding_model

ABSOLUTE_TOLERANCE = 1e-6
COSINE_TOLERANCE = 1e-6


def compare_vectors(stored, actual):
    import numpy as np
    if stored.shape != actual.shape or not np.isfinite(stored).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid embedding arrays")
    reference = stored.astype("float64")
    candidate = actual.astype("float64")
    norms = np.linalg.norm(reference, axis=1) * np.linalg.norm(candidate, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero embedding")
    difference = np.abs(reference - candidate)
    cosine = np.sum(reference * candidate, axis=1) / norms
    report = dict(documents=len(stored), dimension=stored.shape[1],
                  absolute_tolerance=ABSOLUTE_TOLERANCE, relative_tolerance=0,
                  cosine_tolerance=COSINE_TOLERANCE,
                  max_abs_difference=float(difference.max()),
                  mean_abs_difference=float(difference.mean()),
                  minimum_cosine_similarity=float(cosine.min()),
                  per_document_max_abs_difference=difference.max(axis=1).tolist(),
                  all_match=bool(np.all(difference <= ABSOLUTE_TOLERANCE)
                                 and np.all(cosine >= 1 - COSINE_TOLERANCE)))
    if not report["all_match"]:
        raise ValueError("Embedding comparison failed; no generation created")
    return report


def rebuild(root, cache_folder, source_generation=None, activate=False):
    import faiss
    import numpy as np
    root = Path(root)
    source, original = load_manifest(root, source_generation)
    if original["config"]["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Unexpected source embedding model")
    # Deliberately read the old declared revision here, not through runtime's compatibility gate.
    # Every vector must pass comparison with the actual pinned model before anything is published.
    documents = json.loads((source / "documents.json").read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents or any(
            not isinstance(d, str) or not d.strip() for d in documents):
        raise ValueError("Invalid saved documents")
    old_index = faiss.read_index(str(source / "index.faiss"))
    if (not isinstance(old_index, faiss.IndexFlatL2) or old_index.d != 384
            or original["dimension"] != 384 or old_index.ntotal != len(documents)
            or original["count"] != len(documents)):
        raise ValueError("Invalid source index")
    snapshot = embedding_snapshot(cache_folder, offline=True)
    model = load_embedding_model(cache_folder, offline=True)
    actual = model.encode(documents, batch_size=8, convert_to_numpy=True,
                          show_progress_bar=False).astype("float32")
    stored = np.stack([old_index.reconstruct(i) for i in range(old_index.ntotal)])
    report = compare_vectors(stored, actual)
    report.update(embedding_model=EMBEDDING_MODEL, embedding_revision=EMBEDDING_REVISION,
                  source_generation=original["fingerprint"],
                  source_declared_revision=original["config"]["embedding_revision"],
                  source_index_sha256=digest(source / "index.faiss"),
                  documents_sha256=digest(source / "documents.json"),
                  model_modules=[type(module).__name__ for module in model._modules.values()],
                  snapshot_files_sha256={str(path.relative_to(snapshot)).replace("\\", "/"): digest(path)
                                         for path in sorted(snapshot.rglob("*")) if path.is_file() and path.name != "README.md"},
                  local_files_only=True, reencoded=True, batch_size=8,
                  packages=package_versions())
    config = dict(original["config"])
    config.update(embedding_revision=EMBEDDING_REVISION, packages=package_versions(),
                  rebuild=dict(version=1, method="reencode_saved_documents",
                               source_generation=original["fingerprint"],
                               source_index_sha256=report["source_index_sha256"],
                               documents_sha256=report["documents_sha256"]))
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    destination = root / fingerprint
    lock = root / "prepare.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        if not destination.exists():
            # Reconstruct the binary index from fresh embeddings, not by relabeling old files.
            new_index = faiss.IndexFlatL2(actual.shape[1])
            new_index.add(actual)
            with tempfile.TemporaryDirectory(prefix="verified-build-", dir=root) as temporary:
                folder = Path(temporary)
                shutil.copyfile(source / "documents.json", folder / "documents.json")
                faiss.write_index(new_index, str(folder / "index.faiss"))
                write_json(folder / "verification.json", report)
                manifest = dict(schema=1, fingerprint=fingerprint, config=config,
                                count=len(documents), dimension=new_index.d,
                                producer=dict(python=platform.python_version(), system=platform.system(),
                                              machine=platform.machine()),
                                sha256={name: digest(folder / name)
                                        for name in ("documents.json", "index.faiss", "verification.json")})
                write_json(folder / "manifest.json", manifest)
                os.replace(folder, destination)
        validated_docs, validated_index = load_index(root, fingerprint)
        if validated_docs != documents:
            raise ValueError("Published documents mismatch")
        compare_vectors(np.stack([validated_index.reconstruct(i) for i in range(validated_index.ntotal)]), actual)
        # Ensure source metadata and artifacts have not changed during verification.
        if load_manifest(root, original["fingerprint"])[1] != original:
            raise ValueError("Source generation changed")
        if activate:
            pointer = root / "CURRENT.tmp"
            pointer.write_text(fingerprint, encoding="utf-8")
            os.replace(pointer, root / "CURRENT")
    finally:
        lock.unlink()
    return dict(generation=fingerprint, source_generation=original["fingerprint"],
                activated=activate, documents=report["documents"], dimension=report["dimension"],
                absolute_tolerance=ABSOLUTE_TOLERANCE, max_abs_difference=report["max_abs_difference"],
                minimum_cosine_similarity=report["minimum_cosine_similarity"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", default=str(index_dir()))
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--source-generation")
    parser.add_argument("--activate", action="store_true", help="Atomically update CURRENT after verification")
    args = parser.parse_args(argv)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import socket
    def blocked(*args, **kwargs):
        raise RuntimeError("Network disabled in offline index rebuild")
    socket.socket.connect = blocked
    socket.socket.connect_ex = blocked
    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    try:
        print(json.dumps(rebuild(args.index_dir, args.model_cache, args.source_generation, args.activate), indent=2))
    except Exception as error:
        parser.exit(1, f"Offline rebuild failed ({type(error).__name__}). No API requests were made.\n")


if __name__ == "__main__":
    main()
