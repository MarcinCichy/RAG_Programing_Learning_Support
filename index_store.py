"""Versioned, checksummed artifacts; never deserialize pickle files."""
import hashlib
import json
import os
from pathlib import Path


def index_dir():
    return Path(os.getenv("RAG_INDEX_DIR", "data/index"))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(root, generation=None):
    root = Path(root)
    pointer = generation or (root / "CURRENT").read_text(encoding="utf-8").strip()
    if len(pointer) != 64 or any(c not in "0123456789abcdef" for c in pointer):
        raise ValueError("Niepoprawny identyfikator indeksu")
    folder = root / pointer
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != 1 or manifest["fingerprint"] != pointer:
        raise ValueError("Nieobsługiwany format indeksu")
    if hashlib.sha256(json.dumps(manifest["config"], sort_keys=True).encode()).hexdigest() != pointer:
        raise ValueError("Uszkodzony manifest")
    names = ["documents.json", "index.faiss"]
    if "verification.json" in manifest["sha256"]:
        names.append("verification.json")
    for name in names:
        if digest(folder / name) != manifest["sha256"][name]:
            raise ValueError("Uszkodzone dane indeksu")
    return folder, manifest


def load_index(root=None, generation=None):
    from rag_engine import EMBEDDING_MODEL, EMBEDDING_REVISION
    folder, manifest = load_manifest(root or index_dir(), generation)
    if (manifest["config"]["embedding_model"] != EMBEDDING_MODEL
            or manifest["config"]["embedding_revision"] != EMBEDDING_REVISION):
        raise ValueError("Niezgodny model embeddingów")
    documents = json.loads((folder / "documents.json").read_text(encoding="utf-8"))
    if not isinstance(documents, list) or not documents or any(
            not isinstance(d, str) or not d.strip() for d in documents):
        raise ValueError("Niepoprawne dokumenty")
    import faiss
    import numpy as np
    index = faiss.read_index(str(folder / "index.faiss"))
    if (index.d != 384 or manifest["dimension"] != 384 or index.ntotal != len(documents)
            or manifest["count"] != len(documents) or not isinstance(index, faiss.IndexFlatL2)):
        raise ValueError("Niezgodne wymiary lub liczba dokumentów indeksu")
    # Test binary index on this architecture without embedding downloads or API calls.
    distances, ids = index.search(np.asarray([index.reconstruct(0)], dtype="float32"), 1)
    if ids[0][0] < 0 or not np.isfinite(distances[0][0]) or abs(distances[0][0]) > 1e-4:
        raise ValueError("Test zgodności FAISS nie powiódł się")
    return documents, index
