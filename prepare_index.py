"""Explicit offline preparation CLI. Importing this module performs no work."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import tempfile
from pathlib import Path

from index_store import digest, index_dir, load_index, load_manifest
from pdf_processor import extract_text_from_pdf
from rag_engine import (EMBEDDING_MODEL, EMBEDDING_REVISION, SIMPLIFY_PROMPT, create_faiss_index,
                        get_embedding_model, openai_model, simplify_text)

PIPELINE_VERSION = 1


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def split_text(text, limit, tokenizer):
    """Split on Unicode character boundaries with a strict token limit, preserving code."""
    if limit < 1:
        raise ValueError("Limit tokenów musi być dodatni")
    chunks = []
    while text:
        low, high = 1, len(text)
        end = 0
        while low <= high:
            middle = (low + high) // 2
            if len(tokenizer.encode(text[:middle])) <= limit:
                end = middle
                low = middle + 1
            else:
                high = middle - 1
        if not end:
            raise ValueError("Limit tokenów zbyt mały dla znaku Unicode")
        chunk, text = text[:end], text[end:]
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def tokenizer_for(model):
    import tiktoken
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    class Tokenizer:
        def encode(self, text):
            return encoding.encode(text, disallowed_special=())
    return Tokenizer()


def package_versions():
    result = {}
    for package in ("faiss-cpu", "sentence-transformers", "transformers", "torch",
                    "numpy", "openai", "PyPDF2", "tiktoken"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "unavailable"
    return result


def prepare(args):
    if not 1 <= args.start_page <= args.end_page or args.chunk_tokens < 1:
        raise ValueError("Niepoprawny zakres stron lub limit tokenów")
    if any(p is not None and (p < 0 or not math.isfinite(p))
           for p in (args.input_price, args.output_price)):
        raise ValueError("Ceny nie mogą być ujemne")
    config = dict(pipeline=PIPELINE_VERSION, pdf_sha256=digest(args.pdf),
                  start_page=args.start_page, end_page=args.end_page,
                  chunk_tokens=args.chunk_tokens, simplify=args.simplify,
                  model=args.model if args.simplify else None,
                  prompt=SIMPLIFY_PROMPT if args.simplify else None,
                  embedding_model=EMBEDDING_MODEL, embedding_revision=EMBEDDING_REVISION,
                  packages=package_versions(),
                  max_completion_tokens=1024)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    root = Path(args.output)
    # Cache check precedes extraction, tokenization and model initialization.
    if not args.estimate and (root / fingerprint).exists():
        load_index(root, fingerprint)
        pointer = root / "CURRENT.tmp"
        pointer.write_text(fingerprint, encoding="utf-8")
        os.replace(pointer, root / "CURRENT")
        return {"status": "cached", "fingerprint": fingerprint}
    tokenizer = tokenizer_for(args.model)
    chunks = split_text(extract_text_from_pdf(args.pdf, args.start_page, args.end_page),
                        args.chunk_tokens, tokenizer)
    if not chunks:
        raise ValueError("Wybrany zakres PDF nie zawiera tekstu")
    if args.estimate:
        # Includes prompt and approximate chat framing; output is a configured ceiling.
        input_tokens = sum(len(tokenizer.encode(c)) for c in chunks)
        input_tokens += len(chunks) * (len(tokenizer.encode(SIMPLIFY_PROMPT)) + 16)
        output_tokens = len(chunks) * 1024
        cost = None if args.input_price is None or args.output_price is None else (
            input_tokens * args.input_price + output_tokens * args.output_price) / 1_000_000
        return {"status": "estimate", "requests": len(chunks) if args.simplify else 0,
                "input_tokens_approx": input_tokens if args.simplify else 0,
                "output_token_budget": output_tokens if args.simplify else 0,
                "estimated_cost": cost if args.simplify else 0,
                "prices_per_million": [args.input_price, args.output_price],
                "note": "Szacunek, nie wycena API; ceny podaje użytkownik. Brak zapytań i zapisu indeksu."}
    if args.simplify and not os.getenv("OPENAI_API_KEY", "").strip():
        raise ValueError("Upraszczanie wymaga OPENAI_API_KEY; użyj --estimate do oszacowania")
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "prepare.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        # Interrupted runs retain completed simplifications and do not pay for them again.
        cache = root / "simplified" / fingerprint
        documents = []
        embedding = get_embedding_model()
        class EmbeddingTokenizer:
            def encode(self, text):
                return embedding.tokenizer.encode(text, add_special_tokens=False)
        for number, chunk in enumerate(chunks):
            if args.simplify:
                cache.mkdir(parents=True, exist_ok=True)
                saved = cache / f"{number}.json"
                if saved.exists():
                    chunk = json.loads(saved.read_text(encoding="utf-8"))
                else:
                    chunk = simplify_text(chunk, args.model)
                    if not isinstance(chunk, str) or not chunk.strip():
                        raise ValueError("AI zwróciło pusty fragment")
                    write_json(saved, chunk)
            if not isinstance(chunk, str) or not chunk.strip():
                raise ValueError("Niepoprawny fragment w pamięci podręcznej")
            # Prevent silent truncation at MiniLM's 256-token limit, also after simplification.
            documents.extend(split_text(chunk, min(254, embedding.max_seq_length - 2),
                                        EmbeddingTokenizer()))
        index, documents = create_faiss_index(documents)
        import faiss
        with tempfile.TemporaryDirectory(prefix="build-", dir=root) as temporary:
            folder = Path(temporary)
            write_json(folder / "documents.json", documents)
            faiss.write_index(index, str(folder / "index.faiss"))
            manifest = dict(schema=1, fingerprint=fingerprint, config=config,
                            count=len(documents), dimension=index.d,
                            producer=dict(python=platform.python_version(),
                                          system=platform.system(), machine=platform.machine()),
                            sha256={name: digest(folder / name)
                                    for name in ("documents.json", "index.faiss")})
            write_json(folder / "manifest.json", manifest)
            destination = root / fingerprint
            if destination.exists():
                raise ValueError("Wersja indeksu już istnieje; sprawdź ją przed ponownym przygotowaniem")
            # Rename only a complete generation; CURRENT is published last.
            os.replace(folder, destination)
        pointer = root / "CURRENT.tmp"
        pointer.write_text(fingerprint, encoding="utf-8")
        os.replace(pointer, root / "CURRENT")
        return {"status": "prepared", "documents": len(documents), "fingerprint": fingerprint}
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Przygotuj indeks bez uruchamiania Flaska")
    parser.add_argument("--pdf", default="Docs/Code_the_Classics-book.pdf")
    parser.add_argument("--start-page", type=int, default=82)
    parser.add_argument("--end-page", type=int, default=114)
    parser.add_argument("--chunk-tokens", type=int, default=180)
    parser.add_argument("--output", default=str(index_dir()))
    parser.add_argument("--model", default=openai_model())
    parser.add_argument("--simplify", action="store_true", help="Świadoma zgoda na płatne zapytania OpenAI")
    parser.add_argument("--estimate", action="store_true", help="Tylko szacowanie; zero zapytań API")
    parser.add_argument("--input-price", type=float, help="Cena za milion tokenów wejściowych")
    parser.add_argument("--output-price", type=float, help="Cena za milion tokenów wyjściowych")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(prepare(args), ensure_ascii=False, indent=2))
    except Exception as error:
        # Do not print SDK exception text: it may contain request content or credentials.
        parser.exit(1, f"Przygotowanie nie powiodło się ({type(error).__name__}). "
                       "Sprawdź zakres stron, pliki, konfigurację i zależności.\n")


if __name__ == "__main__":
    main()
