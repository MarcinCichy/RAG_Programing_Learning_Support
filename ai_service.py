"""Lazy RAG runtime; conversation context is supplied per request and never cached here."""
import os
from dataclasses import dataclass
from threading import Lock
from index_store import index_dir, load_index, load_manifest
from rag_engine import generate_answer, question_error

_data = None
_lock = Lock()


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    success: bool
    http_status: int = 200


def availability():
    if not os.getenv("OPENAI_API_KEY", "").strip():
        return "Funkcje AI są niedostępne: nie skonfigurowano OPENAI_API_KEY. Historia rozmów działa."
    try:
        load_manifest(index_dir())
    except Exception:
        return "Funkcje AI są niedostępne: brak poprawnego indeksu. Uruchom prepare_index.py. Historia rozmów działa."
    return None


def answer_question(question, history=None):
    global _data
    error = question_error(question)
    if error:
        return AnswerResult(error, False, 400)
    unavailable = availability()
    if unavailable:
        return AnswerResult(unavailable, False, 503)
    try:
        with _lock:
            if _data is None:
                _data = load_index()
            documents, index = _data
            # A single worker and lock bound concurrent inference memory usage on the Pi.
            answer = generate_answer(question, documents, index, history=history)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty AI response")
            return AnswerResult(answer, True)
    except Exception:
        return AnswerResult(
            "Funkcje AI są chwilowo niedostępne. Sprawdź indeks (check_index.py), "
            "lokalny model, konfigurację API i połączenie. Historia rozmów działa.", False, 503)
