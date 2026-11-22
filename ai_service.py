"""Lazy runtime state, isolated from preparation and conversation history."""
import os
from threading import Lock
from index_store import index_dir, load_index, load_manifest
from rag_engine import generate_answer

_data = None
_lock = Lock()


def availability():
    if not os.getenv("OPENAI_API_KEY", "").strip():
        return "Funkcje AI są niedostępne: nie skonfigurowano OPENAI_API_KEY. Historia rozmów działa."
    try:
        load_manifest(index_dir())
    except Exception:
        return "Funkcje AI są niedostępne: brak poprawnego indeksu. Uruchom prepare_index.py. Historia rozmów działa."
    return None


def answer_question(question):
    global _data
    if not question.strip():
        return "Proszę zadać pytanie."
    unavailable = availability()
    if unavailable:
        return unavailable
    try:
        with _lock:
            if _data is None:
                _data = load_index()
            documents, index = _data
            # A single worker and lock bound concurrent inference memory usage on the Pi.
            return generate_answer(question, documents, index)
    except Exception:
        return ("Funkcje AI są chwilowo niedostępne. Sprawdź indeks (check_index.py), "
                "lokalny model, konfigurację API i połączenie. Historia rozmów działa.")
