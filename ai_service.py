"""Lazy RAG runtime; conversation context is supplied per request and never cached here."""
import os
import logging
from dataclasses import dataclass
from threading import Lock
from index_store import index_dir, load_index, load_manifest
from rag_engine import (generate_answer, get_embedding_model, question_error,
                        EmbeddingModelUnavailableError, EmbeddingModelConfigurationError,
                        EmbeddingInferenceError, IndexSearchError)

_data = None
_lock = Lock()
logger = logging.getLogger(__name__)


ERROR_MESSAGES = {
    "credit_balance_exhausted": "Brak środków na koncie OpenAI API. Poproś opiekuna o doładowanie salda API, a następnie wyślij pytanie ponownie.",
    "insufficient_quota": "OpenAI zgłasza brak dostępnej kwoty API (np. wyczerpane środki). Poproś opiekuna o sprawdzenie salda API i limitów rozliczeniowych.",
    "organization_spend_limit_exceeded": "Osiągnięto limit wydatków organizacji OpenAI. Poproś opiekuna o sprawdzenie limitu organizacji lub zaczekaj na jego odnowienie.",
    "project_spend_limit_exceeded": "Osiągnięto limit wydatków projektu OpenAI. Poproś opiekuna o sprawdzenie limitu tego projektu lub zaczekaj na jego odnowienie.",
    "api_key_spend_limit_exceeded": "Osiągnięto limit wydatków klucza API. Poproś opiekuna o sprawdzenie limitu klucza w ustawieniach projektu lub zaczekaj na jego odnowienie.",
    "organization_usage_limit_exceeded": "Wyczerpano przyznany organizacji limit użycia OpenAI API. Poproś opiekuna o sprawdzenie przyznanego limitu i możliwości jego zwiększenia.",
    "rate_limit_exceeded": "Chwilowo przekroczono limit zapytań lub tokenów OpenAI. Odczekaj chwilę i wyślij pytanie ponownie; możesz też skrócić pytanie.",
    "unknown_limit": "OpenAI zwróciło nierozpoznany limit API (429). Poproś opiekuna o sprawdzenie salda i limitów API. Sam kod 429 nie określa przyczyny.",
    "authentication": "Klucz OpenAI API jest nieprawidłowy lub wygasł. Poproś opiekuna o sprawdzenie konfiguracji OPENAI_API_KEY.",
    "permission": "Brak uprawnień do operacji lub modelu OpenAI. Poproś opiekuna o sprawdzenie uprawnień klucza i projektu.",
    "timeout": "Upłynął czas oczekiwania na odpowiedź OpenAI. Sprawdź połączenie z internetem i spróbuj ponownie za chwilę.",
    "connection": "Nie można połączyć się z OpenAI. Sprawdź połączenie z internetem i spróbuj ponownie za chwilę.",
    "service": "Usługa OpenAI jest chwilowo niedostępna. Odczekaj chwilę i spróbuj ponownie; opiekun może sprawdzić status.openai.com.",
    "request": "OpenAI odrzuciło zapytanie. Poproś opiekuna o sprawdzenie nazwy modelu OPENAI_MODEL i parametrów API.",
    "model_not_found": "Nie znaleziono wybranego modelu OpenAI. Poproś opiekuna o sprawdzenie nazwy OPENAI_MODEL i dostępu do tego modelu.",
    "local_model": "Błąd lokalnego modelu embeddingów. Poproś opiekuna o sprawdzenie kompletnego cache przypiętej rewizji i konfiguracji modelu.",
    "local_index": "Błąd lokalnego indeksu FAISS. Poproś opiekuna o uruchomienie check_index.py i sprawdzenie zgodności indeksu z modelem.",
    "unknown": "Nie udało się wygenerować odpowiedzi AI. Poproś opiekuna o sprawdzenie konfiguracji i bezpiecznych danych diagnostycznych w logach.",
}
# Only fixed, recognized identifiers can leave the SDK exception. Never log arbitrary API strings.
KNOWN_API_CODES = frozenset((
    "credit_balance_exhausted", "insufficient_quota", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded",
    "rate_limit_exceeded", "slow_down", "requests", "tokens", "invalid_api_key", "permission_denied",
    "insufficient_permissions", "model_not_found", "server_error", "service_unavailable", "invalid_request_error"))


def safe_http_status(error):
    status = getattr(error, "status_code", None)
    if type(status) is not int or not 100 <= status <= 599:
        return None
    return status


def recognized_api_code(error):
    body = getattr(error, "body", None)
    body = body if isinstance(body, dict) else {}
    nested = body.get("error")
    nested = nested if isinstance(nested, dict) else {}
    # Specific codes take precedence over broader types (e.g. project limit + insufficient_quota).
    for field in ("code", "type"):
        for value in (getattr(error, field, None), nested.get(field), body.get(field)):
            if type(value) is str and value in KNOWN_API_CODES:
                return value
    return None


def failure_details(error, stage="generation"):
    if stage == "model" or isinstance(error, (
            EmbeddingModelUnavailableError, EmbeddingModelConfigurationError, EmbeddingInferenceError)):
        return None, None, ERROR_MESSAGES["local_model"]
    if stage == "index" or isinstance(error, IndexSearchError):
        return None, None, ERROR_MESSAGES["local_index"]
    # Lazy import: starting Flask or diagnosing missing local artifacts does not import the SDK.
    from openai import (APITimeoutError, APIConnectionError, AuthenticationError,
                        PermissionDeniedError, RateLimitError, InternalServerError, BadRequestError, NotFoundError)
    status = safe_http_status(error)
    code = recognized_api_code(error)
    if isinstance(error, (APITimeoutError, TimeoutError)):
        category = "timeout"
    elif isinstance(error, (APIConnectionError, ConnectionError)):
        category = "connection"
    elif status == 401 or isinstance(error, AuthenticationError):
        category = "authentication"
    elif status == 403 or isinstance(error, PermissionDeniedError):
        category = "permission"
    elif code in ("credit_balance_exhausted", "insufficient_quota", "organization_spend_limit_exceeded",
                  "project_spend_limit_exceeded", "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded"):
        category = code
    elif code in ("rate_limit_exceeded", "slow_down") or (status == 429 and code in ("requests", "tokens")):
        category = "rate_limit_exceeded"
    elif status == 429 or isinstance(error, RateLimitError):
        category = "unknown_limit"
    elif (status is not None and status >= 500) or isinstance(error, InternalServerError):
        category = "service"
    elif status == 404 or isinstance(error, NotFoundError):
        category = "model_not_found"
    elif status in (400, 422) or isinstance(error, BadRequestError):
        category = "request"
    else:
        category = "unknown"
    return status, code, ERROR_MESSAGES[category]


def log_generation_failure(error, status=None, code=None):
    """No exception text, traceback, headers, request body, or unrecognized identifiers."""
    status = status if type(status) is int and 100 <= status <= 599 else None
    code = code if type(code) is str and code in KNOWN_API_CODES else None
    logger.warning("AI generation failed: exception_type=%s api_http_status=%s error_code=%s",
                   type(error).__name__, status, code)


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    success: bool
    http_status: int = 200


def failure_result(error, stage="generation"):
    status, code, message = failure_details(error, stage)
    log_generation_failure(error, status, code)
    return AnswerResult(message, False, 503)


def availability():
    if not os.getenv("OPENAI_API_KEY", "").strip():
        return "Funkcje AI są niedostępne: nie skonfigurowano OPENAI_API_KEY. Historia rozmów działa."
    try:
        load_manifest(index_dir())
    except Exception as error:
        return failure_result(error, "index").answer
    return None


def answer_question(question, history=None):
    global _data
    error = question_error(question)
    if error:
        return AnswerResult(error, False, 400)
    unavailable = availability()
    if unavailable:
        return AnswerResult(unavailable, False, 503)
    stage = "model"
    try:
        with _lock:
            if _data is None:
                # Initialize Torch before FAISS's first search (avoids OpenMP DLL conflict on Windows).
                # Still lazy: only a valid AI request reaches this point, and the model is a singleton.
                get_embedding_model()
                stage = "index"
                _data = load_index()
            documents, index = _data
            # A single worker and lock bound concurrent inference memory usage on the Pi.
            stage = "generation"
            answer = generate_answer(question, documents, index, history=history)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty AI response")
            return AnswerResult(answer, True)
    except Exception as error:
        return failure_result(error, stage)
