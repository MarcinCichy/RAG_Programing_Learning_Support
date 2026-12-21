# Architektura RAG Programming Learning

Stan Stage 3A, gałąź `feature/stage3-modern-ui`, punkt wyjścia `main` / `2f9e2aa`. Dokument opisuje kod w tym repozytorium. Aplikacja pomaga po polsku uczyć się Pythona i tworzyć grę Frogger na podstawie „Code the Classics”.

## Mapa plików

| Plik lub katalog | Odpowiedzialność |
| --- | --- |
| `app.py` | Serwer Flask, endpointy WWW, wybrana rozmowa, odczyt i atomowy zapis historii. `GET /` przekazuje też bezpieczny stan początkowy interfejsu. |
| `templates/index.html` | Układ strony, etykiety, ikony SVG, powitanie, przykładowe pytania i panel informacji. Stan początkowy jest osadzany przez Jinja `tojson`. |
| `static/app.js` | Obsługa formularza, rozmów, statusów, menu mobilnego i kopiowania. Bezpieczne renderowanie tekstu oraz lekkie podświetlanie Pythona. |
| `static/styles.css` | Domyślny ciemny motyw, responsywny układ, wiadomości i bloki kodu. Nie wymaga kompilacji. |
| `ai_service.py` | Koordynacja pojedynczego żądania AI, leniwe ładowanie danych, blokada równoległej inferencji, wynik `AnswerResult`, klasyfikacja i bezpieczne logowanie błędów. |
| `rag_engine.py` | Singleton MiniLM, kontrola przypiętego snapshotu, ograniczanie kontekstu, embedding pytania, wyszukiwanie FAISS i wywołanie OpenAI SDK. |
| `index_store.py` | Odczyt `CURRENT`, manifestu, dokumentów i FAISS; kontrola SHA-256, nazwy/re­wizji modelu, liczby dokumentów, wymiaru i wyszukiwania. |
| `prepare_index.py` | Jawne polecenie przygotowania PDF, dzielenia materiału, opcjonalnego upraszczania i zapisu wersjonowanego indeksu. Import modułu nie uruchamia przygotowania. |
| `pdf_processor.py` | Ekstrakcja tekstu z wybranego zakresu stron PDF. |
| `rebuild_verified_index.py` | Kontrolowane porównanie wszystkich embeddingów z lokalnym modelem i przygotowanie nowej generacji z zapisanych dokumentów, bez PDF i OpenAI. |
| `check_index.py` | Samodzielna kontrola gotowej generacji FAISS, bez wywołań OpenAI i pobierania modelu. |
| `main.py` | Prosty interfejs konsolowy; nie wybiera zapisanych rozmów i nie prowadzi trwałej historii. |
| `preview_ui.py` | Osobny serwer demonstracyjny na loopback. Własne dane w pamięci, brak importów silnika, brak odczytu kluczy i prawdziwej historii. |
| `tests/` | Testy offline, syntetyczne historie, mockowane SDK oraz testy skryptu UI w Node.js z atrapą DOM blokującą niebezpieczne operacje HTML. |
| `requirements.txt`, `requirements-dev.txt` | Biblioteki aplikacji oraz pytest do pracy deweloperskiej. Frontend nie potrzebuje npm ani bundlera. |
| `Dockerfile`, `.dockerignore` | Obraz Python 3.11 Bookworm z pojedynczym workerem Gunicorn. Biała lista plików wyklucza dane i sekrety z kontekstu budowania. |
| `compose.yaml` | Port i montowanie trwałych danych/modelu, konfiguracja z zewnętrznego `.env`. |
| `.env.example` | Przykład nazw konfiguracji; nie zawiera rzeczywistego klucza. |
| `README.md` | Instrukcje przygotowania danych, konfiguracji i poprzednie raporty walidacji. |
| `STAGE_3A_REPORT.md`, `Screenshots/stage3a-*.png` | Raport zmian UI i obrazy z izolowanego podglądu. |

## Droga pytania od przeglądarki do odpowiedzi

1. Flask renderuje `index.html`. `ui_state` zawiera identyfikatory rozmów, wybraną rozmowę, opis konfiguracji AI, dozwoloną nazwę modelu i znacznik podglądu. Nie zawiera klucza API.
2. Przeglądarka pobiera lokalne CSS i JS. Sam start UI nie wysyła pytania ani zapytania do OpenAI. Jeśli rozmowa jest już wybrana, pobiera jej wiadomości przez istniejący `/load_conversation`.
3. Przykładowe pytanie tylko wypełnia textarea. Dopiero wysłanie formularza inicjuje operację. Przy braku wybranej rozmowy UI tworzy nową przez `/new_conversation`, a następnie wysyła formularz do `/ask`.
4. `/ask` waliduje pytanie. Zapamiętuje identyfikator oraz obiekt wybranej rozmowy i robi ograniczoną kopię jej historii. Nie dopisuje pytania przed wygenerowaniem odpowiedzi.
5. `ai_service.answer_question` sprawdza konfigurację. Przy pierwszym poprawnym żądaniu inicjalizuje singleton lokalnego modelu, a potem ładuje gotowy indeks i dokumenty. Ta kolejność zapobiega zaobserwowanemu na Windowsie konfliktowi OpenMP. Start/import Flaska nie ładuje wag ani FAISS.
6. MiniLM `all-MiniLM-L6-v2`, przypięty do rewizji `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, zamienia aktualne pytanie na wektor 384 liczb. Model działa lokalnie na CPU i jest ponownie używany.
7. FAISS wyszukuje maksymalnie dwa fragmenty książki dla tego wektora. Fragmenty są dołączane do bieżącego pytania; wcześniejsze pary rozmowy są dodatkowymi wiadomościami `user`/`assistant`.
8. OpenAI otrzymuje prompt nauczyciela, ograniczoną historię i pytanie z materiałem RAG. Model OpenAI określa `OPENAI_MODEL`. Wyjście jest ograniczone do 1024 tokenów, timeout wynosi 45 s, automatyczne ponowienia są wyłączone.
9. `AnswerResult` rozróżnia sukces i błąd. Tylko sukces powoduje dopisanie pary `user`/`bot` w tej samej rozmowie i atomowy zapis pliku. Błąd zapisu wycofuje dopisanie w pamięci.
10. Frontend wyświetla `answer`, obsługując również HTTP 400 i 503. Nie interpretuje treści jako HTML. Błąd jest opisany jako nieudana wymiana; pytanie zostaje w polu, aby można było świadomie ponowić próbę.

## Kontrakt HTTP

| Metoda i ścieżka | Dane wejściowe | Odpowiedź |
| --- | --- | --- |
| `GET /` | Brak | HTML z `ui_state`. |
| `POST /new_conversation` | Brak | `conversation_id`, `conversations` — lista identyfikatorów. |
| `POST /load_conversation` | JSON: `conversation_id` | `conversation_id`, `messages` — lista par `user`/`bot`. |
| `POST /delete_conversation` | JSON: `conversation_id` | `status: deleted`, `conversation_id`, `conversations`. |
| `POST /ask` | Formularz URL-encoded: `question` | Dokładnie `question`, `answer`. Sukces 200, błędne pytanie 400, błąd AI/zapisu 503. |
| `POST /reset` | Brak | `status: reset`; działa na wybraną rozmowę. |
| `POST /exit` | Brak | `message`, `conversation_count`, `questions_asked`, `openai_balance`. |

`/exit` zwraca podsumowanie. Jego hook Werkzeug nie zatrzymuje Gunicorna. W UI „Zakończ sesję” blokuje dalsze wysyłanie do odświeżenia strony. Aplikacja nie pobiera salda OpenAI; pole `openai_balance` opisuje niedostępność danych.

## Historia i pamięć konwersacyjna

Istniejący format pozostaje bez migracji:

```json
{"1": [{"user": "Jak poruszać żabą?", "bot": "Zmieniaj współrzędne żaby."}]}
```

Domyślny plik to `conversations.json` w katalogu roboczym, a jego ścieżkę nadpisuje `RAG_CONVERSATIONS_FILE`. Dane są wczytywane przy imporcie `app.py`. Dlatego do oglądania samego wyglądu używaj `preview_ui.py`, który nie importuje aplikacji produkcyjnej. Sam UI nie korzysta z localStorage do przechowywania rozmów.

Wybrana rozmowa jest globalna w pojedynczym procesie Flaska. To dotychczasowy model aplikacji dla jednego użytkownika, bez osobnych sesji/logowania. Nie należy uruchamiać kilku workerów ani kilku instancji zapisujących ten sam plik. UI blokuje równoległe operacje w jednej karcie podczas zapytania, ale nie zapewnia izolacji kilku równocześnie pracujących przeglądarek.

Do API trafiają maksymalnie 3 ostatnie wymiany: łącznie 4096 bajtów UTF-8 historii, do 1024 bajtów na wcześniejszą wiadomość. Materiał RAG i bieżące pytanie mają osobne limity 4096 bajtów. Historia nie zastępuje FAISS. Nieudane wymiany nie są zapisywane. Atomowy zapis korzysta z pliku `.tmp` i `os.replace`.

## Status AI, bezpieczeństwo i koszty

- Etykieta „Skonfigurowany” oznacza, że istniejąca funkcja `availability()` nie zgłosiła problemu. Opis zaznacza, że połączenia i modelu jeszcze nie sprawdzono. Nie jest wysyłane dodatkowe zapytanie testowe.
- „Dostępny” i potwierdzenie wyszukiwania FAISS pojawiają się po udanym `/ask`. Nie ma zmyślonego licznika dokumentów ani deklaracji sprawności indeksu na podstawie samej nazwy pliku.
- „Problem” opisuje nieudane zapytanie komunikatem backendu lub stałym komunikatem sieciowym. UI nie wypisuje surowej treści odpowiedzi HTML ani wyjątków JavaScript.
- Tokeny SDK, koszt szacunkowy i dostępne nagłówki limitów pokazuje lokalny panel opisany w uzupełnieniu monitoringu poniżej. Saldo pozostaje niedostępne. Nie ma administracyjnego klucza OpenAI ani odpytywania Billing; kontrakt `/ask` zachowuje dotychczasowe pola.
- Nazwa modelu pochodzi wyłącznie z `OPENAI_MODEL`, z ograniczeniem do prostej nazwy i odrzuceniem wartości zaczynających się od `sk-`. Klucz nigdy nie trafia do `ui_state`.
- Wszystkie wiadomości, etykiety rozmów i odpowiedzi serwera są renderowane jako tekst. Bloki kodu to tworzone przez DOM `pre`/`code`, a kolorowanie używa tekstowych `span` o stałych klasach. Nie ma `innerHTML`, `eval`, parsera HTML ani nowego renderera Markdown. Zwykła treść zachowuje podziały wierszy.
- Dane JSON w HTML przechodzą przez `tojson`, aby tekst `</script>` nie mógł zamknąć elementu skryptu. JS i CSS są lokalne; UI nie pobiera CDN ani zewnętrznych fontów.

## Konfiguracja

| Ustawienie | Znaczenie |
| --- | --- |
| `OPENAI_API_KEY` | Klucz użytkownika dla zwykłego API odpowiedzi; pozostaje po stronie serwera. |
| `OPENAI_MODEL` | Nazwa modelu OpenAI, domyślnie `gpt-4o-mini`. |
| `RAG_CONVERSATIONS_FILE` | Plik historii; Docker ustawia `/data/conversations.json`. |
| `RAG_INDEX_DIR` | Katalog z `CURRENT` i generacjami indeksu; domyślnie `data/index`, w Dockerze `/data/index`. |
| `RAG_MODEL_CACHE` | Cache Hugging Face; w Dockerze `/models`, montowany tylko do odczytu. |
| `RAG_OFFLINE` | Domyślnie `1`; model jest ładowany z lokalnego snapshotu. `0` pozwala przygotowującemu komputerowi pobrać model. |
| `FLASK_SKIP_DOTENV` | Ustaw `1`, aby przy lokalnym uruchamianiu Flask nie ładował `.env` przez opcjonalny python-dotenv. |

Nie dołączaj `.env`, historii, `data/`, `model-cache/` ani `compose.yaml.bak` do zmian w Git. Konfiguracja nie powinna trafiać do treści wiadomości ani logów. Parametry kontekstu i rewizja MiniLM znajdują się w `rag_engine.py`; Stage 3A ich nie zmienia.

## Uruchomienie lokalne i podgląd

Praca deweloperska korzysta z Python 3.11 i `.venv`. Instalacja, jeśli środowisko nie istnieje:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

**Podgląd bez ryzyka wywołania API lub zapisu rzeczywistej historii:**

```powershell
.\.venv\Scripts\python.exe preview_ui.py
```

Otwórz `http://127.0.0.1:5011/` oraz `http://127.0.0.1:5011/?view=conversation`. Panel i wiadomości są wyraźnie oznaczone jako demonstracyjne. Nowe/usuwane/resetowane rozmowy istnieją tylko w pamięci procesu. Próba pytania zwraca 503 z informacją o podglądzie, a nie wygenerowaną odpowiedź. Program nie importuje silnika i uruchamia Flask z `load_dotenv=False`. Zatrzymaj go przez Ctrl+C.

Do sprawdzenia prawdziwego UI Flaska bez API i z osobnym pustym plikiem testowym:

```powershell
New-Item -ItemType Directory -Path .test-runs -Force | Out-Null
$env:RAG_CONVERSATIONS_FILE = "$PWD/.test-runs/ui-review-conversations.json"
$env:RAG_INDEX_DIR = "$PWD/.test-runs/no-index"
$env:OPENAI_API_KEY = ""
$env:FLASK_SKIP_DOTENV = "1"
.\.venv\Scripts\python.exe app.py
```

Adres to `http://127.0.0.1:5010`. Ta sesja może zapisywać wyłącznie wskazany plik testowy. Do zwykłej pracy świadomie ustaw właściwe ścieżki i konfigurację. Nie używaj prawdziwej historii do demonstracji.

## Testowanie

```powershell
New-Item -ItemType Directory -Path .test-runs -Force | Out-Null
$run = Join-Path "$PWD/.test-runs" ('stage3-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m pytest -ra -q --basetemp "$run"
node --check static/app.js
node --check tests/frontend_ask_harness.js
git diff --check
```

Unikalny `--basetemp` omija wcześniejszy problem uprawnień systemowego `pytest-current` na Windows. Nie wskazuj katalogu z własnymi danymi — pytest może usunąć istniejącą zawartość podanej bazy. Dane testowe są syntetyczne, a połączenia sieciowe w testach zablokowane. Node.js służy wyłącznie testom, nie uruchomieniu aplikacji na Pi.

Zestaw obejmuje silnik i pamięć rozmów, diagnostykę błędów SDK, brak zapisu nieudanych wymian, XSS, formatowanie kodu, kopiowanie i jego awarię, przełączanie/nową/usuwaną/resetowaną rozmowę, potwierdzenia, brak API, błędy JSON/sieci, blokadę podwójnego wysłania, klawiaturę, menu mobilne i izolację podglądu.

## Przygotowanie późniejszej aktualizacji Dockera

Stage 3A zmienia `app.py`, `templates/index.html`, `static/styles.css` oraz dodaje `static/app.js`. Obecny Dockerfile już kopiuje te katalogi, a `.dockerignore` dopuszcza `static/**`. Nie są potrzebne nowe pakiety produkcyjne, npm, zmiana indeksu ani pobranie nowych wag.

Po zatwierdzeniu można przygotować nowy obraz z zaakceptowanego kodu i sprawdzić go na osobnym porcie. Zachowaj istniejące trwałe montowania `data` i `model-cache`, klucze poza obrazem oraz możliwość uruchomienia poprzedniego obrazu. `preview_ui.py`, dokumentacja i zrzuty nie są kopiowane do obrazu produkcyjnego. Nie zastępuj rzeczywistej historii danymi podglądu.

W tej pracy nie budowano obrazu, nie uruchamiano komend na Pi i nie zmieniano Compose. Pomiary RAM, zachowanie z klawiaturą ekranową telefonu i końcowy odbiór na Pi pozostają elementami późniejszej walidacji.

## Uzupełnienie Stage 3A: monitoring API (2026-12-21)

`rag_engine.complete` odbiera odpowiedź przez `with_raw_response.create()` SDK OpenAI 1.68.2,
odczytuje `headers`, parsuje wynik i przekazuje `usage` do `api_usage.record` przed walidacją
treści. Klient bez raw wrappera nadal może dostarczyć samo `usage`; brak nagłówków jest jawny.
Wyjątek SDK daje jedną próbę bez znanego zużycia i opcjonalnie dozwolone nagłówki odpowiedzi.
Nie ma dodatkowych żądań API ani ponowień. Istniejące `max_retries=0` pozostaje bez zmian.

`api_usage.py` używa tylko biblioteki standardowej: `Lock`, `Decimal`, atomowa zamiana JSON.
Zapisuje agregaty dni UTC oraz ostatni pomiar, bez danych rozmowy i bez pełnych nagłówków.
`GET /api/usage` i stan początkowy strony korzystają z lokalnego snapshotu. Frontend renderuje
tekst przez `textContent`, odświeża pomiar po zakończeniu pytania i na żądanie przyciskiem.
Podgląd `preview_ui.py` nie importuje monitoringu ani silnika i nie odpytuje endpointu zużycia.
Konfiguracja stawek, progu i pliku oraz ograniczenia pomiaru są opisane na początku README.
Powyższy opis wcześniejszego etapu zachowuje kontekst historyczny. Monitoring dodaje plik
`api_usage.py` do Dockerfile i białej listy `.dockerignore` oraz ścieżkę pomiarów do Compose.
