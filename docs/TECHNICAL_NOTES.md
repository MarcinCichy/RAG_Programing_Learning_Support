# Szczegóły techniczne i procedury odtworzenia

Zachowany zapis techniczny wcześniejszych etapów z README `2ce4b9c`: diagnostyka, kontekst rozmowy, przygotowanie danych, cache, uruchomienie, Docker i testy. Datowane wyniki oraz stwierdzenia o niewykonanym wtedy wdrożeniu są historyczne. Aktualny stan zgłoszony przez właściciela (działający FroggerLab na Pi) opisuje [README](../README.md); ten dokument nie jest poleceniem ponownego wdrożenia. Przykładowe ścieżki `Docs/`, `data/` i polecenia są względem katalogu głównego projektu.

## Diagnostyka błędów generowania — 2026-12-16

Serwis rozpoznaje typy wyjątków z używanego SDK OpenAI 1.68.2, status HTTP oraz pola `code`/`type` wyjątku. Obsługuje także płaskie `body.code`/`body.type` i zagnieżdżone `body.error.code`/`body.error.type`. Szczegółowy rozpoznany kod ma pierwszeństwo przed ogólnym typem błędu. Surowa treść `message`, nagłówki, adresy żądania i identyfikatory konta nie są używane do budowania komunikatu ani logowane.

| Rozpoznana przyczyna | Komunikat i działanie dla użytkownika |
| --- | --- |
| `credit_balance_exhausted` | Brak środków API; opiekun powinien doładować saldo. |
| `insufficient_quota` | Brak dostępnej kwoty API; opiekun powinien sprawdzić saldo i limity rozliczeniowe. |
| `organization_spend_limit_exceeded` | Osiągnięty limit wydatków organizacji; sprawdzenie tego limitu lub odczekanie na odnowienie. |
| `project_spend_limit_exceeded` | Osiągnięty limit wydatków projektu; sprawdzenie właściwego projektu. |
| `api_key_spend_limit_exceeded` | Osiągnięty limit wydatków klucza; sprawdzenie ustawień tego klucza. |
| `organization_usage_limit_exceeded` | Wyczerpany przyznany limit organizacji; sprawdzenie możliwości zwiększenia. |
| `rate_limit_exceeded`, `slow_down`, typ `requests`/`tokens` przy 429 | Chwilowy limit zapytań lub tokenów; odczekanie i ewentualne skrócenie pytania. |
| 429 bez rozpoznanych szczegółów | Nierozpoznany limit API; sprawdzenie salda i limitów bez zakładania konkretnej przyczyny. |
| SDK `AuthenticationError` lub HTTP 401 | Nieprawidłowy/wygasły klucz; sprawdzenie konfiguracji przez opiekuna. |
| SDK `PermissionDeniedError` lub HTTP 403 | Brak uprawnień; sprawdzenie dostępu klucza, projektu i modelu. |
| SDK `APITimeoutError` / `APIConnectionError` | Przekroczony czas lub błąd połączenia; sprawdzenie internetu i późniejsza próba. |
| SDK `InternalServerError` lub HTTP 5xx | Chwilowa niedostępność OpenAI; późniejsza próba i sprawdzenie statusu usługi. |
| Błąd lokalnego modelu | Sprawdzenie kompletnego cache przypiętej rewizji i konfiguracji embeddingów. |
| Błąd manifestu, wczytania indeksu lub wyszukiwania FAISS | Sprawdzenie indeksu poleceniem `check_index.py` i zgodności z modelem. |

Sam status 429 nie dowodzi braku środków. Również szeroki typ `insufficient_quota` nie rozstrzyga między saldem a limitem rozliczeniowym. Dlatego kod limitu projektu/organizacji/klucza jest obsługiwany przed tym ogólnym typem. Nieznany kod nie jest wypisywany w logu: pole `error_code` otrzymuje `None`, chyba że dostępny jest rozpoznany typ błędu. Klasyfikacja i wskazówki rozliczeniowe opierają się na [dokumentacji błędów 429](https://help.openai.com/en/articles/5955604-troubleshooting-api-rate-limits-and-429-errors) i [limitów wydatków](https://help.openai.com/en/articles/6614457-troubleshooting-api-usage-and-spend-limits).

Frontend otrzymuje nadal dokładnie pola `question` i `answer`. Pytanie jest odsyłane zgodnie z dotychczasowym kontraktem; komunikat techniczny w `answer` pochodzi ze stałych aplikacji. Błędy generowania zwracają HTTP **503** niezależnie od statusu upstream; rzeczywisty status API pozostaje w bezpiecznym logu. Istniejący frontend wyświetla ten JSON. Nieudana wymiana nie zmienia pliku historii ani stanu rozmów w pamięci. Zabezpieczenia XSS i pamięć konwersacyjna pozostają bez zmian.

Automatyczne ponowienia są wyłączone: `max_retries=0`, jedna próba wywołania SDK na pytanie. Dotyczy to również błędów tymczasowych. Błędy rozliczeniowe wymagają najpierw sprawdzenia środków lub limitów; aplikacja nie ponawia ich automatycznie. Lokalna diagnostyka nie odczytuje salda konta API ani nie potwierdza samodzielnie jego wartości.

Walidacja poprawki: **158 PASS** w `.venv`, offline, z zablokowaną siecią i obiektami wyjątków rzeczywistego SDK oraz mockowanymi wywołaniami. Testy sprawdzają każdy powyższy rodzaj błędu, pierwszeństwo szczegółowych kodów, oba układy `body`, odrzucanie nieznanych danych w logach, brak zmian historii i brak ponowień. Kontrola składni i `git diff --check` przeszły. Nie wykonano prawdziwego zapytania OpenAI ani wdrożenia na Pi.

## Etap 2 — kontekst bieżącej rozmowy

Przy `/ask` aplikacja zapamiętuje identyfikator wybranej rozmowy i tworzy małą kopię jej ostatnich wymian. Do OpenAI przekazywany jest prompt edukacyjny, wcześniejsze wiadomości w kolejności `user`/`assistant` oraz aktualne pytanie z fragmentami książki pobranymi przez FAISS. Przykład: pytanie „A jak teraz dodać przeszkody?” otrzymuje kontekst wcześniejszego pytania o poruszanie żabą. Wyszukiwanie FAISS nadal korzysta z bieżącego pytania; historyczne wiadomości są dodatkowym kontekstem odpowiedzi.

Limity są stałymi w `rag_engine.py`:

| Składnik | Limit |
| --- | --- |
| Ostatnie wymiany | 3 kompletne pary, maksymalnie 6 wcześniejszych wiadomości |
| Historia łącznie | 4096 bajtów UTF-8 |
| Pojedyncza wiadomość historyczna | 1024 bajty UTF-8 |
| Materiał RAG w pytaniu | 4096 bajtów UTF-8, maksymalnie 2 wyniki FAISS |
| Bieżące pytanie | 4096 bajtów UTF-8; przekroczenie zwraca HTTP 400 przed użyciem AI |
| Odpowiedź OpenAI | 1024 tokeny, jak w etapie 1 |

Dłuższe wiadomości historyczne i materiał są skracane z oznaczeniem `…`, na granicach znaków Unicode. Przy wyczerpaniu wspólnego budżetu starsze pary są pomijane w całości. Ograniczony wycinek może przeciąć zdanie lub blok kodu. Pary z brakującymi lub pustymi polami są pomijane; pozostałe pola zapisanych obiektów nie wyznaczają ról wiadomości. Wysłanie bieżącego pytania nie powoduje jego wcześniejszego dopisania do kontekstu.

Łączny zmienny tekst wejściowy jest ograniczony do 12 KiB UTF-8, z dodatkowym stałym promptem i narzutem wiadomości API. Limity bajtowe działają również dla polskich znaków i emoji. Dokładna liczba rozliczanych tokenów zależy od modelu; limit bajtów nie jest dokładnym licznikiem tokenów. Obsługa historii nie ładuje dodatkowego tokenizera ani modelu. Poza istniejącą historią w pamięci przechowuje tylko niewielki wycinek dla danego żądania.

Nowa, zresetowana, usunięta lub niewybrana rozmowa nie otrzymuje wcześniejszych wiadomości. Po przełączeniu rozmowy następne pytanie korzysta tylko z nowo wybranej historii. Odpowiedź jest zapisywana w tej samej rozmowie, której kontekst został użyty, nawet jeśli wybór zmieni się podczas pracy AI. Reset lub usunięcie tej rozmowy w trakcie zapytania nie przywraca jej dawnej zawartości.

Wyłącznie udana odpowiedź z odpowiadającym pytaniem trafia do istniejącego formatu `conversations.json`. Błędy API i nieudany zapis nie trafiają do kolejnego kontekstu. Zachowano atomowy zapis, wycofanie zmian po błędzie, endpointy, JSON i zabezpieczenia XSS. Nie jest wymagana migracja historii, przebudowa indeksu ani zmiana konfiguracji Docker. Stary format nie zawiera statusu historycznych wymian; istniejących komunikatów technicznych zapisanych przez wcześniejsze wersje aplikacja nie usuwa ani nie rozpoznaje po treści.

Aplikacja zachowuje dotychczasowy model jednego użytkownika i globalny wybór rozmowy. Interfejs konsolowy działa bez wybranej konwersacji i bez trwałej pamięci. Skuteczność odpowiedzi na pytania zależne od kontekstu wymaga późniejszej próby z rzeczywistym AI; testy offline potwierdzają skład żądań i izolację danych, nie jakość odpowiedzi modelu. Nie wykonano wdrożenia etapu 2 na Pi ani pomiarów jego zużycia RAM.

Testy `tests/test_stage2.py` używają wyłącznie syntetycznych historii i mockowanego OpenAI. Obejmują ciągłość i kolejność wiadomości, izolację rozmów, nową rozmowę i reset, limity, zmianę wyboru podczas odpowiedzi, błędy API i zapisu oraz zachowanie FAISS. Uruchom cały zestaw w `.venv` z unikalnym `--basetemp`, według instrukcji w sekcji testów poniżej. Raport etapu 1 na końcu README jest zapisem wcześniejszej walidacji.

## Środowisko i instalacja

Docelowo: Python 3.11, ARM64, Raspberry Pi OS Bookworm, Raspberry Pi 3B / około 1 GB RAM. Przygotowanie danych zalecane na Windowsie. Wersje głównych zależności zapisano w `requirements.txt`; nie jest to pełny lock wszystkich zależności pośrednich. Nie korzystaj ze starego katalogu `venv`, jeśli wskazuje na nieistniejący interpreter.

PowerShell, w katalogu projektu:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
$env:RAG_MODEL_CACHE = "$PWD/model-cache"
$env:RAG_INDEX_DIR = "$PWD/data/index"
$env:OPENAI_MODEL = "gpt-4o-mini"
```

Klucz ustaw lokalnie w zmiennej środowiskowej `OPENAI_API_KEY`, bez wpisywania go do kodu i logów. Python celowo nie czyta automatycznie `.env`; plik ten jest obsługiwany przez Docker Compose. Nie jest wymagany do testów, zwykłego przygotowania ani szacowania.

## Przygotowanie indeksu na Windowsie

Strony są numerowane od **1**, obie granice są włączone; domyślnie 82–114. To numery stron pliku PDF, nie drukowana paginacja książki. Umieść swój legalnie pozyskany PDF w `Docs/Code_the_Classics-book.pdf`.

Najpierw oszacuj opcjonalne uproszczenie, bez wywołań OpenAI i bez tworzenia indeksu:

```powershell
python prepare_index.py --pdf Docs/Code_the_Classics-book.pdf --start-page 82 --end-page 114 --simplify --estimate
```

To polecenie **czyta wybrany zakres PDF**, ale nie ładuje modelu embeddingów ani nie buduje FAISS. Tokenizer tiktoken może wymagać pobrania własnych danych przy pierwszym użyciu. Raport zawiera liczbę zapytań, przybliżoną liczbę tokenów wejścia i budżet 1024 tokenów wyjścia na fragment. Bez cen koszt wynosi `null`, a nie zero. Podaj aktualne ceny za milion tokenów w jednej walucie przez `--input-price` i `--output-price`. Przykładowe liczby poniżej są wyłącznie ilustracją składni, nie aktualnym cennikiem:

```powershell
python prepare_index.py --simplify --estimate --input-price 1 --output-price 2
```

Licznik uwzględnia prompt i przybliżony narzut wiadomości; dla nieznanego modelu używa `cl100k_base`. Rzeczywisty koszt zależy od tokenizera modelu, długości odpowiedzi i cennika. Szacunek dotyczy całego zakresu, nie odejmuje uproszczeń już obecnych w cache.

Przygotowanie bez płatnego upraszczania:

```powershell
$env:RAG_OFFLINE = "0"
python prepare_index.py --pdf Docs/Code_the_Classics-book.pdf --start-page 82 --end-page 114
```

`RAG_OFFLINE=0` pozwala pobrać model Hugging Face do trwałego `model-cache`. Samo to ustawienie nie uruchamia OpenAI. Rewizja modelu jest przypięta w `rag_engine.py`.

**Wyłącznie po świadomej decyzji o płatnym upraszczaniu** i skonfigurowaniu klucza:

```powershell
python prepare_index.py --pdf Docs/Code_the_Classics-book.pdf --start-page 82 --end-page 114 --simplify
```

Flaga `--simplify` jest wymagana przy każdym uruchomieniu upraszczania; samo istnienie klucza nie wystarcza. `--estimate` zawsze ma pierwszeństwo i nie wysyła zapytań. Opcjonalne `--model` nadpisuje `OPENAI_MODEL` dla przygotowania; Flask używa `OPENAI_MODEL`. Model musi obsługiwać Chat Completions i `max_completion_tokens`. Ustawiono timeout 45 s, brak automatycznych ponowień i limit 1024 tokenów odpowiedzi.

Pipeline odrzuca puste fragmenty, ogranicza wejście do 180 tokenów tiktoken (zmiana: `--chunk-tokens`), a przed osadzeniem dzieli również według tokenizera MiniLM, aby uniknąć obcięcia dłuższych materiałów i uproszczeń. Podział zachowuje znaki Unicode; granica może przeciąć zdanie lub blok kodu. Brak OCR: PDF będący skanem wymaga wcześniejszego rozpoznania tekstu poza tym pipeline.

## Pliki wynikowe i cache

`data/index/CURRENT` wskazuje kompletną generację identyfikowaną SHA-256. Każda generacja zawiera `documents.json`, `index.faiss` i `manifest.json`: zakres stron, hash PDF, model i rewizję embeddingów, model OpenAI, prompt, wersję pipeline i bibliotek, liczbę dokumentów, wymiar, sumy kontrolne oraz środowisko producenta.

Nie zmieniły się dane i konfiguracja? Kolejne przygotowanie sprawdza gotową generację i pomija ekstrakcję, upraszczanie i embeddingi. Zmiana treści PDF, stron, limitu tokenów, trybu upraszczania, modelu, promptu lub wersji zależności tworzy nową generację. Nie nadpisuje poprzedniej w trakcie budowania. Można wrócić do wcześniejszej konfiguracji bez ponownego przetwarzania.

Zakończone uproszczenia są osobno zapisywane w `data/index/simplified/<hash>/`; po przerwaniu procesu są używane ponownie. Blokada `prepare.lock` zapobiega równoległym płatnym przygotowaniom. Po awarii pozostawiającej blokadę usuń **wyłącznie ten plik**, po upewnieniu się, że żaden proces przygotowania nie działa. Nie kasuj automatycznie cache. Jeśli API otrzyma żądanie, lecz proces zakończy się przed zapisem odpowiedzi, nie da się zagwarantować uniknięcia ponownego kosztu.

Uszkodzenie aktywnych artefaktów nie uruchamia samoczynnej odbudowy ani płatnych zapytań. Przywróć zaufaną kopię lub przygotuj dane w nowym katalogu `--output`, sprawdź je i dopiero zmień `RAG_INDEX_DIR`. Po zmianie aktywnego indeksu, rewizji modelu lub cache zrestartuj Flask.

## Uruchomienie Flaska na Windowsie

```powershell
$env:RAG_OFFLINE = "1"
python check_index.py
python app.py
```

Adres: http://127.0.0.1:5010. Alternatywnie konsola: `python main.py`.

Bez klucza, bez indeksu, lokalnego modelu lub przy błędzie AI WWW nadal działa. Strona pokazuje komunikat o braku klucza lub poprawnych plików indeksu; błędy ładowania FAISS/modelu/API są komunikowane przy zadaniu pytania. Można odczytywać i obsługiwać rozmowy.

Bez `RAG_CONVERSATIONS_FILE` aplikacja używa dotychczasowego `conversations.json` w katalogu roboczym. Nie migruje go ani nie usuwa. Zapis zachowuje format, używa UTF-8 i atomowej zamiany pliku. Nie uruchamiaj równocześnie kilku instancji zapisujących tę samą historię. Wybór bieżącej rozmowy pozostaje globalny, zgodnie z dotychczasową aplikacją; to aplikacja dla jednego użytkownika, bez uwierzytelniania.

Endpointy: `GET /`, `POST /new_conversation`, `/load_conversation`, `/delete_conversation`, `/ask`, `/reset`, `/exit`. Zachowano nazwy pól JSON i formularza. `/exit` zwraca dotychczasowe podsumowanie; pole salda opisuje brak danych zamiast fikcyjnych 100 USD. Zatrzymanie serwera przez ten endpoint zależy od hooka Werkzeug i nie zatrzymuje Gunicorna; kontener zatrzymuje się poleceniem Docker Compose.

## Docker i przeniesienie na Raspberry Pi — do wykonania przez użytkownika

Nie przeprowadzono wdrożenia. Obraz kopiuje wyłącznie kod, szablony i zasoby statyczne. Biała lista `.dockerignore` wyklucza PDF, historie, indeksy, cache modeli, sekrety i inne lokalne pliki już z kontekstu budowania.

Przed przyszłym uruchomieniem:

1. Skopiuj cały `data/index` z Windowsa i cały `model-cache` na Pi, zachowując strukturę cache Hugging Face. Nie przenoś środowiska Windows `venv`.
2. Zachowaj kopię zapasową istniejącego `conversations.json`. Skopiuj ten plik **bez zmiany zawartości** do `data/conversations.json`, jeśli chcesz używać go w kontenerze. Nie nadpisuj istniejącej historii w katalogu docelowym.
3. Utwórz lokalny `.env` na podstawie `.env.example`, wpisując konfigurację poza obrazem. Pusty klucz jest dozwolony; Compose wymaga istnienia pliku `.env`.
4. Zbuduj obraz dla natywnego ARM64 i sprawdź indeks na docelowej architekturze:

```sh
docker compose build
docker compose run --rm --no-deps rag python check_index.py
docker compose up -d
```

Komenda kontroli nie używa PDF, modelu embeddingów ani OpenAI. Sprawdza sumy SHA-256, zgodność modelu i rewizji, dokumenty, format `IndexFlatL2`, wymiar 384, liczebność oraz wyszukiwanie po odczytaniu wektora z zapisanego indeksu. Wykonaj ją osobno na Windowsie i Pi. Sumy kontrolne nie potwierdzają autentyczności: używaj wyłącznie własnych/zaufanych artefaktów, ponieważ FAISS odczytuje format natywny.

Dokumentacja FAISS opisuje zapis i odczyt indeksów oraz konieczność kontroli plików: [FAISS Index I/O](https://github.com/facebookresearch/faiss/wiki/Index-IO%2C-cloning-and-hyper-parameter-tuning). Faktyczna zgodność Windows → Linux ARM64 wymaga sprawdzenia na Pi; test lokalny jej nie dowodzi. Przy niezgodności przygotuj indeks docelowym zestawem bibliotek, korzystając z zachowanych uproszczeń albo osobnego kontrolowanego procesu, aby nie ponawiać płatnego upraszczania.

Wolumeny/bind mounts: `./data:/data` (historia, dokumenty, indeksy), `./model-cache:/models:ro` (model). Klucz dostarczany z zewnętrznego `.env` jako zmienna środowiskowa. PDF pozostaje na komputerze przygotowującym dane, nie jest potrzebny serwerowi. Zmiana lub usunięcie obrazu nie usuwa tych danych.

Gunicorn uruchamia **jeden proces i jeden wątek**. Wątki obliczeniowe ograniczono zmiennymi OMP/OpenBLAS/MKL. Nie ustawiono limitu Docker jako gwarancji ochrony RAM. PyTorch, SentenceTransformer i system operacyjny mogą łącznie przekroczyć dostępny 1 GB. Przed udostępnieniem zmierz na Pi zużycie RAM, czas startu i odpowiedzi oraz zachowanie przy presji pamięci/OOM. Nie potwierdzono, że konfiguracja mieści się na Pi 3B. Instalacja kół ARM64, ewentualna kompilacja bibliotek i rozmiar obrazu również wymagają sprawdzenia.

## Testy i zakres walidacji

```powershell
python -m pytest -q
python -m compileall -q app.py main.py ai_service.py rag_engine.py pdf_processor.py index_store.py prepare_index.py check_index.py
```

Testy używają syntetycznych danych i atrap PDF, FAISS, modelu i SDK. Nie odczytują książki ani istniejących rozmów, nie wymagają klucza, nie pobierają modelu i nie wywołują API. Osobny proces testuje start aplikacji z blokadą importów bibliotek PDF/AI. Testy obejmują endpointy i stary format historii, limity tokenów/Unicode, puste strony, szacowanie, jawną zgodę na upraszczanie, cache i jego unieważnianie, wznowienie po przerwaniu, sumy kontrolne, pojedynczą instancję modelu i konfigurowalny model SDK. Opcjonalny test rzeczywistego zapisu i odczytu FAISS jest pomijany, jeśli brak biblioteki.

Testy blokują połączenia sieciowe. Na Windowsie, jeśli pytest zgłasza błąd uprawnień przy sprzątaniu systemowego `pytest-current`, uruchom go z nowym katalogiem na każdy przebieg:

```powershell
$testRoot = Join-Path (Get-Location).Path '.test-runs'
New-Item -ItemType Directory -Path $testRoot -Force | Out-Null
$testRun = Join-Path $testRoot ('stage1-' + [guid]::NewGuid().ToString('N'))
python -m pytest -ra -q --basetemp "$testRun"
```

Nie wskazuj przez `--basetemp` katalogu zawierającego własne dane: pytest usuwa istniejącą zawartość wskazanego katalogu. Powyższy wariant tworzy unikalną nazwę w wydzielonym, ignorowanym przez Git `.test-runs`. Nie zmienia uprawnień ani nie naprawia systemowego dowiązania; omija ten problem. Pozostawione wyniki testów można obejrzeć przed ich ewentualnym, osobnym usunięciem. [Dokumentacja katalogów tymczasowych pytest](https://docs.pytest.org/en/stable/how-to/tmp_path.html).

Dotychczasowa walidacja w środowisku roboczym używa Python 3.13 i dostępnego Flaska. Nie potwierdza instalacji zależności na Pythonie 3.11, działania rzeczywistego FAISS/SentenceTransformer, jakości ekstrakcji/odpowiedzi, komunikacji OpenAI, budowy obrazu ani działania na ARM64. Nie wykonano płatnych zapytań, przetwarzania książki ani wdrożenia.

Integracja używa aktualnego interfejsu klienta `OpenAI().chat.completions.create`: [referencja OpenAI](https://developers.openai.com/api/reference/python/resources/chat/subresources/completions/methods/create). Limit MiniLM jest kontrolowany według tokenizera modelu: [Sentence Transformers — długość sekwencji](https://www.sbert.net/examples/sentence_transformer/applications/computing-embeddings/).

[Zgodność modelu i indeksu](MODEL_INDEX_VERIFICATION.md) · [README](../README.md)
