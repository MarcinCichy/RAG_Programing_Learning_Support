# FroggerLab — nauka Pythona i gry Frogger

FroggerLab to polskojęzyczny asystent pomagający młodemu uczniowi poznawać Pythona
i budować grę Frogger na podstawie legalnie pozyskanych materiałów „Code the Classics”.
Łączy lokalne wyszukiwanie fragmentów książki z odpowiedziami OpenAI i krótkim kontekstem
wybranej rozmowy. Interfejs Flask umożliwia tworzenie, wybieranie, usuwanie i resetowanie
rozmów, wyświetlanie kodu oraz kontrolę lokalnego zużycia API.

Według potwierdzenia właściciela aplikacja działa w Dockerze na Raspberry Pi 3B,
z obrazem `rag-container:froggerlab-94df6ae`, na porcie 5010 w sieci lokalnej.
Końcowy porządek dokumentacji nie zmienia tego obrazu ani działającej instalacji.
To aplikacja dla jednego użytkownika w zaufanej sieci: bez kont i uwierzytelniania.

## Jak działa RAG

```text
Przygotowanie na komputerze:
legalny PDF → podział tekstu → opcjonalne uproszczenie OpenAI
           → lokalny MiniLM → dokumenty + indeks FAISS + manifest

Pytanie w aplikacji:
pytanie → lokalny MiniLM → wyszukiwanie FAISS → fragmenty materiału
        + ograniczony kontekst wybranej rozmowy → OpenAI API → odpowiedź po polsku
                                                        → lokalny pomiar usage
```

Model embeddingów to `all-MiniLM-L6-v2`, przypięty do rewizji
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Zweryfikowany zestaw zawiera 84 dokumenty
i wektory o 384 współrzędnych. Szczegóły wcześniejszej niezgodności, porównania wszystkich
wektorów, tolerancji, generacji i kontrolowanej odbudowy zachowano w
[weryfikacji modelu i indeksu](docs/MODEL_INDEX_VERIFICATION.md).

Uruchomienie aplikacji nie przetwarza PDF ani nie inicjalizuje klienta OpenAI i modelu
embeddingów. Gotowy indeks i model są ładowane dopiero przy pytaniu wymagającym AI.
Do OpenAI trafiają pytanie, wybrane fragmenty i maksymalnie trzy ostatnie wymiany danej
rozmowy. Nie jest wysyłana cała historia ani cała książka.

## Rzeczywiste zrzuty wdrożonej aplikacji

Ekran główny FroggerLaba uruchomionego na Raspberry Pi:

![FroggerLab — wdrożony ekran główny](Screenshots/froggerlab-home.webp)

Diagnostyka OpenAI i panel monitoringu w tej samej instalacji:

![FroggerLab — obsługa błędu kwoty API i monitoring](Screenshots/froggerlab-api-quota-error.webp)

Drugi zrzut przedstawia obsługę błędu braku środków, a nie udaną odpowiedź modelu.
Sam interfejs i lokalny monitoring nadal działają. Zrzuty są dostarczonymi dowodami
wdrożenia; podczas końcowego audytu nie łączono się z Raspberry Pi.

## Wymagania

- Docelowo Python 3.11, Raspberry Pi OS Bookworm / Linux ARM64 i Docker Compose.
  Przygotowanie indeksu i cache modelu zalecane jest na komputerze z większą pamięcią.
- Główne wersje: PyTorch 2.6.0, Sentence Transformers 3.4.1, Transformers 4.48.3,
  FAISS 1.10.0, NumPy 1.26.4, OpenAI SDK 1.68.2 i Flask 3.1.0; pełna lista bezpośrednich
  zależności znajduje się w [requirements.txt](requirements.txt).
- Własny gotowy indeks i kompletny cache przypiętej rewizji MiniLM. Książka, indeks,
  wagi, rozmowy i rzeczywisty `.env` pozostają poza repozytorium i obrazem aplikacji.
- Klucz i dostępne środki OpenAI API są potrzebne do generowania odpowiedzi;
  bez nich można korzystać z interfejsu i zapisanych rozmów.

Pi 3B ma ograniczoną pamięć. Działająca instalacja nie stanowi gwarancji wydajności
przy dowolnym obciążeniu. Konfiguracja serwerowa używa jednego procesu i jednego wątku.
Nie uruchamiaj kilku instancji zapisujących tę samą historię lub plik zużycia.

## Uruchomienie lokalne

PowerShell w katalogu projektu:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
$env:RAG_MODEL_CACHE = "$PWD/model-cache"
$env:RAG_INDEX_DIR = "$PWD/data/index"
$env:RAG_OFFLINE = "1"
$env:OPENAI_MODEL = "gpt-4o-mini"
python check_index.py
python app.py
```

Otwórz `http://127.0.0.1:5010`. Alternatywa konsolowa: `python main.py`.
Klucz `OPENAI_API_KEY` ustaw lokalnie poza kodem i logami. Python nie wczytuje automatycznie
`.env`; Docker Compose używa go przez `env_file`. Przykład niesekretnej konfiguracji:
[.env.example](.env.example). Brak poprawnych artefaktów lub klucza daje komunikat
o niedostępności AI; nie powoduje automatycznej odbudowy ani płatnego przygotowania danych.

Historia zachowuje format `{"id": [{"user": "...", "bot": "..."}]}`. Domyślna ścieżka
to `conversations.json`, zmieniana przez `RAG_CONVERSATIONS_FILE`. Udane wymiany zapisują
się atomowo, nieudane generowanie nie dopisuje błędu do historii. Nie ma migracji historii.

### Przygotowanie danych od początku

Umieść własny legalnie pozyskany PDF poza Git, domyślnie w
`Docs/Code_the_Classics-book.pdf`. Zakres 82–114 oznacza strony pliku PDF, liczone od 1.

```powershell
# Szacunek opcjonalnego upraszczania: bez wywołań OpenAI.
python prepare_index.py --simplify --estimate
# Przygotowanie bez płatnego upraszczania; pozwala pobrać przypięty model.
$env:RAG_OFFLINE = "0"
python prepare_index.py --pdf Docs/Code_the_Classics-book.pdf --start-page 82 --end-page 114
$env:RAG_OFFLINE = "1"
python check_index.py
```

Płatne uproszczenie wymaga osobnego świadomego użycia `--simplify` bez `--estimate`.
`--estimate` ma pierwszeństwo, ale czyta PDF, a tokenizer może wymagać pobrania danych.
Szczegóły cen szacowania, limitów fragmentów, cache, wznowienia i blokady `prepare.lock`
zachowano w [procedurach technicznych](docs/TECHNICAL_NOTES.md).
Kontrolowaną odbudowę zgodnego indeksu opisuje [raport weryfikacji](docs/MODEL_INDEX_VERIFICATION.md).

### Docker — odtworzenie instalacji

Poniższe polecenia służą świadomemu odtworzeniu instalacji, nie są częścią końcowego audytu
i nie są potrzebne do zastosowania samych zmian dokumentacyjnych.

1. Zapewnij `data/index` oraz kompletny `model-cache` zgodne z przypiętą rewizją.
2. Zachowaj istniejące rozmowy; nie nadpisuj `data/conversations.json` pustym przykładem.
3. Przygotuj lokalny `.env` według `.env.example`, przechowując klucz poza obrazem.
4. W środowisku docelowym wykonaj:

```sh
docker compose build
docker compose run --rm --no-deps rag python check_index.py
docker compose up -d
```

Compose udostępnia port 5010 i montuje `./data:/data` oraz `./model-cache:/models:ro`.
Zmiana obrazu nie usuwa tych danych. Obraz zawiera wyłącznie kod i zasoby dopuszczone
białą listą `.dockerignore`. Zgodność artefaktów Windows → ARM64 należy sprawdzać
`check_index.py` na docelowej platformie; sumy kontrolne nie zastępują zaufania do źródła plików.

## Monitoring OpenAI API

Panel „Zużycie API” pokazuje rzeczywiste tokeny wejścia/wyjścia/sumy z SDK, szacunkowy koszt
ostatniej próby, dnia i miesiąca UTC oraz dostępne limity z ostatniej odpowiedzi API.
Brak `usage` lub stawki oznacza brak pomiaru/wyceny; częściowe sumy są oznaczone jako niepełne.
Nagłówki limitów opisują zapytania i tokeny, **nie saldo finansowe**.

Domyślne stawki tekstowego `gpt-4o-mini` to 0.15 USD / milion tokenów wejścia i 0.60 USD /
milion tokenów wyjścia, sprawdzone przy implementacji 2026-12-21. Szacunek nie uwzględnia
rabatu cache, podatków ani kredytów i nie aktualizuje cennika automatycznie.
Inny model wymaga `RAG_API_PRICE_MODEL`, `RAG_API_INPUT_USD_PER_MILLION`
i `RAG_API_OUTPUT_USD_PER_MILLION`. `RAG_API_MONTHLY_WARNING_USD` ustawia lokalny próg
(domyślnie 1 USD, pusta wartość wyłącza); próg wyłącznie ostrzega.

Pomiar jest zapisany oddzielnie w `data/api_usage.json`, konfigurowalnym przez
`RAG_API_USAGE_FILE`. Nie zawiera treści rozmów ani kluczy. Lokalny `GET /api/usage`
nie odpytuje OpenAI ani Billing. Monitoring nie obejmuje wydatków innych aplikacji
i nie zastępuje rozliczeń dostawcy. Pełne zasady zapisu, błędów i ograniczeń:
[monitoring API](docs/API_MONITORING.md) i [raport odbioru](API_MONITORING_REPORT.md).

## Testy i dokumentacja

Testy używają syntetycznych danych i blokują sieć, bez klucza i płatnych zapytań.
Na Windowsie użyj nowego katalogu tymczasowego dla każdego przebiegu:

```powershell
New-Item -ItemType Directory -Path .test-runs -Force | Out-Null
$testRun = Join-Path (Get-Location) ('.test-runs/regression-' + [guid]::NewGuid().ToString('N'))
python -m pytest -ra -q --basetemp $testRun
```

Nie wskazuj istniejącego katalogu z własnymi danymi: pytest może usunąć zawartość `--basetemp`.
Poprzedni pełny odbiór: **199 PASS, 0 SKIP**, bez rzeczywistego API; zakres i wersje środowiska
opisuje [raport monitoringu](API_MONITORING_REPORT.md). Wyniki końcowego audytu są w osobnym raporcie.

- [Architektura aplikacji](RAG_ARCHITECTURE.md)
- [Model, indeks, generacje i odbudowa](docs/MODEL_INDEX_VERIFICATION.md)
- [Procedury, diagnostyka, limity kontekstu i wcześniejsze testy](docs/TECHNICAL_NOTES.md)
- [Historyczny raport etapu 1](docs/STAGE1_VERIFICATION.md)
- [Historyczny odbiór interfejsu Stage 3A](STAGE_3A_REPORT.md)
- [Odbiór monitoringu API](API_MONITORING_REPORT.md)
- [Końcowy audyt repozytorium](REPOSITORY_FINAL_AUDIT.md)

Licencja kodu: [MIT](License). Licencja repozytorium nie obejmuje praw do książki ani prywatnych danych.
