# RAG — nauka Pythona i gry Frogger

## Lekki monitoring API — Stage 3A

Panel „Zużycie API” pokazuje liczniki `prompt_tokens`, `completion_tokens` i `total_tokens`
z odpowiedzi SDK, koszt ostatniej próby oraz sumy bieżącego dnia i miesiąca UTC.
Odświeża się po pytaniu (również błędzie), po otwarciu strony i przyciskiem „Odśwież zużycie”.
Odczyt stanu to lokalny `GET /api/usage`, bez połączenia z OpenAI.

Domyślna wycena tekstowego `gpt-4o-mini` to 0.15 USD / milion tokenów wejścia i 0.60 USD /
milion tokenów wyjścia, według [cennika modelu OpenAI](https://developers.openai.com/api/docs/models/gpt-4o-mini)
sprawdzonego 2026-12-21. To szacunek: całe wejście liczone jest stawką standardową,
bez rabatu za cache, podatków, kredytów i innych rozliczeń. Stawki nie aktualizują się automatycznie.
Inny model wymaga ustawienia wszystkich trzech wartości: `RAG_API_PRICE_MODEL`,
`RAG_API_INPUT_USD_PER_MILLION`, `RAG_API_OUTPUT_USD_PER_MILLION`.
Niezgodny model, puste lub nieprawidłowe stawki oznaczają brak wyceny.
`RAG_API_MONTHLY_WARNING_USD` ustawia miesięczny próg ostrzegawczy (domyślnie 1 USD,
pusta wartość wyłącza). Próg nie blokuje zapytań i nie zmienia limitów OpenAI.
Konfiguracja przykładowa jest w `.env.example`; lokalny Python nadal nie wczytuje `.env` automatycznie.

Zapis to osobny, atomowo zastępowany `data/api_usage.json`, konfigurowalny przez
`RAG_API_USAGE_FILE`. Compose używa `/data/api_usage.json` w dotychczasowym wolumenie.
Plik zawiera agregaty dzienne i ostatni pomiar, bez pytań, odpowiedzi, kluczy i identyfikatorów konta.
Koszt zapisuje się przy pomiarze; zmiana stawek nie przelicza dawnych sum.
Nie ma migracji ani szacowania starej historii. Jedna instancja aplikacji zapisuje plik;
blokada w procesie chroni równoległe próby, nie obsługuje kilku workerów/procesów.

Próba SDK jest liczona także przy błędzie API, odrzuconej treści lub późniejszym błędzie zapisu
historii. Błąd bez `usage` pozostaje nieznanym zużyciem i kosztem, a nie darmowym zapytaniem.
Panel wskazuje liczbę prób bez pomiaru/wyceny i niepełną znaną sumę kosztów.
Walidacja pytania lub brak lokalnego modelu/indeksu przed SDK nie zwiększa licznika.
Monitoring obejmuje także jawnie uruchomione `simplify_text`, bo używa tej samej funkcji SDK.

Z nagłówków ostatniej odpowiedzi (również błędu API) odczytywane są wyłącznie
`x-ratelimit-{limit,remaining,reset}-{requests,tokens}`, z walidacją wartości.
To chwilowy obraz limitów, nie saldo, limit wydatków ani pozostały budżet konta.
Brak nagłówka oznacza „—”; nowsza odpowiedź zastępuje poprzedni obraz.
Awaria zapisu nie przerywa rozmowy: panel zgłasza problem, dalsze pomiary działają w pamięci
i mogą zniknąć po restarcie. Nieczytelny plik pozostaje nienadpisany; wymaga sprawdzenia przez
opiekuna i restartu po naprawie. Nagłe zakończenie procesu między odpowiedzią a zapisem również
może utracić pomiar. To monitoring pomocniczy, nie księga rozliczeniowa OpenAI.

Asystent dla 13-letniego dziecka, oparty na „Code the Classics”. Odpowiedzi i opcjonalne uproszczenia materiałów są po polsku. Zachowano interfejs Flask, wszystkie endpointy i format historii `{"id": [{"user": "...", "bot": "..."}]}`.

Etap 1 oddziela przygotowanie PDF od aplikacji. Import `app`, `main` ani `rag_engine` nie przetwarza PDF, nie inicjalizuje OpenAI ani SentenceTransformer. Flask ładuje gotowy indeks przy pierwszym pytaniu wymagającym AI. Jeden model `all-MiniLM-L6-v2` jest inicjalizowany dopiero wtedy i współdzielony w procesie. Etap 2 dodaje ograniczony kontekst aktualnie wybranej rozmowy opisany poniżej.

## Zrzuty ekranu — FroggerLab na Raspberry Pi

Poniższe rzeczywiste zrzuty przedstawiają wdrożoną aplikację FroggerLab działającą w Dockerze na Raspberry Pi 3B, dostępną z komputera w sieci lokalnej.

### Ekran główny

![FroggerLab — ekran główny aplikacji w sieci lokalnej](Screenshots/froggerlab-home.webp)

### Diagnostyka OpenAI API i monitoring zużycia

![FroggerLab — komunikat o braku środków OpenAI API i panel monitoringu](Screenshots/froggerlab-api-quota-error.webp)

> Drugi zrzut przedstawia poprawną obsługę błędu braku środków na koncie API. Brak środków OpenAI API oznacza niedostępność generowania odpowiedzi, a nie awarię interfejsu — interfejs i panel monitoringu nadal działają. Nie jest to przykład udanej odpowiedzi modelu. Liczniki dotyczą tylko zapytań zarejestrowanych przez tę aplikację, a koszty są szacunkowe.

## Zgodność modelu i indeksu — weryfikacja 2026-12-13

Przypięta rewizja `all-MiniLM-L6-v2` to teraz **`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`**, zgodna z rzeczywistym lokalnym cache. Poprzedni kod i manifest deklarowały `c21050a7ef692090620a6d037dd736908f9c7cf6`, której brakowało w cache. Sam wymiar 384 i poprawny odczyt FAISS nie potwierdzają zgodności modelu z zapisanymi wektorami.

Przeprowadzono offline porównanie **wszystkich 84 dokumentów, wszystkich 384 współrzędnych każdego wektora**. Dokumenty pochodzą z gotowego `documents.json`; nie czytano PDF ani historii rozmów. Sieć w procesie diagnostycznym była blokowana. Wektory obliczono na CPU, batch size 8, jako float32; różnice i cosinus policzono w float64.

| Kryterium | Wynik |
| --- | --- |
| Tolerancja bezwzględna każdej współrzędnej | `1e-6`, tolerancja względna `0` |
| Maksymalna różnica dla 84 × 384 współrzędnych | **`0.0`** |
| Minimalne podobieństwo cosinusowe | `0.9999999999999998` |
| Dodatkowy próg cosinusa | co najmniej `1 - 1e-6` |
| Moduły rzeczywiście załadowanego modelu | `Transformer → Pooling → Normalize` |
| Zastępczy mean pooling | **nie użyto; brak ostrzeżenia** |

Tolerancję `1e-6` przyjęto jako niewielki margines dla zaokrągleń float32 i różnic kolejności obliczeń/batchowania na CPU; nie dopuszcza zmiany modelu na podstawie samego podobieństwa semantycznego. Każda współrzędna musi przejść test. Poprawny moduł Pooling tego modelu używa średniej tokenów; jest to część zapisanej konfiguracji, a nie automatyczny fallback. Zgodność nie dowodzi historycznego pochodzenia starego indeksu, dlatego nową generację rzeczywiście przeliczono od nowa dostępnym modelem.

Nowa lokalna, aktywna generacja:

```text
c302802c8b954959105d14294906563ba80d9990d6a299f0dc449831f8c2327d
```

Poprzednia generacja pozostaje zachowana bez zmian:

```text
fcf463ead797af39aa4106ff596a10866ff710dc2c4cb0e65065b655cd83ff8d
```

Nowy katalog zawiera `documents.json` (te same bajty co źródło), świeżo zbudowany `index.faiss`, nowy `manifest.json` i `verification.json`. Manifest ma nowy fingerprint konfiguracji, rzeczywistą rewizję, pochodzenie ze starej generacji oraz sumę kontrolną raportu. Raport zawiera 84 osobne maksymalne różnice, konfigurację testu, wersje bibliotek i SHA-256 plików snapshotu, w tym wag. Sumy starej generacji i jej manifest pozostały niezmienione; `CURRENT` zmieniono atomowo dopiero po sprawdzeniu nowego indeksu.

Narzędzie do powtórzenia tej kontrolowanej operacji na komputerze przygotowującym dane:

```powershell
.\.venv\Scripts\python.exe rebuild_verified_index.py --index-dir data/index --model-cache model-cache --source-generation fcf463ead797af39aa4106ff596a10866ff710dc2c4cb0e65065b655cd83ff8d --activate
```

Bez `--activate` narzędzie jedynie publikuje zweryfikowaną generację, pozostawiając `CURRENT` bez zmian. Porównanie niezgodne z tolerancją przerywa operację przed publikacją. Program nie wywołuje OpenAI ani nie przetwarza PDF. Stara generacja jest kopią do powrotu do wcześniejszego stanu danych; samo wskazanie jej przez `CURRENT` w nowym kodzie zostanie prawidłowo odrzucone jako niezgodna rewizja. Przywracanie wcześniejszego wydania wymaga spójnego zestawu kodu, modelu i indeksu; brakujący stary snapshot pozostaje znanym ograniczeniem takiego powrotu.

Loader wymaga dokładnie przypiętego snapshotu i kompletnych plików SentenceTransformers, w tym `modules.json`, `1_Pooling/config.json`, tokenizera i wag. Sprawdza moduły `Transformer/Pooling/Normalize` przed konstrukcją i po załadowaniu. Brak przypiętej rewizji kończy się `EmbeddingModelUnavailableError`, a nie wyborem innej rewizji lub fallbackiem. W trybie offline nie pobiera plików ani nie używa tokenu Hugging Face. Walidacja `index_store.py` nadal odrzuca inną nazwę modelu lub rewizję, a dodatkowo sprawdza sumę raportu nowej generacji.

Podczas dodatkowej próby na Windowsie wykryto konflikt OpenMP (`OMP Error #15`), gdy FAISS wykonał pierwsze wyszukiwanie przed inicjalizacją PyTorcha. Serwis inicjalizuje teraz istniejący singleton modelu przed pierwszym odczytem i testowym wyszukiwaniem indeksu. Nadal następuje to dopiero przy żądaniu AI. Nie ustawiono niebezpiecznego obejścia `KMP_DUPLICATE_LIB_OK`. Pełna lokalna ścieżka `ai_service.answer_question` przeszła z rzeczywistym modelem, nowym FAISS i mockowaną odpowiedzią SDK, z zablokowaną siecią i bez ostrzeżenia o fallbacku. Samodzielne `check_index.py` także przechodzi: 84 dokumenty, 384 wymiary, odczyt i wyszukiwanie OK.

Diagnostyka serwisu zapisuje wyłącznie typ wyjątku, liczbowy kod HTTP z zakresu 100–599 oraz rozpoznany kod błędu z zamkniętej listy. Nie zapisuje treści wyjątku, tracebacku, pytań, odpowiedzi, nagłówków ani danych żądania. Przykład: `AI generation failed: exception_type=RateLimitError api_http_status=429 error_code=insufficient_quota`. Zasada niezapisywania nieudanych wymian pozostaje bez zmian.

Do późniejszego przeniesienia na Pi: `rag_engine.py`, `ai_service.py`, `index_store.py` (w przyszłym obrazie aplikacji), cały nowy katalog generacji z czterema plikami oraz `data/index/CURRENT`. W cache Pi musi być kompletny snapshot `1110a243...` z konfiguracją i wagami; jeśli jest kompletny, ponowne kopiowanie modelu nie jest potrzebne. Nie wystarczy skopiować samych wag. Zachowaj poprzednią generację i aktualizuj kod, model i aktywny indeks jako zgodny zestaw, z ponownym startem aplikacji. Dane i cache nadal pozostają poza obrazem. Narzędzie przebudowy i testy są potrzebne na komputerze przygotowującym dane, nie w serwerowym obrazie Pi.

Nie wdrażano tej poprawki na Pi ani nie wykonywano rzeczywistych zapytań API. Testy regresyjne w `.venv` obejmują brak przypiętego snapshotu, brak konfiguracji, niezgodną rewizję/nazwę indeksu, porównanie również ostatniej współrzędnej dokumentu 84, bezpieczną publikację, nienaruszenie starej generacji i logi bez sekretów. Pliki `data/` i `model-cache/` są celowo ignorowane przez Git: nową generację trzeba przenieść osobno od kodu.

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

## Raport weryfikacji zamknięcia etapu 1 — 2026-12-11

Zakres pozostaje ograniczony do architektury i stabilności. Etap 2 nie jest rozpoczęty; historia nie jest przekazywana do AI. Poprawki z tej weryfikacji są lokalne i nie zostały wdrożone na Pi.

### Dowody z Raspberry Pi przekazane przez użytkownika

Użytkownik potwierdził zbudowanie obrazu `rag-container:stage1` na Pi 3B/ARM64, działanie PyTorch 2.6.0 i FAISS 1.10.0, odczyt oraz wyszukiwanie w indeksie 84 dokumentów o wymiarze 384, działanie all-MiniLM-L6-v2 offline, Gunicorna i Flaska z HTTP 200 na testowym porcie 15010 oraz widoczność odzyskanej historii. Nie wykonywano z tej sesji połączeń z Pi ani niezależnego powtórzenia tych prób. Te wyniki uzupełniają wcześniejszą lokalną walidację, nie stanowią testu najnowszych lokalnych poprawek.

### Lokalne wyniki i diagnoza

- Wynik wyjściowy: **20 PASS / 1 SKIP**, kod zakończenia pytest 0. `-ra` wskazało dokładnie `No module named 'faiss'` w `test_real_faiss_roundtrip_if_installed`. Również NumPy nie jest zainstalowane lokalnie, ale wykonanie zatrzymuje się już na braku FAISS. To brak zależności w używanym Pythonie 3.13, nie błąd testu ani skutek uprawnień Windows. Nie jest to dowód, że Windows nie obsługuje FAISS.
- Osobny problem następuje w `atexit`, po zakończeniu testów: pytest 9.0.2 wywołuje `cleanup_numbered_dir` → `cleanup_dead_symlinks` → `resolve().exists()` dla `C:\Users\Marcin\AppData\Local\Temp\pytest-of-Marcin\pytest-current`. Ten wpis jest punktem dowiązania, a jego odczyt kończy się `PermissionError / WinError 5`. Właścicielem katalogu nadrzędnego jest konto sandboxa. Nie udało się odczytać celu dowiązania; nie rozstrzygnięto, czy odmowa wynika z jego ACL, celu czy ograniczeń środowiska. Nie usuwano tego wpisu ani nie zmieniano uprawnień.
- Nowy, unikalny `--basetemp` w projekcie eliminuje komunikat sprzątania. Po korekcie zapisu wyłącznie udanych wymian wynik rozszerzonego zestawu to **44 PASS / 1 SKIP**, bez ostrzeżeń ani błędu `atexit`. Pominięcie nadal dotyczy wyłącznie lokalnego braku FAISS. Kontrola składni Pythona i `git diff --check` przeszły.
- Testy wykorzystują syntetyczny plik historii, tymczasowe dane i atrapy. Nie odczytują ani nie zapisują rzeczywistej historii użytkownika. Połączenia sieciowe w testach są blokowane, a operacje OpenAI są mockowane.

### Zachowanie `/ask` i lokalne poprawki

- Logika AI zwraca jawny `AnswerResult` zawierający odpowiedź, flagę sukcesu i kod HTTP. Zapis do historii zależy od flagi sukcesu, nie od słów użytych w odpowiedzi. Zachowano format historii i JSON endpointu: `question` oraz `answer`; metadane wyniku pozostają wewnętrzne.
- Bez klucza, z pustym kluczem i kluczem złożonym ze spacji: HTTP 503 i polski komunikat o braku `OPENAI_API_KEY`; zero ładowania indeksu/modelu i zero wywołań SDK. Nieudana wymiana nie jest zapisywana. Plik historii pozostaje identyczny bajt po bajcie, a stan w pamięci nie zmienia się. To samo obowiązuje przy braku indeksu, awarii modelu, błędzie API i timeout.
- Naprawiono zapis pustych pytań do historii: brak pola `question`, puste/spacjowe pytanie i nieobsługiwane lub błędne treści żądania otrzymują teraz HTTP 400 z JSON zawierającym `question` i `answer`. Plik pozostaje identyczny bajt po bajcie, stan w pamięci również; funkcja AI nie jest wywoływana. Endpoint nadal przyjmuje formularz, tak jak dotychczasowy interfejs.
- Naprawiono pozostawianie niedoszłego wpisu w pamięci po błędzie zapisu historii. Przy błędzie systemowym zapisu `/ask` zwraca HTTP 503 z JSON; dopisanie jest wycofywane z pamięci. Test z odmową atomowej zamiany pliku potwierdza zachowanie pierwotnego pliku i stanu rozmów.
- Symulowane błędy API i timeout zwracają HTTP 503 z czytelnym komunikatem bez szczegółów wyjątku, bez zapisania pytania ani komunikatu błędu. Pusta odpowiedź generatora jest traktowana jako niepowodzenie. Poprawnie wygenerowana odpowiedź trafia do historii dokładnie raz wraz z pytaniem; także wtedy, gdy treść lekcji omawia komunikat błędu.
- Frontend nadal korzysta z istniejącego formularza. Jego `fetch` odczytuje i renderuje JSON niezależnie od kodu HTTP; nie odrzuca odpowiedzi przez `response.ok`. Test uruchamia rzeczywisty handler z szablonu w Node.js, z atrapami DOM i `fetch`, dla faktycznych odpowiedzi endpointu HTTP 200, 400 i 503. Nie wymaga to zmiany szablonu ani pól JSON. Komunikaty błędów są widoczne w bieżącym interfejsie, ale nie wracają po ponownym załadowaniu historii. Test ten wymaga Node.js i jest pomijany, jeżeli nie jest dostępny; w tej walidacji wszystkie trzy przypadki przeszły.
- Start/import aplikacji, wejście na stronę i próba pytania są sprawdzane w osobnym procesie, zarówno bez klucza, jak i z atrapą klucza oraz brakującym indeksem. Próby importu bibliotek PDF/AI i połączeń sieciowych są blokowane i rejestrowane. Żadna taka operacja nie następuje.

### Przegląd lokalnego Compose

Podczas końcowej korekty w `compose.yaml` usunięto wyłącznie pustą linię na początku i przywrócono końcowy znak nowej linii. Plik jest teraz identyczny z wersją Git; konfiguracja pozostała bez zmian. `compose.yaml.bak` zachowano bez odczytu zawartości i bez zmian, co potwierdza SHA-256. Statyczny przegląd `compose.yaml` nie wykazał błędu w widocznej strukturze: usługa `rag`, `build: .`, mapowanie `5010:5010` zgodne z Gunicornem, zewnętrzny `.env`, trwały `./data:/data`, model `./model-cache:/models:ro` i tryb offline są spójne z aplikacją i Dockerfile. `.dockerignore` dopuszcza do kontekstu budowania wyłącznie pliki kodu i zasobów wskazane na białej liście.

Lokalny Compose używa portu hosta **5010**, nie testowego **15010** zgłoszonego na Pi. Nie zmieniano mapowania. Compose nie deklaruje nazwy obrazu `rag-container:stage1`, więc samo `build: .` nie wybiera tej nazwy. Nie oznacza to błędu, ale lokalny plik nie odtwarza dokładnie zgłoszonego polecenia uruchomienia na Pi. Wymaga dostępności zewnętrznego `.env`, danych i kompletnego cache modeli w katalogach montowanych.

Brak lokalnego Docker/Compose CLI oraz parsera YAML uniemożliwił formalną walidację przez Docker; przegląd statyczny nie zastępuje jej. Do późniejszego sprawdzenia bez startu kontenera i bez odczytu sekretów z pliku env można użyć jawnie pustego pliku interpolacji:

```sh
docker compose --env-file /dev/null -f compose.yaml config --no-env-resolution --no-interpolate --quiet
```

Na Windowsie zamiast `/dev/null` wskaż własny pusty plik testowy. `--no-env-resolution` wyłącza rozwijanie plików środowiska usługi, `--no-interpolate` interpolację, a `--quiet` nie wypisuje konfiguracji. Wymagana wersja Compose obsługująca te opcje. Nie uruchomiono tej komendy ani kontenerów. [Dokumentacja `docker compose config`](https://docs.docker.com/reference/cli/docker/compose/config/).

### Ocena i pozostałe ograniczenia

Etap 1 jest gotowy do ponownej walidacji na Raspberry Pi 3B, z powyższymi lokalnymi poprawkami oczekującymi na osobne wdrożenie. Testy potwierdzają brak błędu startu offline i brak zmiany historii po nieudanym `/ask`. Nie usunięto żadnych danych użytkownika ani nie naprawiano systemowego katalogu pytest przez kasowanie. Nie wykonano commita ani push. Dotychczas zapisanych komunikatów błędów nie usuwano z prawdziwej historii.

Pozostają niewykonane: formalne sprawdzenie bieżącego Compose przez Docker, uruchomienie najnowszych poprawek na Pi, pomiary RAM/latencji i dłuższa praca pod obciążeniem. Dostępny 1 GB RAM nie jest gwarantowany przez sam fakt uruchomienia modelu i odpowiedzi HTTP 200; nie zakłada się skuteczności limitów pamięci Docker. Komunikację z prawdziwym OpenAI i jakość jego odpowiedzi celowo pozostawiono niezweryfikowane. Nie uruchamiano przetwarzania książki, płatnych zapytań ani wdrożenia. Model pojedynczego użytkownika i globalny wybór rozmowy pozostają bez zmian. Etap 2 wymaga osobnego zatwierdzenia raportu.

## Licencja

[MIT](License).
