# FroggerLab — odbiór lekkiego monitoringu OpenAI API

Data: 2026-12-21. Wynik: **PASS — gotowe do publikacji na gałęzi funkcjonalnej**.
Worktree: `RAG_Programing_Learning-stage3a-api-monitoring`.
Gałąź: `feature/stage3a-api-monitoring`. Baza: `2700b5a`.
Commit publikacyjny: `Add lightweight OpenAI API usage monitoring`.
Cel pushu: wyłącznie `origin/feature/stage3a-api-monitoring`, bez force push.
Hash commita i potwierdzony wynik pushu są przekazywane w końcowym komunikacie odbioru.

## Zakres i przegląd

- Tokeny wejścia, wyjścia i suma pochodzą z `usage` SDK OpenAI 1.68.2. Brak lub
  niepoprawne `usage` pozostaje nieznanym pomiarem. Odrzucona treść odpowiedzi i późniejsza
  awaria zapisu historii nie usuwają już otrzymanego pomiaru.
- Koszt ostatniej próby oraz bieżącego dnia i miesiąca UTC jest **szacunkowy**. UI stosuje
  znak `~` i wyraźny opis „Koszty szacunkowe USD według skonfigurowanych stawek”.
  Stawki są przypisane do modelu, obliczenia wykorzystują `Decimal`, a zapisane historyczne
  koszty nie zmieniają się po zmianie stawek. Domyślne stawki standardowego tekstu
  `gpt-4o-mini` to 0.15 USD / milion tokenów wejścia i 0.60 USD / milion tokenów wyjścia.
  [Źródło stawek OpenAI](https://developers.openai.com/api/docs/models/gpt-4o-mini), sprawdzone przy implementacji 2026-12-21.
- Przegląd końcowy wykrył prezentację zerowych sum przy całkowitym braku danych.
  Poprawiono ją przed odbiorem: ostatnia próba i okres bez pomiarów pokazują „brak danych
  usage” / „brak wyceny”. Przy częściowych danych pokazana jest znana suma, oznaczenie
  „niepełna” oraz liczby prób bez pomiaru i wyceny. Liczba prób równa zero pozostaje
  prawidłowym licznikiem prób, nie deklaracją zerowego zużycia lub kosztu.
- Dozwolone nagłówki `x-ratelimit-{limit,remaining,reset}-{requests,tokens}` opisują wyłącznie
  chwilowe limity zapytań i tokenów z ostatniej odpowiedzi API, również błędnej.
  Wartości są walidowane. Brak nagłówków daje „—”. Nie są interpretowane jako saldo,
  dostępny kredyt ani budżet finansowy. Panel wprost informuje o braku danych o saldzie.
- Lokalny miesięczny próg (domyślnie 1 USD) tylko ostrzega. Nie zatrzymuje pytań i nie
  zmienia ustawień OpenAI. Może być zmieniony albo wyłączony pustą wartością.
- Osobny JSON zawiera agregaty dni i ostatni pomiar, bez pytań, odpowiedzi, kluczy i danych
  konta. Zapis jest atomowy, chroniony blokadą w procesie. Awaria zapisu nie przerywa rozmowy,
  a uszkodzony plik nie jest nadpisywany. Odczyt stanu nie wywołuje OpenAI.

Przejrzano implementację, endpoint, frontend, Dockerfile, Compose, konfigurację przykładową
i testy. **Nie dodano logowania, kont, SQLite, HTTPS, migracji historii ani elementów
Stage 3B.** Dotychczasowy format historii i kontrakt `/ask` zachowano. W Compose dodano
wyłącznie ścieżkę pliku zużycia w istniejącym wolumenie, a w Dockerfile kopię nowego modułu.
Nie dodano zależności produkcyjnych. Historyczny `STAGE_3A_REPORT.md` zachowano zgodny z bazą.

## Desktopowy odbiór wizualny

Uruchomiono odizolowany `preview_ui.py` na interfejsie `127.0.0.1` oraz rzeczywisty
Chrome **158.0.8127.37**, w trybie headless z desktopowym viewportem **1600×1200**.
Użyto świeżego profilu wyłącznie w `.test-runs` tego worktree. Nie korzystano z prywatnego
profilu przeglądarki. Po teście zamknięto Chrome i serwer podglądu.

Widoczne oznaczenia: górny banner „Wiadomości demonstracyjne · Bez połączenia z API”,
etykiety DEMO wiadomości i modelu, badge „DEMO · Lokalnie” oraz DEMO przy sumach okresowych.
Dane pochodzą wyłącznie ze stałej demonstracyjnej w pamięci. Podgląd nie importuje silnika,
SDK OpenAI ani modułu pomiarów i nie odczytuje historii, ledgeru ani sekretów.

Sprawdzono w rzeczywistej przeglądarce:

1. Pomiar wejścia/wyjścia/sumy, koszt ostatniej próby, sumy dnia i miesiąca, oznaczenie
   niepełnych danych, dostępne limity oraz przekroczony lokalny próg.
2. Próbę bez `usage` i wyceny: opis braku danych zamiast zer tokenów/kosztu oraz „—” przy limitach.
3. Pusty okres: brak pomiarów i wyceny, bez fikcyjnego zerowego kosztu.
4. Odświeżanie DEMO bez żądania sieciowego; panel można przewijać bez poziomego przepełnienia strony.

Zrzuty zostały otwarte i obejrzane po zapisie. W panelu są czytelne sumy, limity, próg
i wyjaśnienie szacunkowej wyceny. Pasek panelu przewinięto, aby pokazać całą część monitoringu.

| Dowód | Ścieżka |
| --- | --- |
| Panel DEMO z pomiarami i ostrzeżeniem | [Screenshots/api-monitoring-desktop-demo.png](Screenshots/api-monitoring-desktop-demo.png) |
| Panel DEMO bez danych usage/wyceny | [Screenshots/api-monitoring-missing-demo.png](Screenshots/api-monitoring-missing-demo.png) |
| Odtwarzalna kontrola Chrome/CDP | `tests/inspect_monitoring_ui.py` |
| Lokalny wynik przeglądarkowy (ignorowany przez Git) | `.test-runs/api-monitoring-browser-review.json` |

Wynik przeglądarkowy: **PASS**, 0 błędów JavaScript i 0 żądań strony poza lokalnym serwerem.
Żądania do OpenAI dodatkowo blokowano w Chrome; nie klikano odnośnika Billing.

## Regresja i kontrole

**199 PASS, 0 SKIP**, kod zakończenia 0. Poprzedni wynik implementacji: 197 PASS;
dwa nowe przypadki regresji sprawdzają okres z próbą bez `usage` i okres bez prób.
Testy używają syntetycznych danych i blokują połączenia sieciowe.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) '.test-deps'
$testRun = Join-Path (Get-Location) ('.test-runs/monitoring-acceptance-' + [guid]::NewGuid().ToString('N'))
python -m pytest -ra -q --basetemp $testRun
python -m compileall -q app.py ai_service.py rag_engine.py api_usage.py preview_ui.py tests/inspect_monitoring_ui.py
node --check static/app.js
git diff --check
```

Kontrole składni Python/JavaScript i białych znaków: **PASS**. Zestaw obejmuje istniejący
RAG, historię, diagnostykę SDK, FAISS, UI/XSS oraz monitoring: naliczanie, ceny, brak danych,
progi, zmianę dnia/miesiąca, restart, zapis/uszkodzenie pliku i współbieżność wątków.
Integracja z rzeczywistym SDK jest testowana przez transport HTTP w pamięci, bez OpenAI.

Środowisko regresji: Windows / Python 3.13, OpenAI 1.68.2, NumPy 2.5.5, FAISS 1.16.1,
Node.js; pakiety testowe w lokalnym `.test-deps`. Odbiór Chrome używa zainstalowanego
`websocket-client`, bez pobierania WebDrivera. Nie zmieniono globalnego środowiska Pythona
ani przypiętych zależności produkcyjnych.

## Granice odbioru

Nie wykonano płatnych zapytań, nie odczytywano sekretów ani rzeczywistych danych rozmów.
Pracowano tylko w wskazanym worktree i na gałęzi monitoringu. Nie modyfikowano pierwotnego
worktree, niezakończonego Stage 3B ani Raspberry Pi. Nie wykonano scalenia do `main` ani wdrożenia.

To lokalny monitoring pomocniczy, nie księga rozliczeniowa: brak wydatków innych aplikacji,
rabatu cache, podatków i kredytów. Próg korzysta ze znanej części kosztów. Nagłe zakończenie
procesu przed zapisem lub awaria trwałości może utracić pomiar. Ledger obsługuje jedną
instancję zapisującą plik. Nie walidowano ARM64, RAM Pi, budowy Docker ani przypiętego
stosu Python 3.11 / NumPy 1.26.4 / FAISS 1.10.0. Nie wykonywano próby z rzeczywistym
modelem SentenceTransformer ani usługą OpenAI.
