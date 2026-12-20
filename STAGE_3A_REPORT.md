# Stage 3A — modernizacja UI

**Status: ZATWIERDZONY — Stage 3A**

Gałąź: `feature/stage3-modern-ui`. Baza: lokalny `main`, commit `2f9e2aa`. Prace nad UI zakończone lokalnie 2026-12-17; wygląd zatwierdzony przez właściciela 2026-12-21. Zamknięcie etapu obejmuje commit `Complete Stage 3A modern FroggerLab interface` i push wyłącznie tej gałęzi. Nie obejmuje scalenia z `main` ani wdrożenia.

## Co zmieniono

Nowy ciemny interfejs „Frogger Lab” ma panel rozmów, powitanie z trzema przykładami pytań, czytelne wiadomości, pole wielowierszowe przy dolnej krawędzi i osobny panel asystenta. Zielone akcenty i ilustracja żaby są lekkimi elementami CSS/SVG. Nie dodano frameworka ani procesu budowania frontendu.

- Rozmowy: tworzenie, wybór i wyróżnienie aktywnej, usunięcie z potwierdzeniem, reset z potwierdzeniem, zakończenie sesji. Na telefonie rozmowy znajdują się w wysuwanym panelu.
- Pytania: przykłady tylko wypełniają pole. Pierwsze świadome wysłanie tworzy rozmowę, jeżeli żadna nie jest wybrana. Enter wysyła, Shift+Enter dodaje wiersz; wprowadzanie IME nie wysyła pytania.
- Stan oczekiwania: komunikat i blokada ponownego wysłania oraz zmiany rozmowy. Błędy HTTP 400/503 są wyświetlane z dotychczasowego JSON. Błędy połączenia lub niepoprawny JSON mają bezpieczny komunikat, bez surowych danych serwera.
- Wiadomości i kod: zachowane podziały wierszy, bezpieczne bloki Python, lokalne kolorowanie i kopiowanie z obsługą odmowy dostępu do schowka. Długie wiadomości przewijają się w panelu, a długie linie kodu we własnym bloku.
- Status: konfiguracja i ostatni wynik są opisane osobno. Samo otwarcie strony nie sprawdza API płatnym żądaniem i nie deklaruje zweryfikowanego FAISS. Potwierdzenie indeksu pojawia się po udanej odpowiedzi.
- Koszty: tokeny i koszt mają oznaczenie braku pomiaru. Nie ma zmyślonego salda; jest link do oficjalnego Billing.

## Zmienione i nowe pliki

| Plik | Zmiana |
| --- | --- |
| `app.py` | Wyłącznie renderowanie `GET /`: bezpieczny stan startowy UI, nazwa modelu z walidacją i opis dostępności. Pozostałe endpointy i ich kontrakty bez zmian. |
| `templates/index.html` | Nowy semantyczny układ, dostępne etykiety, lokalne zasoby, stan startowy JSON przez `tojson`. |
| `static/styles.css` | Ciemny motyw i responsywność, stany aktywne/oczekiwania/błędów, kod i schowek. |
| `static/app.js` | Oddzielona logika interfejsu, zachowany kontrakt API, bezpieczne renderowanie i obsługa operacji. |
| `preview_ui.py` | Izolowany podgląd, syntetyczne rozmowy tylko w RAM, wszystkie odpowiedzi oznaczone DEMO. |
| `tests/frontend_ask_harness.js` | Aktualizacja testu do rzeczywistego pliku `static/app.js`; zachowana blokada niebezpiecznych operacji HTML, rozszerzenie o nowe kontrolki. |
| `tests/test_stage3_ui.py` | Testy nowego UI, statusu, klawiatury, błędów i izolacji podglądu. |
| `RAG_ARCHITECTURE.md` | Opis rzeczywistego kodu, przepływu danych, konfiguracji, uruchomienia i późniejszej aktualizacji obrazu. |
| `STAGE_3A_REPORT.md` | Ten raport. |
| `Screenshots/stage3a-*.png` | Cztery zrzuty podglądu wykonane w Chrome. |

Silnik `rag_engine.py`, `ai_service.py`, historia, indeksy i cache modeli pozostają bez zmian. `compose.yaml.bak` zachowano. Nie odczytywano `.env` ani rzeczywistej historii w celu podglądu. Nie dodawano nowych zależności produkcyjnych.

## Jak obejrzeć UI

```powershell
.\.venv\Scripts\python.exe preview_ui.py
```

- Start: `http://127.0.0.1:5011/`.
- Przykładowa rozmowa z kodem: `http://127.0.0.1:5011/?view=conversation`.
- Zakończenie podglądu: Ctrl+C.

Serwer używa wyłącznie danych w pamięci. Banner i etykiety DEMO odróżniają je od odpowiedzi API. Wysyłanie pytania zwraca jawny komunikat 503 o trybie demonstracyjnym. Nie czyta klucza ani historii, nie importuje silnika. Uruchomienie nie wymaga aktywnego API ani lokalnego modelu.

### Zrzuty do odbioru

- [Desktop — ekran startowy, 1440×1000](Screenshots/stage3a-desktop.png)
- [Desktop — rozmowa i kod, 1440×1000](Screenshots/stage3a-conversation.png)
- [Mobile — ekran startowy, 390×844](Screenshots/stage3a-mobile.png)
- [Mobile — rozmowa i kod, 390×844](Screenshots/stage3a-mobile-conversation.png)

Wszystkie obrazy przedstawiają dane demonstracyjne. Końcowe zrzuty wykorzystują dokładną emulację viewportu DevTools, a nie jedynie rozmiar okna Chrome.

## Wyniki weryfikacji

| Kontrola | Wynik |
| --- | --- |
| Pełny pytest, `.venv`, Python 3.11.9 | **174 PASS**, 0 SKIP, bez ostrzeżeń o uprawnieniach pytest |
| Dotychczasowe 158 testów | Przeszły po dostosowaniu harnessu do przeniesienia skryptu z HTML do `static/app.js` |
| Nowe testy Stage 3A | **16 PASS** |
| Składnia `static/app.js` i harnessu | `node --check` — OK |
| Składnia Pythona | `compileall` — OK |
| Białe znaki w diffie | `git diff --check` — OK |
| Podgląd HTTP | 200 |
| Chrome: desktop i mobile, start i rozmowa | Brak wyjątków JavaScript; szerokość dokumentu równa viewportowi, bez poziomego przepełnienia |

Testy używają syntetycznych plików historii i mockowanych operacji AI. Połączenia sieciowe w pytest są blokowane. Test schowka używa atrapy, więc nie nadpisuje schowka systemowego. Node.js jest narzędziem testowym, nie zależnością aplikacji na Pi. Wykorzystano unikalny `--basetemp` w `.test-runs`, pozostawiając systemowy katalog pytest bez zmian.

Przy odbiorze końcowym 2026-12-21 ponowiono komplet testów ze względu na formatowanie CSS wykonane po wcześniejszym przebiegu. Potwierdzono **174 PASS**, poprawną składnię JS/Pythona, cztery zrzuty o zadeklarowanych rozmiarach oraz `git diff --check`. Zawartość `RAG_ARCHITECTURE.md` jest zgodna z zaakceptowanym kodem. Sekrety, historia, indeksy, cache i artefakty testów pozostają poza commitem.

Testy bezpieczeństwa obejmują pytania, odpowiedzi, historię, identyfikatory rozmów i kod: `img/onerror`, `svg/onload`, znaczniki `script`, `javascript:`, encje HTML i `iframe/srcdoc`. Harness przerywa przy próbie `innerHTML`, `outerHTML` lub `insertAdjacentHTML`. Renderowanie używa tekstu i stałych elementów/klas; nie wprowadzono Markdown interpretującego HTML. Dotychczasowe testy pamięci konwersacyjnej i niezapisywania błędów również przeszły.

W pierwszej próbie Chrome w sandboxie zgłosił błąd uprawnień procesu GPU; podgląd wykonano później poprawnie w headless Chrome poza sandboxem. Pierwszy test izolacji podglądu nadmiernie blokował względny import `flask.app`; poprawiono sam warunek testowy. Końcowy zestaw nie ma błędów. Pierwszy zrzut mobilny był przycięty przez sposób ustawienia okna; DevTools potwierdził poprawny viewport 390 px i wygenerował końcowe obrazy.

## Ograniczenia i późniejsza walidacja

- Nie wykonano prawdziwego zapytania OpenAI ani wdrożenia/budowy obrazu na Raspberry Pi. Nowy UI nie zmienia MiniLM, FAISS, kontekstu ani diagnostyki AI.
- Nie zmierzono RAM i opóźnień na Pi. Statyczny JS i CSS mają razem około 40 KiB bez kompresji; nie dodano frameworka, npm, zewnętrznych fontów ani CDN.
- Testy interakcji używają Node i atrapy DOM. Prawdziwy Chrome posłużył do renderowania i kontroli widoków; nie zastępuje to pełnego testu manualnego wszystkich przycisków na fizycznym telefonie i jego klawiaturze ekranowej.
- Kopiowanie zależy od uprawnień przeglądarki i bezpiecznego kontekstu. Przy odmowie UI podaje instrukcję ręcznego skopiowania.
- Lokalny highlighter podkreśla podstawowe tokeny Pythona. Nie jest pełnym parserem ani silnikiem Markdown.
- Lista rozmów zachowuje nazwy wynikające z rzeczywistych identyfikatorów. Backend nie dostarcza dat ani tytułów, więc UI ich nie wymyśla.
- Status „Skonfigurowany” nie gwarantuje salda, uprawnień, dostępności API ani kompletności modelu; działanie jest potwierdzane dopiero zapytaniem użytkownika.
- Obowiązuje dotychczasowy globalny wybór rozmowy i model jednego użytkownika. UI blokuje operacje w bieżącej karcie, ale nie dodaje obsługi wielu sesji.

Po akceptacji wyglądu przyszły obraz musi zawierać `app.py`, `templates/index.html`, `static/styles.css` i nowy `static/app.js`. Obecny Dockerfile już kopiuje te ścieżki. Indeks, model i trwała historia nie wymagają migracji z powodu Stage 3A. Dokumentacja architektury opisuje dalsze przygotowanie; w tej pracy żadnych operacji wdrożeniowych nie wykonano.

**Wygląd zaakceptowany. Stage 3A zamknięty w zakresie kodu i dokumentacji. Stage 3B — docelowe wdrożenie na Raspberry Pi 3B — nie został rozpoczęty i wymaga osobnego polecenia.**
