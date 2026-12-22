# FroggerLab — końcowy audyt repozytorium

Data: 2026-12-22. Projekt: `MarcinCichy/rag_programing_learning_support`.
Gałąź pracy: `feature/stage3a-api-monitoring`; stan wejściowy: `2ce4b9c`.

**Ocena: w dostępnym zakresie nie wykryto rzeczywistych sekretów ani krytycznych danych
prywatnych wymagających wstrzymania publikacji.** To wynik audytu repozytorium, nie gwarancja
braku dowolnych danych w systemach GitLab ani test bezpieczeństwa działającej aplikacji.

## Zakres i dowody

- Odświeżono `origin` z tagami i przycinaniem nieaktualnych referencji, bez modyfikacji
  pozostałych worktree. Repozytorium nie jest płytkie. Przejrzano cztery dostępne gałęzie
  zdalne, wszystkie lokalne referencje oraz całą osiągalną historię: **27 commitów,
  123 unikalne bloby i 48 historycznych ścieżek** przed zmianami porządkowymi.
  Zdalne tagi: **0**.
- Zdalne gałęzie: `main`, `feature/stage2-conversation-context`, `feature/stage3-modern-ui`,
  `feature/stage3a-api-monitoring`. Odczyt lokalnej referencji
  `feature/stage3-production-readiness` służył wyłącznie potwierdzeniu jej zachowania;
  nie odczytywano ani nie zmieniano niezapisanej pracy w jej worktree.
- Przeskanowano historię i kopię wyłącznie śledzonego drzewa przez **Gitleaks 8.30.1**,
  z pełną redakcją wartości, bez pomijania komentarzy `gitleaks:allow`, z dekodowaniem do
  głębokości 3 i analizą archiwów do głębokości 2. Wynik obu skanów: **0 znalezisk**,
  kod zakończenia 0. Po zmianach wykonano ponowny skan aktualnego drzewa.
- Skaner pobrano z [oficjalnego wydania Gitleaks](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1).
  Zweryfikowano SHA-256 archiwum Windows x64 względem sum opublikowanych przez wydawcę:
  `d29144deff3a68aa93ced33dddf84b7fdc26070add4aa0f4513094c8332afc4e`.
  [Dokumentacja skanera](https://github.com/gitleaks/gitleaks) opisuje skan historii i redakcję.
  Narzędzie i lokalne wyniki pozostają w ignorowanym `.test-runs/final-audit`, poza commitem.
- Uzupełniająca kontrola wszystkich historycznych nazw i tekstowych blobów szukała
  kluczy usług, kluczy prywatnych, poświadczeń w URL, prywatnych adresów i ścieżek,
  e-maili, `.env`, backupów, archiwów, baz, danych rozmów, książek, indeksów i wag.
  Dodatkowo sprawdzono metadane autorów commitów bez kopiowania ich wartości do raportu.
- Obejrzano dziewięć istniejących obrazów: dwa z wdrożenia, dwa DEMO monitoringu,
  cztery DEMO Stage 3A i stary zrzut interfejsu. Nie zauważono kluczy, danych logowania,
  nazwisk, prywatnych adresów infrastruktury ani stron książki. Obrazy nie podlegają
  niezawodnej detekcji sekretów przez sam tekstowy skaner; ocena była również wizualna.

## Klasyfikacja znalezisk

| Klasa | Wynik i działanie |
| --- | --- |
| Krytyczne | Nie wykryto rzeczywistych tokenów OpenAI/Anthropic/innych usług, kluczy prywatnych, haseł, śledzonego `.env`, baz ani prywatnych plików rozmów. Nie ma podstaw do żądania rotacji na podstawie tego skanu. |
| Wymagające decyzji | Projekt jest publiczny. Historia zawiera jeden osobisty identyfikator e-mail autora/commitera oraz lokalną ścieżkę profilu w starszych README. Wartości pominięto. Bieżącą dokumentację uogólniono; historii nie przepisywano. Decyzja o publiczności i ewentualnej anonimizacji historii pozostaje u właściciela. Nie są to aktywne poświadczenia. |
| Niepotrzebne | `Screenshots/screenshot1.png`: nieaktualny, niepodlinkowany zrzut dawnego UI. Po sprawdzeniu referencji i zależności usunięto go z bieżącej wersji. Pozostaje w historii Git. |
| Prawidłowe | Kod, testy, przypięte zależności, dokumentacja, `.env.example` bez wartości klucza, dwa rzeczywiste zrzuty i zrzuty DEMO stanowiące dowody historycznych odbiorów. Zachowano je. |

Nie znaleziono w osiągalnych drzewach Git PDF/EPUB, wygenerowanych indeksów FAISS,
wag modelu, katalogów cache, backupów, archiwów, baz i eksportów rozmów. Samo występowanie
ich nazw w procedurach nie jest publikacją tych danych. Obrazy pokazują ogólne pytania
edukacyjne, liczbę rozmów i pomiarów oraz czas pomiaru; nie są pełną historią rozmów.

## Porządek dokumentacji i plików

1. `README.md`: aktualny cel, MiniLM → FAISS → OpenAI, wymagania, start lokalny,
   odtworzenie Dockera, dwa rzeczywiste obrazy, monitoring i linki do szczegółów.
   Stan wdrożenia opisano jako informację potwierdzoną przez właściciela; audyt nie
   łączył się z instalacją produkcyjną.
2. `docs/MODEL_INDEX_VERIFICATION.md`: pełna sekcja weryfikacji z 2026-12-13 przeniesiona
   dosłownie, z rewizją MiniLM, 84 × 384 współrzędnymi, tolerancjami, cosinusem,
   identyfikatorami obu generacji, procedurą odbudowy i przyczyną wcześniejszej niezgodności.
   Opis kontroli sum zachowano; pierwotny README nie zawierał liczbowych sum poszczególnych
   prywatnych artefaktów, dlatego ich nie odczytywano i nie dopisywano.
3. `docs/API_MONITORING.md`: zachowane szczegóły pomiaru, stawek, progu i awarii zapisu.
4. `docs/TECHNICAL_NOTES.md`: zachowane szczegóły diagnostyki, kontekstu, cache,
   przygotowania PDF, uruchomienia i testów; wcześniejsze wyniki oznaczono jako historyczne.
5. `docs/STAGE1_VERIFICATION.md`: przeniesiony raport etapu 1 z uogólnioną ścieżką
   profilu użytkownika, bez utraty wyników i procedur.
6. `.gitignore`: wzmocniono wykluczenia kopii `.env`, backupów, archiwów, baz i kluczy.
   Zamiast wykluczania całego `Docs/` wykluczono formaty źródłowych książek, tak aby
   `docs/*.md` dało się śledzić także na Windowsie. Wzorce sprawdzono poleceniem
   `git check-ignore --no-index`; `.env.example` i dokumentacja pozostają dozwolone.
7. Usunięto wyłącznie `Screenshots/screenshot1.png`. Kod, wagi, inne zrzuty oraz
   historyczne raporty Stage 3A i monitoringu pozostały bez zmian.

`.dockerignore` skontrolowano i pozostawiono bez zmian: biała lista dopuszcza wyłącznie
Dockerfile, zależności, potrzebne moduły, szablony i zasoby statyczne. Dokumentacja,
sekrety, historia, modele, indeksy i wyniki audytu nie trafiają do obrazu.

## GitLab: co udało się potwierdzić

Odczytano wyłącznie publiczne metadane API GitLab, bez tokena i bez żądania wartości zmiennych:

- widoczność projektu: **publiczny**;
- `main`: **chroniony**, force push wyłączony; publiczna reguła push/merge wskazuje
  poziom Maintainer (40);
- pozostałe trzy widoczne gałęzie: niechronione;
- lista dostępnych publicznie pipeline'ów: pusta;
- endpoint zadań CI/CD: **401**, brak dostępu do pełnego inwentarza zadań i artefaktów.

Nie ma aktywnego uwierzytelnionego połączenia GitLab pozwalającego ocenić wszystkie
zmienne, ich maskowanie/ochronę, rzeczywiste członkostwa, deploy/access tokens,
runnerów, prywatne artefakty, pakiety i ustawienia instancji. Wartości zmiennych nie były
pobierane. Brak widocznych pipeline'ów nie dowodzi braku wszystkich artefaktów.
Nie sprawdzano forków, ukrytych referencji MR, usuniętych obiektów poza osiągalną historią,
kopii po stronie serwera ani danych spoza tego repozytorium.

## Weryfikacja i zamknięcie

- Regresja uruchomiona mimo braku zmian plików wykonywalnych: **199 PASS, 0 SKIP**,
  kod zakończenia 0, z blokadą sieci i danymi syntetycznymi. Środowisko testowe: lokalny
  Python 3.13 i zależności z `.test-deps`; nie jest to nowa walidacja ARM64 ani stosu produkcyjnego.
- Linki lokalne i obrazy README oraz przeniesionej dokumentacji sprawdzono względem
  rzeczywistych ścieżek. Dwa obrazy wdrożenia zachowano bez zmian bajtowych.
- `git diff --check`: PASS. Ponowny skan Gitleaks aktualnego drzewa: PASS, 0 znalezisk.
- Brak zmian w `app.py`, silniku RAG, monitoringu, szablonach, zasobach aplikacji,
  Dockerfile, Compose, zależnościach i testach. Nie odczytywano prywatnej historii ani
  plików `.env`; sprawdzano tylko śledzone dane. Nie budowano obrazu i nie uruchamiano API.
- W momencie pobrania referencji `origin/main` i gałąź monitoringu wskazywały `2ce4b9c`.
  Sprawdzono możliwość fast-forward do dokumentacyjnego HEAD. Publikacja obejmuje
  wyłącznie te dwie referencje, bez force push i bez zmiany lokalnej gałęzi `main`.
- Identyfikator końcowej rewizji: commit zawierający ten raport na
  `origin/feature/stage3a-api-monitoring` i po fast-forward także `origin/main`.
  Pełny SHA można odczytać przez `git log -1 --format=%H -- REPOSITORY_FINAL_AUDIT.md`;
  jego wartość i rzeczywisty wynik obu pushów podano w końcowym potwierdzeniu odbioru.
  Raport nie zawiera z góry zadeklarowanego wyniku jeszcze niewykonanej operacji sieciowej.

**Produkcja pozostała nietknięta przez ten audyt:** nie wykonywano połączeń ani poleceń
na Raspberry Pi, nie zmieniano obrazu `rag-container:froggerlab-94df6ae`, historii,
konfiguracji ani danych produkcyjnych. Nie naruszono oryginalnego worktree ani niezapisanej
pracy `feature/stage3-production-readiness`. Zmiany dokumentacyjne nie wymagają wdrożenia.
