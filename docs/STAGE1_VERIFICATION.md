# Historyczny raport etapu 1 — 2026-12-11

Archiwalny zapis przeniesiony z README `2ce4b9c`. Wyniki dotyczą wskazanych dat i wersji, a nie aktualnego stanu produkcji. Lokalną ścieżkę profilu użytkownika uogólniono; procedury, wyniki i ograniczenia zachowano.

Zakres pozostaje ograniczony do architektury i stabilności. Etap 2 nie jest rozpoczęty; historia nie jest przekazywana do AI. Poprawki z tej weryfikacji są lokalne i nie zostały wdrożone na Pi.

### Dowody z Raspberry Pi przekazane przez użytkownika

Użytkownik potwierdził zbudowanie obrazu `rag-container:stage1` na Pi 3B/ARM64, działanie PyTorch 2.6.0 i FAISS 1.10.0, odczyt oraz wyszukiwanie w indeksie 84 dokumentów o wymiarze 384, działanie all-MiniLM-L6-v2 offline, Gunicorna i Flaska z HTTP 200 na testowym porcie 15010 oraz widoczność odzyskanej historii. Nie wykonywano z tej sesji połączeń z Pi ani niezależnego powtórzenia tych prób. Te wyniki uzupełniają wcześniejszą lokalną walidację, nie stanowią testu najnowszych lokalnych poprawek.

### Lokalne wyniki i diagnoza

- Wynik wyjściowy: **20 PASS / 1 SKIP**, kod zakończenia pytest 0. `-ra` wskazało dokładnie `No module named 'faiss'` w `test_real_faiss_roundtrip_if_installed`. Również NumPy nie jest zainstalowane lokalnie, ale wykonanie zatrzymuje się już na braku FAISS. To brak zależności w używanym Pythonie 3.13, nie błąd testu ani skutek uprawnień Windows. Nie jest to dowód, że Windows nie obsługuje FAISS.
- Osobny problem następuje w `atexit`, po zakończeniu testów: pytest 9.0.2 wywołuje `cleanup_numbered_dir` → `cleanup_dead_symlinks` → `resolve().exists()` dla `%TEMP%\pytest-of-<użytkownik>\pytest-current`. Ten wpis jest punktem dowiązania, a jego odczyt kończy się `PermissionError / WinError 5`. Właścicielem katalogu nadrzędnego jest konto sandboxa. Nie udało się odczytać celu dowiązania; nie rozstrzygnięto, czy odmowa wynika z jego ACL, celu czy ograniczeń środowiska. Nie usuwano tego wpisu ani nie zmieniano uprawnień.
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

[README](../README.md)
