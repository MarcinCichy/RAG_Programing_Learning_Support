# Zgodność modelu i indeksu — weryfikacja 2026-12-13

Zapis weryfikacji przeniesiony bez utraty danych z README w wersji `2ce4b9c`. Opisuje wykonane wówczas czynności, nie nowe operacje na danych lub Raspberry Pi.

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

## Sumy kontrolne i pochodzenie danych

Powyższe identyfikatory generacji i rewizji zachowano dosłownie. Manifest oraz `verification.json` zawierają sumy SHA-256 artefaktów i snapshotu opisane w raporcie. Pierwotne README nie zawierało liczbowych sum poszczególnych plików; nie są tu uzupełniane na podstawie prywatnych danych ani zgadywane. Procedura kontroluje je lokalnie przez `check_index.py` oraz `rebuild_verified_index.py`.

[Powrót do README](../README.md)
