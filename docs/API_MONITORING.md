# Monitoring OpenAI API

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

[Raport odbioru](../API_MONITORING_REPORT.md) · [README](../README.md)
