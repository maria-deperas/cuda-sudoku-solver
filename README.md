# Sudoku solver – CUDA (projekt 1.5)

Program rozwiązuje równolegle wiele plansz sudoku 9x9 na GPU (rundy BFS + DFS) oraz, do porównania czasu i kontroli poprawności, na CPU.

## Kompilacja

Wymagania: CUDA Toolkit (`nvcc`; Thrust jest częścią CUDA), `make`. Domyślna architektura: `sm_75` (Tesla T4, gpunode3); dla innej karty zmienić `ARCH` w `Makefile`.

```
make        # buduje ./sudoku (pliki pośrednie w build/)
make clean
```

## Uruchomienie

```
./sudoku method count input_file output_file
```

- `method`: `cpu` albo `gpu`,
- `count`: liczba plansz wczytywanych z początku pliku (> 0, nie większa niż liczba linii w pliku),
- `input_file`, `output_file`: ścieżki do plików.

Przykład:
```
./sudoku gpu 33359 data/sudoku_data.csv out_gpu.txt
./sudoku cpu 33359 data/sudoku_data.csv out_cpu.txt
diff out_gpu.txt out_cpu.txt
```

Przy niepoprawnym wywołaniu (zła liczba argumentów, metoda inna niż `cpu`/`gpu`, `count` niebędące dodatnią liczbą całkowitą) program wypisuje poprawną składnię i kończy działanie.

## Dane

Format pliku wejściowego i wynikowego: jedna plansza w linii, 81 cyfr (0 = puste pole), koniec linii CR+LF.

Obsługa błędnych danych:

| Przypadek | Reakcja programu |
| --- | --- |
| `count` większy niż liczba linii w pliku | komunikat błędu i zakończenie programu |
| plik nie istnieje / nie da się go utworzyć | komunikat błędu i zakończenie programu |
| linia o złej długości lub ze znakiem innym niż cyfra | plansza niepoprawna |
| powtórzona cyfra w wierszu, kolumnie lub kwadracie 3x3 | plansza niepoprawna |
| plansza bez rozwiązania | komunikat „brak rozwiązania” |

Plansze niepoprawne i bez rozwiązania nie przerywają działania programu: w pliku wynikowym w ich miejscu jest 81 zer (zachowana numeracja linii), a przyczyna jest wypisywana na standardowe wyjście.

## Reprezentacja danych

- Plansza spakowana: 4 bity na pole, 41 B zamiast 81 B (`src/board.h`). Pole `c` leży w bajcie `c / 2`, parzyste w młodszych 4 bitach, nieparzyste w starszych.
- Na GPU plansze są w układzie SoA: bajt `j` planszy `b` leży pod indeksem `j * N + b`, więc sąsiednie wątki czytają sąsiednie bajty (dostęp scalony).
- Kandydaci pola liczeni są z 9-bitowych masek wierszy, kolumn i kwadratów 3x3.
- Wątek rozpakowuje planszę do lokalnej tablicy 81 B (pamięć lokalna wątku), liczy na niej i pakuje z powrotem przy zapisie.

## Algorytm (GPU)

Wszystkie plansze wejściowe tworzą jeden wspólny front. Każda plansza frontu pamięta numer planszy wejściowej (`origin`).

Jedna runda BFS:
1. `countKernel` (wątek na planszę): wpisuje cyfry w pola z jednym kandydatem, dopóki plansza się zmienia; plansza z polem bez kandydatów odpada; pełna plansza jest zapisywana jako rozwiązanie (`atomicCAS` na statusie planszy wejściowej gwarantuje jeden zapis); w pozostałych wybierane jest pole z najmniejszą liczbą kandydatów.
2. `thrust::exclusive_scan` liczby dzieci → pozycja dzieci każdej planszy w nowym buforze.
3. `expandKernel` (wątek na planszę): zapisuje dzieci (po jednym na kandydata) do nowego bufora.
4. Zamiana buforów, na CPU kopiowana jest tylko liczba nowych plansz.

BFS kończy się, gdy front jest pusty (wszystko rozwiązane) albo gdy kolejna runda przekroczyłaby limit pamięci (`MEM_FRACTION` wolnej pamięci GPU, z `cudaMemGetInfo`). Pozostałe plansze rozwiązuje `dfsChildrenKernel`: jeden wątek na planszę, iteracyjne przeszukiwanie z nawrotami. Wątek kończy wcześniej, jeśli plansza wejściowa została już rozwiązana w innej gałęzi.

**Głębokość DFS ≤ 81.** Stos nie jest osobną tablicą: lista pustych pól `empties[]` jest ustalona na początku, `depth` to wskaźnik stosu (które puste pole wypełniamy), a ostatnio próbowana cyfra jest zapisana w samej planszy. Każdy poziom wypełnia dokładnie jedno puste pole, a pustych pól jest co najwyżej 81, więc pamięć wątku jest stała (~216 B), niezależnie od liczby rozgałęzień. Ograniczona jest głębokość, nie liczba kroków.

BFS daje dużo niezależnych plansz (zajęcie wszystkich SM), DFS kończy obliczenia bez dodatkowej pamięci.

## Wersja CPU

`src/cpu_solver.cu`: rekurencyjne przeszukiwanie z nawrotami na maskach bitowych, pola wypełniane po kolei (bez propagacji i bez wyboru pola z najmniejszą liczbą kandydatów). Służy do sprawdzenia poprawności wyników GPU (`diff`) i porównania czasu. Uwaga: wersja GPU używa propagacji i wyboru pola o najmniejszej liczbie kandydatów, więc przyspieszenie w tabeli wynika częściowo z lepszego algorytmu, a nie tylko z równoległości.

## Wypisywane informacje

Na standardowe wyjście program wypisuje:
- komunikat dla każdej planszy niepoprawnej lub bez rozwiązania,
- podsumowanie: liczba plansz rozwiązanych i nierozwiązanych/niepoprawnych, dla GPU liczba rund BFS,
- tabelę czasów [ms]: wczytywanie, zapis oraz
  - CPU: rozwiązywanie,
  - GPU: przygotowanie na CPU (walidacja, konwersja AoS ↔ SoA), kopiowanie na GPU, BFS, DFS, kopiowanie z GPU, razem.

Błędy CUDA (alokacja, kopiowanie, uruchomienie kernela, Thrust) są sprawdzane po każdej operacji; program wypisuje komunikat, zwalnia całą pamięć GPU i kończy działanie.

## Pliki

| Plik | Zawartość |
| --- | --- |
| `Makefile` | kompilacja (`make`, `make clean`) |
| `src/main.cu` | argumenty, pomiar czasu, wybór metody, podsumowanie |
| `src/io.cu`, `src/io.h` | wczytywanie i zapis plików, wykrywanie złych linii |
| `src/board.h` | spakowana plansza: 4 bity na pole, 41 B, `getCell` / `setCell` |
| `src/cpu_solver.cu`, `.h` | wersja CPU: przeszukiwanie z nawrotami (rekurencyjne, maski bitowe) |
| `src/gpu_solver.cu`, `.h` | wersja GPU, część hosta: walidacja, SoA, alokacje, pętla rund BFS, DFS, pomiar czasu |
| `src/gpu_kernels.cuh` | funkcje `__device__` (`unpackSoA`, `packSoA`, `boxOfD`) i deklaracje kerneli |
| `src/gpu_kernels.cu` | kernele: `countKernel` (propagacja + wybór pola), `expandKernel`, `dfsChildrenKernel` |

## Parametry GPU

- `MEM_FRACTION` (`gpu_solver.cu`, obecnie 0.006): część wolnej pamięci GPU, jaką może zająć front BFS. Gdy kolejna runda przekroczyłaby ten limit, BFS kończy się, a pozostałe plansze rozwiązuje DFS.
- `MAX_ROUNDS` (81): górny limit liczby rund BFS (każda runda wypełnia co najmniej jedno pole, więc więcej rund nie jest potrzebne).
- rozmiar bloku: 128 wątków.

## Pomiary (Tesla T4, gpunode3)

Wszystkie wyniki GPU zgodne z CPU (`diff` bez różnic).

| count | CPU [ms] | przygotowanie CPU [ms] | H2D [ms] | BFS [ms] | rundy | DFS [ms] | D2H [ms] | GPU razem [ms] | przyspieszenie |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 000 | 7 485.4 | 1.35 | 0.12 | 11.48 | 20 | 0.00 | 0.06 | 13.01 | ~575× |
| 10 000 | 74 883.8 | 8.66 | 0.27 | 50.61 | 20 | 0.00 | 0.24 | 59.79 | ~1 250× |
| 33 359 | 148 823.9 | 28.61 | 33.51 | 120.36 | 23 | 0.00 | 0.81 | 183.30 | ~810× |

Dzięki propagacji pól z jednym kandydatem front BFS zwykle nie osiąga limitu pamięci: BFS kończy się sam, gdy wszystkie plansze są rozwiązane, i DFS nie jest uruchamiany.

### Dobór `MEM_FRACTION` (30 000 plansz, wersja przed dodaniem propagacji)

| MEM_FRACTION | limit plansz | rundy BFS | BFS [ms] | DFS [ms] | razem [ms] |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 760 872 | 11 | 62.6 | 885.9 | 949 |
| 0.01 | 1 521 745 | 17 | 158.9 | 421.8 | 581 |
| 0.02 | 3 043 491 | 62 | 592.2 | 0 | 592 |

Za mały limit: BFS kończy się wcześnie i DFS dostaje plansze z wieloma pustymi polami. Za duży: BFS rozwiązuje wszystko sam (62 rundy).

### Wpływ kolejnych zmian

| wersja | BFS + DFS [ms] |
| --- | --- |
| sam DFS, jeden wątek na planszę wejściową (wersja początkowa, cały plik) | ~32 000 |
| BFS + DFS, DFS bez wczesnego wyjścia (30 000 plansz) | 763 |
| BFS + DFS, DFS kończy pracę, gdy inna gałąź rozwiązała planszę (30 000 plansz) | 581 |
| + propagacja pól z jednym kandydatem (cały plik) | 120 |

## Zmiany względem dokumentacji wstępnej

- Wczytywanie przez `fgets` zamiast `fread`: prostsza obsługa złych linii.
- Tylko pola z jednym kandydatem: to wystarcza, BFS rozwiązuje cały plik bez DFS.
- `propagate` + `countChildren` połączone w `countKernel` (zgodnie z planem): plansza czytana raz.
- `thrust::exclusive_scan` zamiast własnej sumy prefiksowej: gotowa, zoptymalizowana implementacja.
- Bufory alokowane co rundę: rozmiar frontu znany dopiero po sumie prefiksowej.
- DFS bez pamięci współdzielonej: po dodaniu propagacji DFS uruchamia się rzadko.
- BFS kończy się tylko po przekroczeniu limitu pamięci lub gdy nie ma już aktywnych plansz.
- Własna wersja CPU zamiast `sudokuCPU.lib`: biblioteka działa tylko na Windows, testy na Linuksie.