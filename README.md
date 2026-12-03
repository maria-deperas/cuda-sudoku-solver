# Sudoku solver – CUDA (projekt 1.5)

Program rozwiązuje równolegle wiele plansz sudoku 9x9 na GPU (BFS + DFS) oraz, do porównania, na CPU.

## Kompilacja

Wymagania: CUDA Toolkit (nvcc, Thrust jest częścią CUDA). Domyślna architektura: `sm_75` (Tesla T4, gpunode3); dla innej karty zmienić `ARCH` w `Makefile`.

```
make
make clean
```

## Uruchomienie

```
./sudoku method count input_file output_file
```

- `method`: `cpu` albo `gpu` (wielkość liter ma znaczenie),
- `count`: liczba plansz wczytywanych z początku pliku (> 0, nie większa niż liczba linii w pliku),
- `input_file`, `output_file`: ścieżki do plików.

Przykład:
```
./sudoku gpu 33359 data/sudoku_data.csv out_gpu.txt
```

Przy niepoprawnym wywołaniu program wypisuje poprawną składnię.

## Dane

Plik wejściowy: jedna plansza w linii, 81 cyfr (0 = puste pole), koniec linii CR+LF. Plik wynikowy ma ten sam format.
Przykładowe dane: `sudoku_data.csv`, 33 359 plansz.

Plansze niepoprawne (zła długość linii, znak inny niż cyfra, powtórzona cyfra w wierszu / kolumnie / kwadracie) oraz plansze bez rozwiązania nie przerywają działania programu: w pliku wynikowym w ich miejscu jest 81 zer (zachowana numeracja linii), a przyczyna jest wypisywana na standardowe wyjście.

## Wypisywane informacje

Na standardowe wyjście program wypisuje:
- komunikat dla każdej planszy niepoprawnej lub bez rozwiązania,
- podsumowanie: liczba plansz rozwiązanych i nierozwiązanych/niepoprawnych, dla GPU liczba rund BFS,
- tabelę czasów [ms]: wczytywanie, zapis oraz
  - CPU: rozwiązywanie,
  - GPU: przygotowanie na CPU (walidacja, konwersja AoS ↔ SoA), kopiowanie na GPU, BFS, DFS, kopiowanie z GPU, razem.

## Pliki

| Plik | Zawartość |
| --- | --- |
| `src/main.cu` | argumenty, pomiar czasu, wybór metody, podsumowanie |
| `src/io.cu`, `src/io.h` | wczytywanie i zapis plików, wykrywanie złych linii |
| `src/board.h` | spakowana plansza: 4 bity na pole, 41 B, `getCell` / `setCell` |
| `src/cpu_solver.cu`, `.h` | wersja CPU: przeszukiwanie z nawrotami (rekurencyjne, maski bitowe) |
| `src/gpu_solver.cu`, `.h` | wersja GPU, część hosta: walidacja, SoA, alokacje, pętla rund BFS (`countKernel` → `thrust::exclusive_scan` → `expandKernel`), DFS, pomiar czasu |
| `src/gpu_kernels.cuh` | funkcje `__device__` (`unpackSoA`, `packSoA`, `boxOfD`) i deklaracje kerneli |
| `src/gpu_kernels.cu` | kernele: `countKernel` (propagacja + wybór pola), `expandKernel`, `dfsChildrenKernel` |

## Parametry GPU

- `MEM_FRACTION` (`gpu_solver.cu`, domyślnie 0.01): część wolnej pamięci GPU, jaką może zająć front BFS. Gdy kolejna runda przekroczyłaby ten limit, BFS kończy się, a pozostałe plansze rozwiązuje DFS (jeden wątek na planszę).
- `MAX_ROUNDS` (81): górny limit liczby rund BFS.
- rozmiar bloku: 128 wątków.

## Pomiary (Tesla T4, gpunode3)

Wszystkie wyniki GPU zgodne z CPU (`diff` bez różnic).

| count | CPU [ms] | przygotowanie CPU [ms] | H2D [ms] | BFS [ms] | rundy | DFS [ms] | D2H [ms] | GPU razem [ms] | przyspieszenie |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 000 | 7 485.4 | 1.35 | 0.12 | 11.48 | 20 | 0.00 | 0.06 | 13.01 | ~575× |
| 10 000 | 74 883.8 | 8.66 | 0.27 | 50.61 | 20 | 0.00 | 0.24 | 59.79 | ~1 250× |
| 33 359 | 148 823.9 | 28.61 | 33.51 | 120.36 | 23 | 0.00 | 0.81 | 183.30 | ~810× |

Dzięki propagacji pól z jednym kandydatem front BFS nie osiąga limitu pamięci: BFS kończy się sam, gdy wszystkie plansze są rozwiązane, i DFS nie jest uruchamiany.

Serwer gpunode3 jest współdzielony, więc czasy zależą od obciążenia karty przez innych użytkowników (np. BFS dla całego pliku 120–235 ms). Limit frontu BFS jest liczony z aktualnie wolnej pamięci GPU, więc gdy inny proces zajmuje pamięć, BFS może zatrzymać się wcześniej i resztę rozwiązuje DFS. Zaobserwowany przykład dla całego pliku: 5 rund BFS (56 ms) + DFS (2 249 ms), wynik nadal zgodny z CPU.

### Dobór `MEM_FRACTION` (30 000 plansz, wersja przed propagacją)

| MEM_FRACTION | limit plansz | rundy BFS | BFS [ms] | DFS [ms] | razem [ms] |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 760 872 | 11 | 62.6 | 885.9 | 949 |
| 0.01 | 1 521 745 | 17 | 158.9 | 421.8 | 581 |
| 0.02 | 3 043 491 | 62 | 592.2 | 0 | 592 |

Za mały limit: BFS kończy się wcześnie i DFS dostaje plansze z wieloma pustymi polami. Za duży: BFS rozwiązuje wszystko sam (62 rundy). Najkrótszy łączny czas dawało 0.01.

### Wpływ kolejnych zmian

| wersja | BFS + DFS [ms] |
| --- | --- |
| sam DFS, jeden wątek na planszę wejściową (wersja początkowa, cały plik) | ~32 000 |
| BFS + DFS, DFS bez wczesnego wyjścia (30 000 plansz) | 763 |
| BFS + DFS, DFS kończy pracę, gdy inna gałąź rozwiązała planszę (30 000 plansz) | 581 |
| + propagacja pól z jednym kandydatem (cały plik) | 120 |
