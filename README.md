# Sudoku solver – CUDA (projekt 1.5)

Program rozwiązuje równolegle wiele plansz sudoku 9x9 na GPU (BFS + DFS) oraz, do porównania, na CPU.

## Kompilacja

Wymagania: CUDA Toolkit (nvcc, Thrust jest częścią CUDA). Domyślna architektura: `sm_75` (Tesla T4, gpunode3); dla innej karty zmienić `ARCH` w `Makefile`.

```
make            # albo make -j4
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
Przykładowe dane (`sudoku_data.csv`, 33 359 plansz) nie są w repozytorium – należy je umieścić w katalogu `data/`.

Plansze niepoprawne (zła długość linii, znak inny niż cyfra, powtórzona cyfra w wierszu / kolumnie / kwadracie) oraz plansze bez rozwiązania nie przerywają działania programu: w pliku wynikowym w ich miejscu jest 81 zer (zachowana numeracja linii), a przyczyna jest wypisywana na standardowe wyjście.

## Wypisywane informacje

Na standardowe wyjście (można przekierować do pliku) program wypisuje liczbę wczytanych plansz, czasy etapów (wczytywanie, kopiowanie na GPU, BFS, DFS, kopiowanie z GPU, zapis; dla CPU czas obliczeń), liczbę rund BFS, liczbę plansz przekazanych do DFS oraz liczbę plansz rozwiązanych, bez rozwiązania i niepoprawnych.

## Pliki

| Plik | Zawartość |
| --- | --- |
| `src/main.cu` | argumenty, pomiar czasu, wybór metody, podsumowanie |
| `src/io.cu`, `src/io.h` | wczytywanie i zapis plików, wykrywanie złych linii |
| `src/board.h` | spakowana plansza: 4 bity na pole, 41 B, `getCell` / `setCell` |
| `src/cpu_solver.cu`, `.h` | wersja CPU: przeszukiwanie z nawrotami (rekurencyjne) |
| `src/gpu_solver.cu`, `.h` | wersja GPU: rundy BFS (`countKernel` → `thrust::exclusive_scan` → `expandKernel`), potem `dfsChildrenKernel` |

## Parametry GPU

- `MEM_FRACTION` (`gpu_solver.cu`, domyślnie 0.01): część wolnej pamięci GPU, jaką może zająć front BFS. Gdy kolejna runda przekroczyłaby ten limit, BFS kończy się, a pozostałe plansze rozwiązuje DFS (jeden wątek na planszę).
- `MAX_ROUNDS` (81): górny limit liczby rund BFS.
- rozmiar bloku: 128 wątków.

## Pomiary (Tesla T4, gpunode3)

Wszystkie wyniki GPU zgodne z CPU (`diff` bez różnic).

| count | CPU [ms] | GPU: H2D [ms] | BFS [ms] | rundy | DFS [ms] | D2H [ms] | GPU razem [ms] | przyspieszenie |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 000 | ? | ? | ? | ? | ? | ? | ? | ? |
| 10 000 | ? | ? | ? | ? | ? | ? | ? | ? |
| 33 359 | 139 377.9 | 1.40 | 129.0 | 16 | 503.4 | 0.67 | 634.5 | ~220× |

### Dobór `MEM_FRACTION` (30 000 plansz)

| MEM_FRACTION | limit plansz | rundy BFS | BFS [ms] | DFS [ms] | razem [ms] |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 760 872 | 11 | 62.6 | 885.9 | 949 |
| 0.01 | 1 521 745 | 17 | 158.9 | 421.8 | 581 |
| 0.02 | 3 043 491 | 62 | 592.2 | 0 | 592 |

Za mały limit: BFS kończy się wcześnie i DFS dostaje plansze z wieloma pustymi polami. Za duży: BFS rozwiązuje wszystko sam (62 rundy). Najkrótszy łączny czas daje 0.01.

### Wpływ kolejnych zmian (30 000 plansz, MEM_FRACTION 0.01)

| wersja | razem [ms] |
| --- | --- |
| sam DFS, jeden wątek na planszę wejściową (wersja początkowa) | ~32 000 (cały plik) |
| BFS + DFS, DFS bez wczesnego wyjścia | 763 |
| BFS + DFS, DFS kończy pracę, gdy inna gałąź rozwiązała planszę | 581 |
