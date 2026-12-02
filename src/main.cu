#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include "io.h"
#include "cpu_solver.h"
#include "gpu_solver.h"

static void usage() {
    printf("Uzycie: sudoku <method> <count> <input_file> <output_file>\n"
           "  method: cpu | gpu\n  count : liczba plansz (> 0)\n");
}

using Clock = std::chrono::high_resolution_clock;

// czas między dwoma punktami w ms
static double msBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// jeden wiersz tabelki czasów
static void timeRow(const char* name, double ms) { printf("%-22s %10.2f\n", name, ms); }

int main(int argc, char** argv) {
    if (argc != 5) { usage(); return 1; }

    const char* method = argv[1];
    if (strcmp(method, "cpu") != 0 && strcmp(method, "gpu") != 0) { usage(); return 1; }

    char* end;
    long count = strtol(argv[2], &end, 10);
    if (*end != '\0' || count <= 0 || count > 10000000) {
        fprintf(stderr, "Niepoprawne count: %s\n", argv[2]); usage(); return 1;
    }

    printf("Metoda: %s, plansze: %ld, plik: %s\n\n", method, count, argv[3]);

    // wczytywanie
    auto t0 = Clock::now();
    std::vector<uint8_t> boards((size_t)count * BOARD_BYTES);   // spakowane plansze, 41 B kazda
    std::vector<int> bad(count, 0); // 1 -> zła linia w pliku
    if (!readBoards(argv[3], (int)count, boards.data(), bad.data())) return 1;
    auto t1 = Clock::now();

    // rozwiązywanie
    int solved = 0, failed = 0;
    double cpuMs = 0;
    GpuTimes t = {};
    if (strcmp(method, "cpu") == 0) { // CPU
        auto c0 = Clock::now();
        for (long i = 0; i < count; i++) {
            uint8_t* b = boards.data() + i * BOARD_BYTES;
            if (bad[i]) { failed++; continue; }
            if (solveCPU(b)) solved++;
            else {
                failed++;
                printf("Plansza %ld: niepoprawna albo bez rozwiazania\n", i + 1);
                memset(b, 0, BOARD_BYTES); // 81 zer
            }
        }
        cpuMs = msBetween(c0, Clock::now());
    } else { // GPU
        // status: 0 = nierozwiązana / bez rozwiązania, 1 = rozwiązana, 2 = niepoprawna
        std::vector<int> status(count);
        for (long i = 0; i < count; i++) status[i] = bad[i] ? 2 : 0;

        solveGPUBfs(boards.data(), status.data(), (int)count, &t);

        for (long i = 0; i < count; i++) {
            if (status[i] == 1) { solved++; continue; }
            failed++;
            if (status[i] == 0) printf("Plansza %ld: brak rozwiazania\n", i + 1);
            else if (!bad[i]) printf("Plansza %ld: niepoprawna (powtorzona cyfra)\n", i + 1);
            memset(boards.data() + i * BOARD_BYTES, 0, BOARD_BYTES); // 81 zer
        }
    }

    // zapis
    auto t2 = Clock::now();
    if (!writeBoards(argv[4], (int)count, boards.data())) return 1;
    auto t3 = Clock::now();

    // podsumowanie
    printf("\n--- Wynik ---\n");
    printf("Rozwiazane: %d, nierozwiazane/niepoprawne: %d\n", solved, failed);
    if (strcmp(method, "gpu") == 0) printf("Rundy BFS: %d\n", t.rounds);
    printf("Wynik zapisany do %s\n", argv[4]);

    printf("\n--- Czasy [ms] ---\n");
    timeRow("Wczytywanie", msBetween(t0, t1));
    if (strcmp(method, "cpu") == 0) {
        timeRow("Rozwiazywanie (CPU)", cpuMs);
    } else {
        timeRow("Przygotowanie (CPU)", t.prep);
        timeRow("Kopiowanie na GPU", t.h2d);
        timeRow("BFS", t.bfs);
        timeRow("DFS", t.dfs);
        timeRow("Kopiowanie z GPU", t.d2h);
        timeRow("Razem GPU", t.prep + t.h2d + t.bfs + t.dfs + t.d2h);
    }
    timeRow("Zapis", msBetween(t2, t3));
    return 0;
}