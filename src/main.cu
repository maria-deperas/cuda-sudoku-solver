#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include "io.h"
#include "cpu_solver.h"
#include "gpu_solver.h"

static void usage() {
    printf("Uzycie: sudoku method count input_file output_file\n"
           "  method: cpu | gpu\n  count : liczba plansz (> 0)\n");
}

int main(int argc, char** argv) {
    if (argc != 5) { usage(); return 1; }

    const char* method = argv[1];
    if (strcmp(method, "cpu") != 0 && strcmp(method, "gpu") != 0) { usage(); return 1; }

    char* end;
    long count = strtol(argv[2], &end, 10);
    if (*end != '\0' || count <= 0 || count > 10000000) {
        fprintf(stderr, "Niepoprawne count: %s\n", argv[2]); usage(); return 1;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<uint8_t> boards((size_t)count * BOARD_BYTES);
    std::vector<int> bad(count, 0);                   // 1 = zła linia w pliku
    if (!readBoards(argv[3], (int)count, boards.data(), bad.data())) return 1;
    printf("Wczytano %ld plansz z %s\n", count, argv[3]);
    auto t1 = std::chrono::high_resolution_clock::now();
    printf("Wczytywanie: %.2f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());

    if (strcmp(method, "cpu") == 0) {
        int solved = 0, failed = 0;
        auto c0 = std::chrono::high_resolution_clock::now();
        for (long i = 0; i < count; i++) {
            uint8_t* b = boards.data() + i * BOARD_BYTES;
            if (bad[i]) { failed++; continue; }       // zła linia -> plansza już wyzerowana
            if (solveCPU(b)) solved++;
            else {
                failed++;
                printf("Plansza %ld: niepoprawna albo bez rozwiazania\n", i + 1);
                memset(b, 0, BOARD_BYTES);            // zła plansza -> 81 zer
            }
        }
        auto c1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
        printf("CPU: rozwiazano %d, nierozwiazywalne/niepoprawne %d, czas %.2f ms\n",
            solved, failed, ms);
    } else { // gpu
        std::vector<int> status(count);
        for (long i = 0; i < count; i++) status[i] = bad[i] ? 2 : 0;   // złe linie od razu jako niepoprawne
        GpuTimes t;
        solveGPUBfs(boards.data(), status.data(), (int)count, &t);

        int solved = 0, noSol = 0, invalid = 0;
        for (long i = 0; i < count; i++) {
            if (status[i] == 1) solved++;
            else {
                if (status[i] == 2) {
                    invalid++;
                    if (!bad[i]) printf("Plansza %ld: niepoprawna (powtorzona cyfra)\n", i + 1);
                } else {
                    noSol++;
                    printf("Plansza %ld: brak rozwiazania\n", i + 1);
                }
                memset(boards.data() + i * BOARD_BYTES, 0, BOARD_BYTES); // 81 zer
            }
        }
        printf("GPU: rozwiazano %d, bez rozwiazania %d, niepoprawne %d\n",
            solved, noSol, invalid);
        printf("  przygotowanie na CPU %.2f ms, kopiowanie na GPU %.2f ms, BFS %.2f ms, DFS %.2f ms, kopiowanie z GPU %.2f ms\n",
            t.prep, t.h2d, t.bfs, t.dfs, t.d2h);
    }
    auto t2 = std::chrono::high_resolution_clock::now();
    if (!writeBoards(argv[4], (int)count, boards.data())) return 1;
    auto t3 = std::chrono::high_resolution_clock::now();
    printf("Zapisano wyniki do %s\n", argv[4]);
    printf("Zapis: %.2f ms\n", std::chrono::duration<double, std::milli>(t3 - t2).count());
    return 0;
}