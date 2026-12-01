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

    std::vector<uint8_t> boards((size_t)count * BOARD_BYTES);
    if (!readBoards(argv[3], (int)count, boards.data())) return 1;
    printf("Wczytano %ld plansz z %s\n", count, argv[3]);

    if (strcmp(method, "cpu") == 0) {
        int solved = 0, failed = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (long i = 0; i < count; i++) {
            if (solveCPU(boards.data() + i * BOARD_BYTES)) solved++;
            else failed++;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: rozwiazano %d, nierozwiazywalne/niepoprawne %d, czas %.2f ms\n",
            solved, failed, ms);
    } else {   // gpu
        std::vector<int> status(count);
        float ms = solveGPU(boards.data(), status.data(), (int)count);

        int solved = 0, noSol = 0, invalid = 0;
        for (long i = 0; i < count; i++) {
            if (status[i] == 1) solved++;
            else if (status[i] == 2) invalid++;
            else noSol++;
        }
        printf("GPU: rozwiazano %d, bez rozwiazania %d, niepoprawne %d, kernel %.2f ms\n",
            solved, noSol, invalid, ms);
    }

    if (!writeBoards(argv[4], (int)count, boards.data())) return 1;
    printf("Zapisano wyniki do %s\n", argv[4]);
    return 0;
}