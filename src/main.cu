#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "io.h"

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

    std::vector<uint8_t> boards((size_t)count * CELLS);
    if (!readBoards(argv[3], (int)count, boards.data())) return 1;
    printf("Wczytano %ld plansz z %s\n", count, argv[3]);

    // tutaj solver CPU / GPU

    printf("Metoda: %s (solver jeszcze nie zaimplementowany)\n", method);

    if (!writeBoards(argv[4], (int)count, boards.data())) return 1;
    printf("Zapisano wyniki do %s\n", argv[4]);
    return 0;
}