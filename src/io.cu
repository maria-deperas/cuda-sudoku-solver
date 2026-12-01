#include "io.h"
#include <cstdio>
#include <cstring>

bool readBoards(const char* path, int count, uint8_t* boards) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Nie mozna otworzyc pliku: %s\n", path); return false; }

    memset(boards, 0, (size_t)count * BOARD_BYTES);

    char line[256];
    for (int b = 0; b < count; b++) {
        if (!fgets(line, sizeof line, f)) {
            fprintf(stderr, "Plik zawiera tylko %d plansz, a count = %d\n", b, count);
            fclose(f); return false;
        }
        line[strcspn(line, "\r\n")] = '\0';
        if (strlen(line) != CELLS) {
            fprintf(stderr, "Linia %d: oczekiwano 81 znakow\n", b + 1);
            fclose(f); return false;
        }
        uint8_t* board = boards + (size_t)b * BOARD_BYTES; // poczatek planszy b
        for (int i = 0; i < CELLS; i++) {
            if (line[i] < '0' || line[i] > '9') {
                fprintf(stderr, "Linia %d: niedozwolony znak '%c'\n", b + 1, line[i]);
                fclose(f); return false;
            }
            setCell(board, i, line[i] - '0');
        }
    }
    fclose(f);
    return true;
}

bool writeBoards(const char* path, int count, const uint8_t* boards) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Nie mozna utworzyc pliku: %s\n", path); return false; }
    char line[CELLS + 2];
    for (int b = 0; b < count; b++) {
        const uint8_t* board = boards + (size_t)b * BOARD_BYTES;
        for (int i = 0; i < CELLS; i++) line[i] = (char)('0' + getCell(board, i));
        line[CELLS] = '\r'; line[CELLS + 1] = '\n';
        fwrite(line, 1, sizeof line, f);
    }
    fclose(f);
    return true;
}