#include "io.h"
#include <cstdio>
#include <cstring>

bool readBoards(const char* path, int count, uint8_t* boards, int* bad) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Nie mozna otworzyc pliku: %s\n", path); return false; }

    memset(boards, 0, (size_t)count * BOARD_BYTES);

    char line[1024];
    for (int b = 0; b < count; b++) {
        bad[b] = 0;
        // plik ma mniej plansz niż count
        if (!fgets(line, sizeof line, f)) {
            fprintf(stderr, "Plik zawiera tylko %d plansz, a count = %d\n", b, count);
            fclose(f); return false;
        }
        // linia jest dłuższa niż bufor -> pomijamy resztę, oznaczamy jako niepoprawną, idziemy do następnej
        if (!strchr(line, '\n') && !feof(f)) {
            int ch;
            while ((ch = fgetc(f)) != '\n' && ch != EOF) {}
            line[0] = '\0'; // pusty napis -> długość 0 != 81 -> niepoprawna plansza
        }
        line[strcspn(line, "\r\n")] = '\0'; // ucinanie końca linii

        uint8_t* board = boards + (size_t)b * BOARD_BYTES; // poczatek planszy b

        // niepoprawna plansza
        if ((int)strlen(line) != CELLS) {
            printf("Plansza %d: niepoprawna (oczekiwano 81 cyfr)\n", b + 1);
            bad[b] = 1;
            continue;
        }

        // niepoprawna wartość w planszy
        for (int i = 0; i < CELLS; i++) {
            if (line[i] < '0' || line[i] > '9') {
                printf("Plansza %d: niepoprawna (znak '%c')\n", b + 1, line[i]);
                bad[b] = 1;
                memset(board, 0, BOARD_BYTES);
                break;
            }
            setCell(board, i, line[i] - '0');
        }
    }
    fclose(f);
    return true;
}

bool writeBoards(const char* path, int count, const uint8_t* boards) {
    // tryb binarny
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Nie mozna utworzyc pliku: %s\n", path); return false; }

    char line[CELLS + 2];
    for (int b = 0; b < count; b++) {
        const uint8_t* board = boards + (size_t)b * BOARD_BYTES;
        // cyfra -> znak
        for (int i = 0; i < CELLS; i++) {
            line[i] = (char)('0' + getCell(board, i));
        }
        // koniec linii jak w danych wejściowych
        line[CELLS] = '\r'; 
        line[CELLS + 1] = '\n';
        if (fwrite(line, 1, sizeof line, f) != sizeof line) {
            fprintf(stderr, "Blad zapisu do pliku: %s\n", path);
            fclose(f); 
            return false;
        }
    }
    if (fclose(f) != 0) {
        fprintf(stderr, "Blad zapisu do pliku: %s\n", path);
        return false;
    }
    return true;
}