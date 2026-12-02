#include "cpu_solver.h"
#include "board.h"

// Stan przeszukiwania jednej planszy
// Maski: bit d = 1 -> cyfra d jest już w danym wierszu / kolumnie / kwadracie 3x3
struct State {
    uint8_t* board; // rozpakowana plansza, 1 bajt na pole
    uint16_t rows[9], cols[9], boxes[9];
};

// Zwraca numer kwadratu 3x3, w którym leży pole z wiersza r i kolumny c
static inline int boxOf(int r, int c) { return (r / 3) * 3 + c / 3; }

// Ustawia maski na podstawie wypełnionych pól.
// Zwraca false, jeśli jakaś cyfra się powtarza -> plansza niepoprawna
static bool initMasks(State& s) {
    for (int i = 0; i < 9; i++) {
        s.rows[i] = 0;
        s.cols[i] = 0;
        s.boxes[i] = 0;
    }
    for (int pos = 0; pos < CELLS; pos++) {
        int d = s.board[pos];
        if (d == 0) continue;
        int r = pos / 9;
        int c = pos % 9;
        int b = boxOf(r, c);
        uint16_t bit = 1u << d;
        if ((s.rows[r] & bit) || (s.cols[c] & bit) || (s.boxes[b] & bit))
            return false; // duplikat -> plansza niepoprawna
        s.rows[r] |= bit;
        s.cols[c] |= bit;
        s.boxes[b] |= bit;
    }
    return true;
}

// rekurencyjny backtracking - wypełnia po kolei od pos do 80
// maksymalnie 82 wywołania
static bool solve(State& s, int pos) {
    if (pos == CELLS) return true; // wszystkie pola wypełnione
    if (s.board[pos] != 0) return solve(s, pos + 1);

    int r = pos / 9;
    int c = pos % 9;
    int b = boxOf(r, c);
    // cyfry wolne jednocześnie w wierszu, kolumnie i kwadracie
    uint16_t cand = ~(s.rows[r] | s.cols[c] | s.boxes[b]) & 0x3FE;

    for (int d = 1; d <= 9; d++) {
        uint16_t bit = 1u << d;
        if (!(cand & bit)) continue;
        s.board[pos] = d;
        s.rows[r] |= bit;
        s.cols[c] |= bit;
        s.boxes[b] |= bit;
        if (solve(s, pos + 1)) return true;
        // d na pos prowadzi do sprzeczności -> cofamy
        s.board[pos] = 0;
        s.rows[r] &= ~bit;
        s.cols[c] &= ~bit;
        s.boxes[b] &= ~bit;
    }
    return false;
}

bool solveCPU(uint8_t* packed) {
    uint8_t cells[CELLS];
    for (int i = 0; i < CELLS; i++) cells[i] = getCell(packed, i); // rozpakowanie

    State s;
    s.board = cells;
    // powtórzona cyfra albo brak rozwiązania
    if (!initMasks(s) || !solve(s, 0)) return false;

    for (int i = 0; i < CELLS; i++) setCell(packed, i, cells[i]); // spakowanie
    return true;
}
