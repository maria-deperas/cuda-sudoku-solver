#include "cpu_solver.h"

namespace {

// Stan przeszukiwania jednej planszy
struct State {
    uint8_t*  board;
    uint16_t  rows[9], cols[9], boxes[9];
};

// Zwraca numer kwadratu 3x3, w którym leży pole z wiersza r i kolumny c
inline int boxOf(int r, int c) { return (r / 3) * 3 + c / 3; }

// Ustawia maski na podstawie wypełnionych pól.
// Zwraca false, jeśli jakaś cyfra się powtarza (plansza niepoprawna).
bool initMasks(State& s) {
    for (int i = 0; i < 9; i++) {
        s.rows[i] = 0;
        s.cols[i] = 0;
        s.boxes[i] = 0;
    }
    for (int pos = 0; pos < 81; pos++) {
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

bool solve(State& s, int pos) {
    if (pos == 81) return true; // wszystkie pola wypełnione
    if (s.board[pos] != 0) return solve(s, pos + 1);

    int r = pos / 9;
    int c = pos % 9;
    int b = boxOf(r, c);
    uint16_t free = ~(s.rows[r] | s.cols[c] | s.boxes[b]) & 0x3FE;

    for (int d = 1; d <= 9; d++) {
        uint16_t bit = 1u << d;
        if (!(free & bit)) continue;
        s.board[pos] = d;
        s.rows[r] |= bit;
        s.cols[c] |= bit;
        s.boxes[b] |= bit;
        if (solve(s, pos + 1)) return true;
        s.board[pos] = 0;
        s.rows[r] &= ~bit;
        s.cols[c] &= ~bit;
        s.boxes[b] &= ~bit;
    }
    return false;
}

} // namespace

bool solveCPU(uint8_t* board) {
    State s;
    s.board = board;
    if (!initMasks(s)) return false;
    return solve(s, 0);
}