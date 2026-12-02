#include "gpu_kernels.cuh"

// DFS na planszy-dziecku (spakowanej, SoA). Pierwsze dziecko, które znajdzie rozwiązanie,
// zapisuje je do spakowanej planszy wejściowej origin[k].
__global__ void dfsChildrenKernel(const uint8_t* kids, const int* origin, int m,
                                  uint8_t* boards, int* status, int nIn) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    int o = origin[k];
    if (status[o] != 0) return; // rozwiązana albo niepoprawna

    uint8_t board[CELLS];
    unpackSoA(kids, m, k, board);

    uint16_t rows[9] = {0};
    uint16_t cols[9] = {0};
    uint16_t boxes[9] = {0};
    uint8_t empties[CELLS];
    int nEmpty = 0;

    for (int pos = 0; pos < CELLS; pos++) {
        int d = board[pos];
        if (d == 0) { 
            empties[nEmpty++] = pos; 
            continue; 
        }
        int r = pos / 9;
        int c = pos % 9;
        int b = boxOfD(r, c);
        uint16_t bit = 1u << d;
        if ((rows[r] & bit) || (cols[c] & bit) || (boxes[b] & bit)){
            return;
        }
        rows[r] |= bit;
        cols[c] |= bit;
        boxes[b] |= bit;
    }

    // iteracyjny DFS: depth = które puste pole wypełniamy,
    //    board[pos] = ostatnio próbowana cyfra (0 = żadna)
    int depth = 0;
    unsigned int iter = 0;
    
    while (depth >= 0 && depth < nEmpty) {
        // co 256 kroków: czy inne dziecko już rozwiązało tę planszę?
        if ((++iter & 255) == 0 && *(volatile int*)&status[o] != 0) return;

        int pos = empties[depth];
        // ... reszta bez zmian
        int r = pos / 9;
        int c = pos % 9;
        int b = boxOfD(r, c);
        int old = board[pos];

        if (old != 0) {
            rows[r]  &= ~(1u << old);
            cols[c]  &= ~(1u << old);
            boxes[b] &= ~(1u << old);
        }

        uint16_t cand = ~(rows[r] | cols[c] | boxes[b]) & 0x3FE;
        int next = 0;
        for (int d = old + 1; d <= 9; d++) {
            if (cand & (1u << d)) {   // cyfra d jest wolna
                next = d;
                break; // bierzemy pierwszą wolną i kończymy szukanie
            }
        }

        if (next) {
            board[pos] = next; 
            rows[r] |= (1u << next);
            cols[c] |= (1u << next);
            boxes[b] |= (1u << next);
            depth++;
        } else {
            board[pos] = 0; 
            depth--;
        }
    }

    if (depth == nEmpty) {                          // zapis tylko przez pierwsze dziecko
        if (atomicCAS(&status[o], 0, 1) == 0) packSoA(boards, nIn, o, board);
    }
}

// Dla planszy b (41 B, spakowanej, SoA) znajduje puste pole z najmniejszą liczbą kandydatów.
// counts[b] = liczba kandydatów (0 = ślepa uliczka; plansza pełna -> counts=1, cell=-1), cell[b] = to pole.
__global__ void countKernel(uint8_t* boards, const int* origin, int n,
                            int* counts, int* cell, uint8_t* out, int* status, int nIn) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    int o = origin[b];
    if (status[o] != 0) { counts[b] = 0; return; }   // już rozwiązana / niepoprawna -> odpada
    uint8_t bd[CELLS];
    unpackSoA(boards, n, b, bd);

    uint16_t rows[9] = {0}, cols[9] = {0}, boxes[9] = {0};
    for (int pos = 0; pos < CELLS; pos++) {
        int d = bd[pos];
        if (d == 0) continue; // puste pole pomijamy
        int r = pos / 9, c = pos % 9, b3 = boxOfD(r, c);
        rows[r] |= 1u << d;
        cols[c] |= 1u << d;
        boxes[b3] |= 1u << d;
    }

    // Propagacja: wpisuj pola z jednym kandydatem, dopóki plansza się zmienia.
    bool changed = true;
    while (changed) {
        changed = false;
        for (int pos = 0; pos < CELLS; pos++) {
            if (bd[pos] != 0) continue;
            int r = pos / 9, c = pos % 9, b3 = boxOfD(r, c);
            unsigned cand = ~(rows[r] | cols[c] | boxes[b3]) & 0x3FE;
            if (cand == 0) { counts[b] = 0; return; }     // sprzeczność -> ślepa uliczka
            if ((cand & (cand - 1)) == 0) {                // dokładnie jeden bit = jeden kandydat
                bd[pos] = __ffs(cand) - 1;                 // numer tego bitu = cyfra
                rows[r] |= cand; cols[c] |= cand; boxes[b3] |= cand;
                changed = true;
            }
        }
    }
    packSoA(boards, n, b, bd);                             // uzupełniona plansza wraca do frontu

    int best = 10, bestCell = -1;
    for (int pos = 0; pos < CELLS; pos++) {
        if (bd[pos] == 0) {
            int r = pos / 9, c = pos % 9, b3 = boxOfD(r, c);
            int cand = ~(rows[r] | cols[c] | boxes[b3]) & 0x3FE;
            int ile = 0;
            for (int d = 1; d <= 9; d++)
                if (cand & (1u << d)) ile++;
            if (ile < best) { 
                best = ile; 
                bestCell = pos;
            }
        }
    }
    if (bestCell == -1) {                              // pełna -> rozwiązanie, odpada z frontu
        if (atomicCAS(&status[o], 0, 1) == 0) packSoA(out, nIn, o, bd);
        counts[b] = 0;
        cell[b] = -1;
    } else {
        counts[b] = best;
        cell[b] = bestCell;
    }
}

// Tworzy dzieci planszy b: kopie z wpisaną kolejną wolną cyfrą w polu cell[b].
// Dzieci trafiają na pozycje offsets[b], offsets[b]+1, ... w out; outOrigin = origin rodzica.
__global__ void expandKernel(const uint8_t* in, const int* inOrigin, int n,
                             const int* counts, const int* cell, const int* offsets,
                             uint8_t* out, int* outOrigin, int total) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n || counts[b] == 0) return;
    int pos = cell[b];
    int k = offsets[b];

    uint8_t bd[CELLS];
    unpackSoA(in, n, b, bd);

    int r = pos / 9, c = pos % 9;
    int r0 = (r / 3) * 3, c0 = (c / 3) * 3;         // lewy górny róg kwadratu
    uint16_t used = 0;

    for (int i = 0; i < 9; i++) {
        used |= 1u << bd[r * 9 + i];                          // i-te pole w wierszu
        used |= 1u << bd[i * 9 + c];                          // i-te pole w kolumnie
        used |= 1u << bd[(r0 + i / 3) * 9 + (c0 + i % 3)];   // i-te pole w kwadracie
    }

    uint16_t cand = ~used & 0x3FE;
    for (int d = 1; d <= 9; d++) {
        if (cand & (1u << d)) {
            bd[pos] = d;                               // dziecko = rodzic + cyfra d w polu pos
            packSoA(out, total, k, bd);
            outOrigin[k] = inOrigin[b];
            k++;
        }
    }
}
