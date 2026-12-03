#pragma once
#include <cstdint>
#include "board.h"

// numer kwadratu 3x3, w którym leży pole z wiersza r i kolumny c
__device__ inline int boxOfD(int r, int c) { return (r / 3) * 3 + c / 3; }

// rozpakowuje planszę b z bufora SoA s (m plansz) do bd[81]
// bajt j planszy b leży pod s[j*m + b] -> wątki warpa czytają sąsiednie bajty (coalesced)
__device__ inline void unpackSoA(const uint8_t* s, int m, int b, uint8_t* bd) {
    for (int j = 0; j < BOARD_BYTES; j++) {
        uint8_t v = s[(size_t)j * m + b];
        bd[2 * j] = v & 0x0F; // parzyste pole -> młodsze 4 bity
        if (2 * j + 1 < CELLS) bd[2 * j + 1] = v >> 4; // nieparzyste -> starsze
    }
}

// pakuje bd[81] z powrotem do bufora SoA s jako planszę b (2 pola w bajcie)
__device__ inline void packSoA(uint8_t* s, int m, int b, const uint8_t* bd) {
    for (int j = 0; j < BOARD_BYTES; j++) {
        uint8_t hi = (2 * j + 1 < CELLS) ? bd[2 * j + 1] : 0;
        s[(size_t)j * m + b] = bd[2 * j] | (hi << 4);
    }
}

// Runda BFS, krok 1 -> propagacja + wybór pola z najmniejszą liczbą kandydatów
// counts = ile dzieci (0 = sprzeczność albo rozwiązana), cell = wybrane pole
__global__ void countKernel(uint8_t* boards, const int* origin, int n,
                            int* counts, int* cell, uint8_t* out, int* status, int nIn);

// Runda BFS, krok 3 -> rodzic zapisuje counts dzieci do out od miejsca offsets
__global__ void expandKernel(const uint8_t* in, const int* inOrigin, int n,
                             const int* counts, const int* cell, const int* offsets,
                             uint8_t* out, int* outOrigin, int total);

// DFS po BFS (wątek na planszę frontu): przeszukanie z nawrotami, rozwiązanie -> boards
__global__ void dfsChildrenKernel(const uint8_t* kids, const int* origin, int m,
                                  uint8_t* boards, int* status, int nIn);