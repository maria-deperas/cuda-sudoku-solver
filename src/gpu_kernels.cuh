#pragma once
#include <cstdint>
#include "board.h"

// Numer kwadratu 3x3, w którym leży pole z wiersza r i kolumny c.
__device__ inline int boxOfD(int r, int c) { return (r / 3) * 3 + c / 3; }

// SoA: bajt j planszy b leży pod s[j * m + b], m = liczba plansz w buforze.
// Sąsiednie wątki (b, b+1, ...) czytają sąsiednie bajty -> odczyt coalesced.
__device__ inline void unpackSoA(const uint8_t* s, int m, int b, uint8_t* bd) {
    for (int j = 0; j < BOARD_BYTES; j++) {
        uint8_t v = s[(size_t)j * m + b];
        bd[2 * j] = v & 0x0F;                          // parzyste pole: młodsze 4 bity
        if (2 * j + 1 < CELLS) bd[2 * j + 1] = v >> 4; // nieparzyste: starsze (pola 81 nie ma)
    }
}

// Pakuje rozpakowaną planszę bd (81 B) do bufora SoA s jako planszę b (stride m).
__device__ inline void packSoA(uint8_t* s, int m, int b, const uint8_t* bd) {
    for (int j = 0; j < BOARD_BYTES; j++) {
        uint8_t hi = (2 * j + 1 < CELLS) ? bd[2 * j + 1] : 0;
        s[(size_t)j * m + b] = bd[2 * j] | (hi << 4);
    }
}

// Runda BFS, krok 1: dla każdej planszy pole z najmniejszą liczbą kandydatów (MRV).
__global__ void countKernel(const uint8_t* boards, const int* origin, int n,
                            int* counts, int* cell, uint8_t* out, int* status, int nIn);

// Runda BFS, krok 3: zapis dzieci pod offsetami z sumy prefiksowej.
__global__ void expandKernel(const uint8_t* in, const int* inOrigin, int n,
                             const int* counts, const int* cell, const int* offsets,
                             uint8_t* out, int* outOrigin, int total);

// DFS (jeden wątek na planszę) na planszach z ostatniej rundy BFS.
__global__ void dfsChildrenKernel(const uint8_t* kids, const int* origin, int m,
                                  uint8_t* boards, int* status, int nIn);