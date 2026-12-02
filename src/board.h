#pragma once
#include <cstdint>

// Plansza spakowana: 81 pól × 4 bity = 41 bajtów.
// Pole pos leży w bajcie pos/2: parzyste pos w młodszych 4 bitach, nieparzyste w starszych.
const int CELLS = 81;
const int BOARD_BYTES = 41;

// Odczyt cyfry (0-9) z pola pos
__host__ __device__ inline int getCell(const uint8_t* b, int pos) {
    uint8_t v = b[pos >> 1]; // bajt z polem pos (pos >> 1 == pos / 2)
    return (pos & 1) ? (v >> 4) : (v & 0x0F); // nieparzyste: starsze 4 bity, parzyste: młodsze
}

// Zapis cyfry d (0-9) do pola pos, bez ruszania sąsiedniego pola w tym bajcie
__host__ __device__ inline void setCell(uint8_t* b, int pos, int d) {
    uint8_t& v = b[pos >> 1]; // referencja do bajtu z polem pos
    if (pos & 1) v = (v & 0x0F) | (d << 4); // nieparzyste: zostaw młodsze 4 bity, wpisz d w starsze
    else v = (v & 0xF0) | d; // parzyste: zostaw starsze 4 bity, wpisz d w młodsze
}