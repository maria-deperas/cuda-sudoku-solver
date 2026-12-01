#pragma once
#include <cstdint>

// Rozwiązuje jedną spakowaną planszę (BOARD_BYTES bajtów) w miejscu.
// Zwraca false, jeśli plansza jest niepoprawna lub nie ma rozwiązania.
bool solveCPU(uint8_t* board);