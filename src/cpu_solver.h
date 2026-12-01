#pragma once
#include <cstdint>

// Rozwiązuje jedną planszę (81 cyfr, 0 = puste) w miejscu.
// Zwraca false, jeśli plansza jest niepoprawna lub nie ma rozwiązania.
bool solveCPU(uint8_t* board);