#pragma once
#include <cstdint>

// Rozwiązuje n spakowanych plansz (n * BOARD_BYTES bajtów) na GPU, w miejscu.
// status[i]: 1 = rozwiązana, 0 = brak rozwiązania, 2 = niepoprawna (duplikat)
// Zwraca czas kernela w ms.
float solveGPU(uint8_t* boards, int* status, int n);