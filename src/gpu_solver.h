#pragma once
#include <cstdint>

// Czasy etapów GPU w ms
struct GpuTimes {
    float h2d;  // kopiowanie na GPU
    float bfs;  // rundy BFS
    float dfs;  // DFS na planszach z ostatniej rundy
    float d2h;  // kopiowanie z GPU
    float prep; // CPU: sprawdzenie duplikatów + konwersja AoS <-> SoA
    int rounds; // liczba wykonanych rund BFS
};

// Rozwiązuje n spakowanych plansz: BFS + DFS na GPU.
// status[i]: 1 = rozwiązana, 0 = brak rozwiązania, 2 = niepoprawna.
void solveGPU(uint8_t* h_boards, int* h_status, int n, GpuTimes* t);