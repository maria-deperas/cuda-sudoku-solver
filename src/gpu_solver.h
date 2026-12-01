#pragma once
#include <cstdint>

struct GpuTimes { float h2d, kernel, d2h; };
void solveGPU(uint8_t* boards, int* status, int n, GpuTimes* t);
void solveGPUBfs(uint8_t* h_boards, int* h_status, int n, GpuTimes* t);