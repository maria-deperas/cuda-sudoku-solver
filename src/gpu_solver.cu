#include "gpu_solver.h"
#include "board.h"
#include <cstdio>
#include <cstdlib>

static uint8_t* d_boards = nullptr;
static int* d_status = nullptr;

// Zwalnia pamięć GPU (bezpieczne, nawet jeśli nic nie zaalokowano).
static void freeGPU() {
    cudaFree(d_boards); 
    d_boards = nullptr;
    cudaFree(d_status); 
    d_status = nullptr;
}

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA blad %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    freeGPU(); exit(EXIT_FAILURE); } } while (0)

// zwraca numer kwadratu 3x3, w którym leży pole z wiersza r i kolumny c
__device__ int boxOfD(int r, int c) { return (r / 3) * 3 + c / 3; }

__global__ void solveKernel(uint8_t* boards, int* status, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t* packed = boards + (size_t)i * BOARD_BYTES;

    uint8_t board[CELLS];
    for (int p = 0; p < CELLS; p++) board[p] = getCell(packed, p);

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
            status[i] = 2; // duplikat -> plansza niepoprawna
            return;
        }
        rows[r] |= bit;
        cols[c] |= bit;
        boxes[b] |= bit;
    }

    // iteracyjny DFS: depth = które puste pole wypełniamy,
    //    board[pos] = ostatnio próbowana cyfra (0 = żadna)
    int depth = 0;
    while (depth >= 0 && depth < nEmpty) {
        int pos = empties[depth];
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

    if (depth == nEmpty) {
        for (int p = 0; p < CELLS; p++) setCell(packed, p, board[p]);
        status[i] = 1;
    } else {
        status[i] = 0;
    }
}

void solveGPU(uint8_t* h_boards, int* h_status, int n, GpuTimes* t) {
    size_t bytes = (size_t)n * BOARD_BYTES;
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaMalloc(&d_boards, bytes));
    CUDA_CHECK(cudaMalloc(&d_status, n * sizeof(int)));

    // 1. host -> GPU
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_boards, h_boards, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->h2d, start, stop));

    // 2. kernel
    CUDA_CHECK(cudaEventRecord(start));
    solveKernel<<<blocks, threads>>>(d_boards, d_status, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->kernel, start, stop));

    // 3. GPU -> host
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(h_boards, d_boards, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status, d_status, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->d2h, start, stop));

    freeGPU();
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}