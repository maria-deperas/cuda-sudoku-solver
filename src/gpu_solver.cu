#include "gpu_solver.h"
#include "board.h"
#include "gpu_kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <exception>
#include <chrono>

static uint8_t* d_boards = nullptr;
static int* d_status = nullptr;

// Bufory BFS jako static, żeby freeGPU() mogło je zwolnić przy błędzie.
static uint8_t* d_cur = nullptr;
static uint8_t* d_next = nullptr;
static int* d_org = nullptr;
static int* d_nextOrg = nullptr;
static int* d_counts = nullptr;
static int* d_cell = nullptr;
static int* d_off = nullptr;

// Zdarzenia do pomiaru czasu, też static, żeby freeGPU() mogło je zniszczyć przy błędzie.
static cudaEvent_t start = nullptr, mid = nullptr, stop = nullptr;

// Niszczy zdarzenie i zeruje uchwyt, żeby nie zniszczyć go drugi raz.
static void safeDestroy(cudaEvent_t& e) {
    if (e) cudaEventDestroy(e);
    e = nullptr;
}

#define MEM_FRACTION 0.01     // ile wolnej pamięci GPU może zająć BFS
#define MAX_ROUNDS 81      // bezpiecznik: więcej rund niż pól nie ma sensu

// Czas w ms między dwoma punktami pomiaru na CPU.
static float msSince(std::chrono::high_resolution_clock::time_point a) {
    return std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - a).count();
}

// Zwalnia pamięć GPU i zeruje wskaźnik, żeby nie zwolnić go drugi raz.
template <typename T>
static void safeFree(T*& p) {
    cudaFree(p);      // cudaFree(nullptr) jest dozwolone i nic nie robi
    p = nullptr;
}

void freeGPU() {
    safeFree(d_boards); 
    safeFree(d_status);
    safeFree(d_cur); 
    safeFree(d_next);
    safeFree(d_org); 
    safeFree(d_nextOrg);
    safeFree(d_counts); 
    safeFree(d_cell); 
    safeFree(d_off);
    safeDestroy(start);
    safeDestroy(mid);
    safeDestroy(stop);
}

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA blad %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    freeGPU(); exit(EXIT_FAILURE); } } while (0)

// AoS -> SoA: bajt j planszy i trafia pod soa[j * n + i] (scalony odczyt na GPU).
static void toSoA(const uint8_t* aos, uint8_t* soa, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < BOARD_BYTES; j++)
            soa[(size_t)j * n + i] = aos[(size_t)i * BOARD_BYTES + j];
}

// SoA -> AoS: z powrotem plansza po planszy (format używany na CPU i przy zapisie).
static void fromSoA(const uint8_t* soa, uint8_t* aos, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < BOARD_BYTES; j++)
            aos[(size_t)i * BOARD_BYTES + j] = soa[(size_t)j * n + i];
}

// Na hoście: czy plansza (rozpakowana) ma duplikat w wierszu, kolumnie albo kwadracie.
static bool hasDuplicate(const uint8_t* bd) {
    uint16_t rows[9] = {0}, cols[9] = {0}, boxes[9] = {0};
    for (int p = 0; p < CELLS; p++) {
        int d = bd[p]; if (!d) continue;
        int r = p / 9, c = p % 9, b = (r / 3) * 3 + c / 3, bit = 1 << d;
        if ((rows[r] | cols[c] | boxes[b]) & bit) return true;
        rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit;
    }
    return false;
}

void solveGPUBfs(uint8_t* h_boards, int* h_status, int n, GpuTimes* t) {
    size_t bytes = (size_t)n * BOARD_BYTES;
    int T = 128;

    auto p0 = std::chrono::high_resolution_clock::now();   // przygotowanie na CPU

    // origin[i] = i + od razu oznaczamy plansze z duplikatem (status 2)
    std::vector<int> org(n);
    std::vector<int> bad(h_status, h_status + n);     // 2 = zła linia w pliku (z main)
    for (int i = 0; i < n; i++) {
        org[i] = i;
        const uint8_t* src = h_boards + (size_t)i * BOARD_BYTES;
        uint8_t tmp[CELLS];
        for (int p = 0; p < CELLS; p++) tmp[p] = getCell(src, p);
        if (bad[i] == 0 && hasDuplicate(tmp)) bad[i] = 2;
    }
    std::vector<uint8_t> soa((size_t)n * BOARD_BYTES);
    toSoA(h_boards, soa.data(), n);                   // plansze w układzie SoA dla GPU

    t->prep = msSince(p0);

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&mid));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 1. kopiowanie na GPU
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMalloc(&d_boards, bytes));
    CUDA_CHECK(cudaMalloc(&d_status, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cur, (size_t)n * BOARD_BYTES));
    CUDA_CHECK(cudaMalloc(&d_org, n * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_boards, soa.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cur, soa.data(), (size_t)n * BOARD_BYTES, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_org, org.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_status, bad.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->h2d, start, stop));

    // Ile plansz zmieści się w pamięci: każda zajmuje 41 B + origin, a na czas expand
    // potrzebne są naraz dwa poziomy (stary i nowy) oraz counts/cell/offsets.
    size_t freeMem, totalMem;
    CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem));
    size_t perBoard = 2 * (BOARD_BYTES + sizeof(int)) + 3 * sizeof(int);
    long maxKids = (long)(freeMem * MEM_FRACTION / perBoard);
    printf("  BFS: limit %ld plansz (%.0f MB wolnej pamieci)\n", maxKids, freeMem / 1048576.0);

    // 2. BFS (kilka rund) + DFS na dzieciach
    CUDA_CHECK(cudaEventRecord(start));
    int m = n;   
    int round;                                     // ile plansz w bieżącym poziomie
    for (round = 0; round < MAX_ROUNDS && m > 0; round++) {
        CUDA_CHECK(cudaMalloc(&d_counts, m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cell, m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_off, m * sizeof(int)));

        countKernel<<<(m + T - 1) / T, T>>>(d_cur, d_org, m, d_counts, d_cell, d_boards, d_status, n);
        CUDA_CHECK(cudaGetLastError());
        try {
            thrust::exclusive_scan(thrust::device, d_counts, d_counts + m, d_off);   // offsets
        } catch (const std::exception& e) {        // Thrust zgłasza błędy wyjątkiem, nie kodem
            fprintf(stderr, "Thrust blad: %s\n", e.what());
            freeGPU();
            exit(EXIT_FAILURE);
        }

        // ile dzieci razem = ostatni offset + ostatni count
        int lastOff, lastCnt;
        CUDA_CHECK(cudaMemcpy(&lastOff, d_off + m - 1, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&lastCnt, d_counts + m - 1, sizeof(int), cudaMemcpyDeviceToHost));
        int total = lastOff + lastCnt;

        if (total > maxKids) {                       // za dużo -> zostajemy na tym poziomie
            safeFree(d_counts);
            safeFree(d_cell);
            safeFree(d_off);
            break;
        }
        CUDA_CHECK(cudaMalloc(&d_next, (size_t)total * BOARD_BYTES + 1));  // +1: total może być 0
        CUDA_CHECK(cudaMalloc(&d_nextOrg, (size_t)total * sizeof(int) + 1));
        expandKernel<<<(m + T - 1) / T, T>>>(d_cur, d_org, m, d_counts, d_cell, d_off, d_next, d_nextOrg, total);
        CUDA_CHECK(cudaGetLastError());

        safeFree(d_cur); 
        safeFree(d_org); 
        safeFree(d_counts); 
        safeFree(d_cell); 
        safeFree(d_off);

        d_cur = d_next;
        d_next = nullptr;
        d_org = d_nextOrg;
        d_nextOrg = nullptr;
        m = total;
    }

    CUDA_CHECK(cudaEventRecord(mid));                 // koniec BFS, start DFS

    if (m > 0) {
        dfsChildrenKernel<<<(m + T - 1) / T, T>>>(d_cur, d_org, m, d_boards, d_status, n);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->bfs, start, mid));
    CUDA_CHECK(cudaEventElapsedTime(&t->dfs, mid, stop));
    printf("  BFS: %d rund, %d plansz po rozgalezieniu\n", round, m);

    // 3. kopiowanie z GPU
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(soa.data(), d_boards, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status, d_status, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->d2h, start, stop));

    auto p1 = std::chrono::high_resolution_clock::now();
    fromSoA(soa.data(), h_boards, n);                 // wyniki z powrotem plansza po planszy
    t->prep += msSince(p1);

    freeGPU();
}