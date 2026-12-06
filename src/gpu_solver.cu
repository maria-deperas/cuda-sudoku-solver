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

#define MEM_FRACTION 0.006 // jaką część wolnej pamięci GPU może zająć BFS
#define MAX_ROUNDS 81

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA blad %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    freeGPU(); exit(EXIT_FAILURE); } } while (0)

static uint8_t* d_boards = nullptr; // plansze w SoA, kernele wpisują tu rozwiązania
static int* d_status = nullptr; // 0 = jeszcze bez rozwiązania, 1 = rozwiązana, 2 = niepoprawna

// Bufory BFS jako static, żeby freeGPU() mogło je zwolnić przy błędzie
static uint8_t* d_cur = nullptr;    // plansze w bieżącej rundzie
static uint8_t* d_next = nullptr;   // plansze w następnej rundzie (dzieci)
static int* d_org = nullptr;        // z której planszy wejściowej pochodzi plansza z d_cur
static int* d_nextOrg = nullptr;    // z której planszy wejściowej pochodzi plansza z d_next
static int* d_counts = nullptr;     // ile dzieci ma plansza
static int* d_cell = nullptr;       // które pole rozgałęziamy
static int* d_off = nullptr;        // gdzie w d_next zaczynają się jej dzieci

// zdarzenia CUDA do mierzenia czasu na GPU
// static -> freeGPU usunie je przy błędzie
static cudaEvent_t start = nullptr, mid = nullptr, stop = nullptr;

// usuwa zdarzenie (jeśli istnieje) i ustawia nullptr, żeby nie usunąć go drugi raz
static void safeDestroy(cudaEvent_t& e) {
    if (e) cudaEventDestroy(e);
    e = nullptr;
}

// czas w ms między dwoma punktami pomiaru na CPU
static float msSince(std::chrono::high_resolution_clock::time_point a) {
    return std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - a).count();
}

// zwalnia pamięć GPU i zeruje wskaźnik, żeby nie zwolnić go drugi raz
template <typename T> // dla każdego typu wskaźnika
static void safeFree(T*& p) { // zerujemy oryginalny wskaźnik
    cudaFree(p); // cudaFree(nullptr) nic nie robi
    p = nullptr;
}

static void freeGPU() {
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

// AoS -> SoA
// bajt j planszy i trafia pod soa[j * n + i] -> wątki warpa czytają sąsiednie bajty
static void toSoA(const uint8_t* aos, uint8_t* soa, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < BOARD_BYTES; j++)
            soa[(size_t)j * n + i] = aos[(size_t)i * BOARD_BYTES + j];
}

// SoA -> AoS
static void fromSoA(const uint8_t* soa, uint8_t* aos, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < BOARD_BYTES; j++)
            aos[(size_t)i * BOARD_BYTES + j] = soa[(size_t)j * n + i];
}

// Na hoście: czy rozpakowana plansza ma duplikat w wierszu, kolumnie albo kwadracie.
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

void solveGPU(uint8_t* h_boards, int* h_status, int n, GpuTimes* t) {
    size_t bytes = (size_t)n * BOARD_BYTES;
    int T = 128; // liczba wątków w bloku

    auto p0 = std::chrono::high_resolution_clock::now(); // przygotowanie na CPU

    // origin[i] = i + od razu oznaczamy plansze z duplikatem
    std::vector<int> org(n);
    std::vector<int> bad(h_status, h_status + n); // kopia statusów z main, 2 = zduplikowana cyfra
    for (int i = 0; i < n; i++) {
        org[i] = i; // na początku plansza i pochodzi od i
        const uint8_t* src = h_boards + (size_t)i * BOARD_BYTES;
        uint8_t tmp[CELLS];
        for (int p = 0; p < CELLS; p++) tmp[p] = getCell(src, p);
        if (bad[i] == 0 && hasDuplicate(tmp)) bad[i] = 2;
    }
    std::vector<uint8_t> soa((size_t)n * BOARD_BYTES);
    toSoA(h_boards, soa.data(), n); // przestawienie na układ SoA dla GPU

    t->prep = msSince(p0);

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&mid));
    CUDA_CHECK(cudaEventCreate(&stop));

    // kopiowanie na GPU
    // rezerwacja pamięci na GPU
    CUDA_CHECK(cudaMalloc(&d_boards, bytes)); // wyniki
    CUDA_CHECK(cudaMalloc(&d_status, n * sizeof(int))); // statusy
    CUDA_CHECK(cudaMalloc(&d_cur, bytes)); // plansze wejściowe
    CUDA_CHECK(cudaMalloc(&d_org, n * sizeof(int)));

    CUDA_CHECK(cudaEventRecord(start));

    // kopiowanie RAM -> GPU
    CUDA_CHECK(cudaMemcpy(d_boards, soa.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cur, d_boards, bytes, cudaMemcpyDeviceToDevice)); // unikamy podwójnego przesyłania RAM -> GPU
    CUDA_CHECK(cudaMemcpy(d_org, org.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_status, bad.data(), n * sizeof(int), cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->h2d, start, stop));
 
    // Jedna plansza w trakcie expand: stary + nowy poziom (41 B + origin) + counts/cell/off = 102 B.
    size_t freeMem, totalMem;
    CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem)); // ile wolnej pamięci
    size_t perBoard = 2 * (BOARD_BYTES + sizeof(int)) + 3 * sizeof(int); // ile zajmuje jedna plansza
    long maxKids = (long)(freeMem * MEM_FRACTION / perBoard); // ile plansz zmieści się w MEM_FRACTION -> kiedy zaczynamy DFS

    // BFS + DFS na dzieciach
    CUDA_CHECK(cudaEventRecord(start));
    int m = n; // aktualna liczba plansz na froncie
    int round; // numer rundy BFS
    for (round = 0; round < MAX_ROUNDS && m > 0; round++) {
        CUDA_CHECK(cudaMalloc(&d_counts, m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cell, m * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_off, m * sizeof(int)));

        // uzupełnia pola z jednym kandydatem, pola bez kandydatów -> sprzeczność, pełna plansza -> rozwiązanie, 
        // wpp wybiera pole z najmniejszą liczbą kandydatów
        countKernel<<<(m + T - 1) / T, T>>>(d_cur, d_org, m, d_counts, d_cell, d_boards, d_status, n);
        CUDA_CHECK(cudaGetLastError());
        try {
            thrust::exclusive_scan(thrust::device, d_counts, d_counts + m, d_off); // offset - suma prefiksowa
        } catch (const std::exception& e) {
            fprintf(stderr, "Thrust blad: %s\n", e.what());
            freeGPU();
            exit(EXIT_FAILURE);
        }

        // ile dzieci razem
        int lastOff, lastCnt;
        CUDA_CHECK(cudaMemcpy(&lastOff, d_off + m - 1, sizeof(int), cudaMemcpyDeviceToHost)); // ile dzieci mają wszystkie plansze przed ostatnią,
        CUDA_CHECK(cudaMemcpy(&lastCnt, d_counts + m - 1, sizeof(int), cudaMemcpyDeviceToHost)); // ile dzieci ma sama ostatnia
        int total = lastOff + lastCnt;

        if (total > maxKids) { // limit osiągnięty, nie rozgałęziamy dalej
            safeFree(d_counts);
            safeFree(d_cell);
            safeFree(d_off);
            break;
        }

        // +1 -> total może być 0 (wszystko rozwiązane / ślepe uliczki)
        CUDA_CHECK(cudaMalloc(&d_next, (size_t)total * BOARD_BYTES + 1));
        CUDA_CHECK(cudaMalloc(&d_nextOrg, (size_t)total * sizeof(int) + 1));

        // rodzic i tworzy counts[i] kopii siebie z różnymi cyframi w polu cell[i]
        // zapisuje je w d_next od miejsca off[i]
        expandKernel<<<(m + T - 1) / T, T>>>(d_cur, d_org, m, d_counts, d_cell, d_off, d_next, d_nextOrg, total);
        CUDA_CHECK(cudaGetLastError());

        // zwalniamy stary front i bufory pomocnicze
        safeFree(d_cur); 
        safeFree(d_org); 
        safeFree(d_counts); 
        safeFree(d_cell); 
        safeFree(d_off);

        // zamiana poziomów
        d_cur = d_next;
        d_next = nullptr;
        d_org = d_nextOrg;
        d_nextOrg = nullptr;
        m = total;
    }

    CUDA_CHECK(cudaEventRecord(mid)); // koniec BFS, początek DFS

    // DFS tylko gdy BFS się zatrzymał, a front nie jest pusty (limit pamięci albo rund)
    if (m > 0) {
        // wątek na planszę frontu, każdy przeszukuje swoją planszę w głąb do końca
        // znalezione rozwiązanie -> atomicCAS na statusie planszy wejściowej i zapis wyniku
        dfsChildrenKernel<<<(m + T - 1) / T, T>>>(d_cur, d_org, m, d_boards, d_status, n);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->bfs, start, mid));
    CUDA_CHECK(cudaEventElapsedTime(&t->dfs, mid, stop));
    t->rounds = round;

    // kopiowanie z GPU
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(soa.data(), d_boards, bytes, cudaMemcpyDeviceToHost)); // wyniki w SoA
    CUDA_CHECK(cudaMemcpy(h_status, d_status, n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&t->d2h, start, stop));

    auto p1 = std::chrono::high_resolution_clock::now();
    fromSoA(soa.data(), h_boards, n);// SoA na planszę po planszy do h_boards
    t->prep += msSince(p1);

    freeGPU();
}