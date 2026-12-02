#include "gpu_solver.h"
#include "board.h"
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

// zwraca numer kwadratu 3x3, w którym leży pole z wiersza r i kolumny c
__device__ int boxOfD(int r, int c) { return (r / 3) * 3 + c / 3; }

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

// DFS na planszy-dziecku (spakowanej, SoA). Pierwsze dziecko, które znajdzie rozwiązanie,
// zapisuje je do spakowanej planszy wejściowej origin[k].
__global__ void dfsChildrenKernel(const uint8_t* kids, const int* origin, int m,
                                  uint8_t* boards, int* status, int nIn) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= m) return;
    int o = origin[k];
    if (status[o] != 0) return; // rozwiązana albo niepoprawna

    uint8_t board[CELLS];
    unpackSoA(kids, m, k, board);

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
            return;
        }
        rows[r] |= bit;
        cols[c] |= bit;
        boxes[b] |= bit;
    }

    // iteracyjny DFS: depth = które puste pole wypełniamy,
    //    board[pos] = ostatnio próbowana cyfra (0 = żadna)
    int depth = 0;
    unsigned int iter = 0;
    
    while (depth >= 0 && depth < nEmpty) {
        // co 256 kroków: czy inne dziecko już rozwiązało tę planszę?
        if ((++iter & 255) == 0 && *(volatile int*)&status[o] != 0) return;

        int pos = empties[depth];
        // ... reszta bez zmian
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

    if (depth == nEmpty) {                          // zapis tylko przez pierwsze dziecko
        if (atomicCAS(&status[o], 0, 1) == 0) packSoA(boards, nIn, o, board);
    }
}

// Dla planszy b (41 B, spakowanej, SoA) znajduje puste pole z najmniejszą liczbą kandydatów.
// counts[b] = liczba kandydatów (0 = ślepa uliczka; plansza pełna -> counts=1, cell=-1), cell[b] = to pole.
__global__ void countKernel(const uint8_t* boards, const int* origin, int n,
                            int* counts, int* cell, uint8_t* out, int* status, int nIn) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    int o = origin[b];
    if (status[o] != 0) { counts[b] = 0; return; }   // już rozwiązana / niepoprawna -> odpada
    uint8_t bd[CELLS];
    unpackSoA(boards, n, b, bd);

    uint16_t rows[9] = {0}, cols[9] = {0}, boxes[9] = {0};
    for (int pos = 0; pos < CELLS; pos++) {
        int d = bd[pos];
        if (d == 0) continue; // puste pole pomijamy
        int r = pos / 9, c = pos % 9, b3 = boxOfD(r, c);
        rows[r] |= 1u << d;
        cols[c] |= 1u << d;
        boxes[b3] |= 1u << d;
    }
    int best = 10, bestCell = -1;
    for (int pos = 0; pos < CELLS; pos++) {
        if (bd[pos] == 0) {
            int r = pos / 9, c = pos % 9, b3 = boxOfD(r, c);
            int cand = ~(rows[r] | cols[c] | boxes[b3]) & 0x3FE;
            int ile = 0;
            for (int d = 1; d <= 9; d++)
                if (cand & (1u << d)) ile++;
            if (ile < best) { 
                best = ile; 
                bestCell = pos;
            }
        }
    }
    if (bestCell == -1) {                              // pełna -> rozwiązanie, odpada z frontu
        if (atomicCAS(&status[o], 0, 1) == 0) packSoA(out, nIn, o, bd);
        counts[b] = 0;
        cell[b] = -1;
    } else {
        counts[b] = best;
        cell[b] = bestCell;
    }
}

// Tworzy dzieci planszy b: kopie z wpisaną kolejną wolną cyfrą w polu cell[b].
// Dzieci trafiają na pozycje offsets[b], offsets[b]+1, ... w out; outOrigin = origin rodzica.
__global__ void expandKernel(const uint8_t* in, const int* inOrigin, int n,
                             const int* counts, const int* cell, const int* offsets,
                             uint8_t* out, int* outOrigin, int total) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n || counts[b] == 0) return;
    int pos = cell[b];
    int k = offsets[b];

    uint8_t bd[CELLS];
    unpackSoA(in, n, b, bd);

    int r = pos / 9, c = pos % 9;
    int r0 = (r / 3) * 3, c0 = (c / 3) * 3;         // lewy górny róg kwadratu
    uint16_t used = 0;

    for (int i = 0; i < 9; i++) {
        used |= 1u << bd[r * 9 + i];                          // i-te pole w wierszu
        used |= 1u << bd[i * 9 + c];                          // i-te pole w kolumnie
        used |= 1u << bd[(r0 + i / 3) * 9 + (c0 + i % 3)];   // i-te pole w kwadracie
    }

    uint16_t cand = ~used & 0x3FE;
    for (int d = 1; d <= 9; d++) {
        if (cand & (1u << d)) {
            bd[pos] = d;                               // dziecko = rodzic + cyfra d w polu pos
            packSoA(out, total, k, bd);
            outOrigin[k] = inOrigin[b];
            k++;
        }
    }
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