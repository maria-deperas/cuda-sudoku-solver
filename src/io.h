#pragma once
#include <cstdint>
#include "board.h"

// Wczytuje count plansz z pliku path (jedna plansza = linia 81 cyfr, 0 = puste pole).
// boards: wynik, count * BOARD_BYTES bajtów (spakowane, 4 bity/pole).
// bad: bad[i] = 1, jeśli linia i jest niepoprawna (zła długość albo znak) -> 81 zer
// Zwraca false, gdy nie da się otworzyć pliku albo ma mniej niż count linii.
bool readBoards(const char* path, int count, uint8_t* boards, int* bad);

// Zapisuje plansze w tym samym formacie (81 cyfr + CRLF w linii).
bool writeBoards(const char* path, int count, const uint8_t* boards);