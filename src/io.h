#pragma once
#include <cstdint>

const int CELLS = 81;

// Wczytuje `count` pierwszych plansz z pliku do boards (count*81 cyfr 0-9).
// Zwraca false i wypisuje komunikat przy błędzie.
bool readBoards(const char* path, int count, uint8_t* boards);

// Zapisuje plansze w tym samym formacie (81 cyfr + CRLF w linii).
bool writeBoards(const char* path, int count, const uint8_t* boards);