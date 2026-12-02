#pragma once
#include <cstdint>
#include "board.h"

// Wczytuje `count` pierwszych plansz z pliku. Zła linia (długość, znaki) nie przerywa
// wczytywania: plansza zostaje pusta, a bad[b] = 1. Zwraca false tylko przy błędzie pliku
// albo gdy plik ma mniej niż count linii.
bool readBoards(const char* path, int count, uint8_t* boards, int* bad);

// Zapisuje plansze w tym samym formacie (81 cyfr + CRLF w linii).
bool writeBoards(const char* path, int count, const uint8_t* boards);