NVCC      = nvcc
ARCH      = -arch=sm_75          # Tesla T4 na gpunode3
NVCCFLAGS = $(ARCH) -O2 -std=c++17 -Xcompiler -Wall,-Wextra

TARGET = sudoku
SRCS   = $(wildcard src/*.cu)
OBJS   = $(SRCS:src/%.cu=build/%.o)

$(TARGET): $(OBJS)
	$(NVCC) $(ARCH) $(OBJS) -o $(TARGET)

# każdy plik osobno; zmiana nagłówka przebudowuje wszystko (prosto i bezpiecznie)
build/%.o: src/%.cu $(wildcard src/*.h src/*.cuh) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf $(TARGET) build

.PHONY: clean