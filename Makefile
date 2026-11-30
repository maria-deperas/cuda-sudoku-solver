NVCC      = nvcc
ARCH      = -arch=sm_75          # Tesla T4 na gpunode3
NVCCFLAGS = $(ARCH) -O2 -std=c++17 -Xcompiler -Wall,-Wextra

TARGET = sudoku
SRCS   = $(wildcard src/*.cu src/*.cpp)

$(TARGET): $(SRCS) $(wildcard src/*.h)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)

.PHONY: clean