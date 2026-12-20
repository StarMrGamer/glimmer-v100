CUDA_IMAGE ?= nvidia/cuda:13.0.2-devel-ubuntu24.04
DOCKER_RUN = docker run --rm --user $$(id -u):$$(id -g) -e HOME=/tmp \
             -v $(CURDIR):/work -w /work $(CUDA_IMAGE)

NVCC   := $(DOCKER_RUN) nvcc
ARCH   := -gencode arch=compute_75,code=sm_75

NVCCFLAGS := -O3 -std=c++17 $(ARCH) -lineinfo \
             -Xptxas=-v -Xptxas=--warn-on-spills
LINKFLAGS := $(ARCH) -cudart=static

OBJ  := build/main.o build/kernels.o build/tokenizer.o
BIN  := build/engine

all: $(BIN)

$(BIN): $(OBJ)
	$(NVCC) $(LINKFLAGS) $(OBJ) -o $@

build/%.o: src/%.cpp | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/%.o: src/%.cu | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build:
	mkdir -p build

clean:
	rm -rf build
