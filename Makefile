NVCC ?= nvcc
ARCH ?= sm_86

CFLAGS = -O2 -std=c++17 -arch=$(ARCH) -Xcompiler -Wall

all: cavity

cavity: src/main.cu
	$(NVCC) $(CFLAGS) -o $@ $<

clean:
	rm -f cavity
	rm -rf out

.PHONY: all clean
