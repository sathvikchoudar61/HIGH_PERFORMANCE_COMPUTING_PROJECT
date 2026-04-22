CC=mpicxx
NVCC=nvcc
CFLAGS=-O3 -fopenmp -std=c++14
NVCCFLAGS=-O3 -arch=sm_50 -std=c++14 -Xcompiler -fopenmp

# Optional path for MPI includes if nvcc needs it explicitly
MPI_FLAGS=$(shell mpicxx --showme:compile 2>/dev/null || echo "")
MPI_LIBS=$(shell mpicxx --showme:link 2>/dev/null || echo "-lmpi")

all: bfs_baseline bfs_hybrid

bfs_baseline: bfs_baseline.cpp graph_gen.h
	$(CC) $(CFLAGS) bfs_baseline.cpp -o bfs_baseline

bfs_hybrid: bfs_hybrid.cu graph_gen.h
	$(NVCC) $(NVCCFLAGS) $(MPI_FLAGS) bfs_hybrid.cu -o bfs_hybrid $(MPI_LIBS)

clean:
	rm -f bfs_baseline bfs_hybrid
