# Parallel BFS Performance & Visualization

This repository contains a high-performance, distributed implementation of Breadth-First Search (BFS) alongside an interactive PyQt5 visualization dashboard. The project evaluates and compares two approaches to distributed graph processing: a CPU-based baseline and a GPU-accelerated hybrid implementation. 

## Features

- **CPU Baseline (`bfs_baseline.cpp`)**: A distributed BFS implementation using **MPI** for inter-node communication and **OpenMP** for parallelizing local frontier expansion across CPU cores.
- **Hybrid GPU Implementation (`bfs_hybrid.cu`)**: An accelerated implementation leveraging **CUDA** to offload frontier expansion to the GPU, while still utilizing **MPI** and **OpenMP** for distributed coordination.
- **Graph Generation (`graph_gen.h`)**: Parallel generation of synthetic graphs in CSR (Compressed Sparse Row) format directly distributed across MPI ranks to scale to large problem sizes without memory bottlenecks.
- **Desktop Dashboard (`bfs_gui.py`)**: A comprehensive PyQt5 interactive GUI to visualize performance differences (Time, TEPS), demonstrate workload distribution (CPU vs GPU), and simulate MPI cluster topology.

## Repository Contents

- `bfs_baseline.cpp` - Source code for CPU (MPI + OpenMP) BFS.
- `bfs_hybrid.cu` - Source code for Hybrid (MPI + OpenMP + CUDA) BFS.
- `graph_gen.h` - Header defining the distributed CSR Graph generator.
- `Makefile` - Build instructions for compiling the executables.
- `bfs_gui.py` - Python script for the interactive PyQt5 visualization dashboard.
- `run_gui.bat` - Windows batch script to install dependencies and launch the GUI.
- `results.txt` - Sample output logs showcasing benchmark metrics (BFS Time, TEPS, Comm Volume).
- `dist_base.txt`, `dist_hybrid.txt` - Distance arrays generated post-traversal for correctness verification.

## Requirements

### For the C++/CUDA code:
- **MPI Compiler**: `mpicxx` (e.g., OpenMPI or MPICH)
- **CUDA Toolkit**: `nvcc` compiler (supporting your GPU architecture)
- **OpenMP**: Enabled in GCC/Clang via `-fopenmp`

### For the Python GUI:
- Python 3.x
- `PyQt5`, `matplotlib`, `networkx`

## Building the Code

To build both the baseline and hybrid executables, simply run:
```bash
make
```
This will produce two executables: `bfs_baseline` and `bfs_hybrid`.

*Note: You may need to tweak the `NVCCFLAGS` in the `Makefile` (e.g., `-arch=sm_50`) to match your specific NVIDIA GPU architecture.*

## Running the BFS Executables

Run the distributed executables using `mpirun`. The programs accept optional arguments for the graph size (`scale`) and density (`edge_factor`). The number of vertices is calculated as $2^{\text{scale}}$.

```bash
# Default parameters (Scale=14, Edge Factor=16)
mpirun -np 4 ./bfs_baseline

# Custom parameters
mpirun -np 4 ./bfs_hybrid <SCALE> <EDGE_FACTOR>
```

Performance metrics (Time, TEPS) and the total volume of data sent across the network will be printed to the standard output.

## Running the Visualization Dashboard

On Windows, you can easily launch the visualization dashboard using the provided batch script, which will automatically install missing dependencies:

```cmd
run_gui.bat
```

Alternatively, you can manually install the required libraries and run it:
```bash
pip install PyQt5 matplotlib networkx
python bfs_gui.py
```

## Performance Metrics

The code calculates the following to measure performance:
- **BFS Time**: Total elapsed time for the traversal loop.
- **TEPS (Traversed Edges Per Second)**: A standard Graph500 metric. Higher is better.
- **Total Volume Sent**: Bytes transferred over the network via MPI.
