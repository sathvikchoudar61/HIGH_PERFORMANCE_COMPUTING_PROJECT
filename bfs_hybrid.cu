#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <sys/time.h>
#include <cuda_runtime.h>
#include "graph_gen.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " code=" << err << " \"" << cudaGetErrorString(err) << "\"" << std::endl; \
            MPI_Abort(MPI_COMM_WORLD, 1); \
        } \
    } while (0)

__global__ void expand_frontier_kernel(
    const int* __restrict__ current_frontier, 
    int frontier_size,
    const int* __restrict__ row_ptr, 
    const int* __restrict__ col_ind, 
    int local_start_vertex,
    int* discovered_edges, 
    int* discovered_count, 
    int max_edges) 
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = tid; i < frontier_size; i += stride) {
        int u = current_frontier[i];
        int local_u = u - local_start_vertex;

        int start_edge = row_ptr[local_u];
        int end_edge   = row_ptr[local_u + 1];
        int degree     = end_edge - start_edge;

        if (degree > 0) {
            int offset = atomicAdd(discovered_count, degree);
            if (offset + degree <= max_edges) {
                // Actually, doing a tight loop per thread might diverge if degree is very large,
                // but this represents a baseline GPU offloading strategy.
                for (int j = 0; j < degree; ++j) {
                    discovered_edges[offset + j] = col_ind[start_edge + j];
                }
            }
        }
    }
}

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int scale = 14; 
    int edge_factor = 16;
    if (argc > 1) scale = atoi(argv[1]);
    if (argc > 2) edge_factor = atoi(argv[2]);

    int num_devices = 0;
    cudaGetDeviceCount(&num_devices);
    if (num_devices > 0) {
        cudaSetDevice(rank % num_devices);
    }

    CSRGraph g = distribute_graph(scale, edge_factor, rank, size, MPI_COMM_WORLD);

    int N = g.num_vertices;
    int root = 0;

    std::vector<int> dist_local(g.local_num_vertices, -1);
    if (root >= g.local_start_vertex && root < g.local_start_vertex + g.local_num_vertices) {
        dist_local[root - g.local_start_vertex] = 0;
    }

    std::vector<int> current_frontier;
    if (root >= g.local_start_vertex && root < g.local_start_vertex + g.local_num_vertices) {
        current_frontier.push_back(root);
    }

    // Allocate GPU structures
    int* d_row_ptr = nullptr;
    int* d_col_ind = nullptr;
    int* d_current_frontier = nullptr;
    int* d_discovered_edges = nullptr;
    int* d_discovered_count = nullptr;

    int max_frontier_size = g.local_num_vertices;
    int max_discovered = g.local_num_edges; 

    if (num_devices > 0) {
        CUDA_CHECK(cudaMalloc(&d_row_ptr, (g.local_num_vertices + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_col_ind, g.local_num_edges * sizeof(int)));
        
        CUDA_CHECK(cudaMemcpy(d_row_ptr, g.row_ptr.data(), (g.local_num_vertices + 1) * sizeof(int), cudaMemcpyHostToDevice));
        if (g.local_num_edges > 0) {
            CUDA_CHECK(cudaMemcpy(d_col_ind, g.col_ind.data(), g.local_num_edges * sizeof(int), cudaMemcpyHostToDevice));
        }

        CUDA_CHECK(cudaMalloc(&d_current_frontier, max_frontier_size * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_discovered_edges, max_discovered * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_discovered_count, sizeof(int)));
    }

    int current_level = 0;
    long long total_edges_traversed = 0;
    long long global_total_edges = 0;
    long long total_comm_bytes = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = get_time();

    while (true) {
        int local_frontier_size = current_frontier.size();
        int global_frontier_size = 0;
        MPI_Allreduce(&local_frontier_size, &global_frontier_size, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        if (global_frontier_size == 0) break;

        int discovered_count = 0;
        
        if (num_devices > 0) {
            CUDA_CHECK(cudaMemcpy(d_discovered_count, &discovered_count, sizeof(int), cudaMemcpyHostToDevice));
            
            if (local_frontier_size > 0) {
                CUDA_CHECK(cudaMemcpy(d_current_frontier, current_frontier.data(), local_frontier_size * sizeof(int), cudaMemcpyHostToDevice));

                int threads_per_block = 256;
                int blocks = (local_frontier_size + threads_per_block - 1) / threads_per_block;
                if (blocks > 1024) blocks = 1024;

                expand_frontier_kernel<<<blocks, threads_per_block>>>(
                    d_current_frontier, local_frontier_size,
                    d_row_ptr, d_col_ind, g.local_start_vertex,
                    d_discovered_edges, d_discovered_count, max_discovered
                );
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
            }

            CUDA_CHECK(cudaMemcpy(&discovered_count, d_discovered_count, sizeof(int), cudaMemcpyDeviceToHost));
        } else {
            // CPU fallback simulation
            for(int i=0; i<local_frontier_size; i++) {
                int u = current_frontier[i];
                int local_u = u - g.local_start_vertex;
                int start_edge = g.row_ptr[local_u];
                int end_edge = g.row_ptr[local_u + 1];
                int degree = end_edge - start_edge;
                discovered_count += degree;
            }
        }
        
        if (discovered_count > max_discovered) {
            std::cerr << "Rank " << rank << " Exceeded max_discovered! " << discovered_count << " / " << max_discovered << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        std::vector<int> h_discovered_edges(discovered_count);
        if (num_devices > 0) {
            if (discovered_count > 0) {
                CUDA_CHECK(cudaMemcpy(h_discovered_edges.data(), d_discovered_edges, discovered_count * sizeof(int), cudaMemcpyDeviceToHost));
            }
        } else {
            int offset = 0;
            for(int i=0; i<local_frontier_size; i++) {
                int u = current_frontier[i];
                int local_u = u - g.local_start_vertex;
                int start_edge = g.row_ptr[local_u];
                int end_edge = g.row_ptr[local_u + 1];
                for (int e = start_edge; e < end_edge; ++e) {
                    h_discovered_edges[offset++] = g.col_ind[e];
                }
            }
        }

        // 2. CPU checks sizes and prepares for Send
        std::vector<std::vector<int>> send_buffers(size);

        #pragma omp parallel
        {
            std::vector<std::vector<int>> thread_send_buffers(size);
            
            #pragma omp for schedule(guided)
            for (int i = 0; i < discovered_count; ++i) {
                int v = h_discovered_edges[i];
                int owner = v / g.local_num_vertices;
                thread_send_buffers[owner].push_back(v);
            }

            #pragma omp critical
            {
                for (int p = 0; p < size; ++p) {
                    send_buffers[p].insert(send_buffers[p].end(), 
                                           thread_send_buffers[p].begin(), 
                                           thread_send_buffers[p].end());
                }
            }
        }

        // 3. MPI Alltoall communication
        std::vector<int> send_counts(size, 0), send_displs(size, 0);
        std::vector<int> recv_counts(size, 0), recv_displs(size, 0);

        int total_send = 0;
        for (int i = 0; i < size; ++i) {
            send_counts[i] = send_buffers[i].size();
            send_displs[i] = total_send;
            total_send += send_counts[i];
        }

        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

        int total_recv = 0;
        for (int i = 0; i < size; ++i) {
            recv_displs[i] = total_recv;
            total_recv += recv_counts[i];
        }

        std::vector<int> send_data(total_send);
        for (int i = 0; i < size; ++i) {
            std::copy(send_buffers[i].begin(), send_buffers[i].end(), send_data.begin() + send_displs[i]);
        }

        std::vector<int> recv_data(total_recv);
        MPI_Alltoallv(send_data.data(), send_counts.data(), send_displs.data(), MPI_INT,
                      recv_data.data(), recv_counts.data(), recv_displs.data(), MPI_INT, MPI_COMM_WORLD);

        total_comm_bytes += total_send * sizeof(int);

        // 4. OpenMP applies distance updates and constructs the next local frontier
        std::vector<int> next_frontier;

        // Similarly sequential due to state update logic, or atomic.
        // For performance, doing it sequentially on CPU might be fine for small recv sizes,
        // but let's just do it sequentially.
        for (int i = 0; i < total_recv; ++i) {
            int v = recv_data[i];
            int local_v = v - g.local_start_vertex;
            if (dist_local[local_v] == -1) {
                dist_local[local_v] = current_level + 1;
                next_frontier.push_back(v);
                
                total_edges_traversed += (g.row_ptr[local_v + 1] - g.row_ptr[local_v]);
            }
        }

        current_frontier = std::move(next_frontier);
        current_level++;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end_time = get_time();
    double total_time = end_time - start_time;

    MPI_Reduce(&total_edges_traversed, &global_total_edges, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    
    long long global_comm_bytes = 0;
    MPI_Reduce(&total_comm_bytes, &global_comm_bytes, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "--- Hybrid BFS (MPI+OpenMP+CUDA) ---" << std::endl;
        std::cout << "Graph Scale: " << scale << " (N=" << N << ")" << std::endl;
        std::cout << "Levels: " << current_level << std::endl;
        std::cout << "BFS Time: " << total_time << " s" << std::endl;
        std::cout << "Total Edges Traversed: " << global_total_edges << std::endl;
        std::cout << "TEPS: " << (global_total_edges / total_time) << std::endl;
        std::cout << "Total Volume Sent (Bytes): " << global_comm_bytes << std::endl;
        
        FILE* f = fopen("dist_hybrid.txt", "w");
        if (f) {
            for(int i=0; i<g.local_num_vertices; i++) {
                fprintf(f, "%d\n", dist_local[i]);
            }
            fclose(f);
        }
    }

    if (rank != 0) {
        MPI_Send(dist_local.data(), g.local_num_vertices, MPI_INT, 0, 99, MPI_COMM_WORLD);
    } else {
        FILE* f = fopen("dist_hybrid.txt", "a");
        for(int p=1; p<size; p++) {
            std::vector<int> r(g.local_num_vertices);
            MPI_Recv(r.data(), g.local_num_vertices, MPI_INT, p, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (f) {
                for(int i=0; i<g.local_num_vertices; i++) fprintf(f, "%d\n", r[i]);
            }
        }
        if (f) fclose(f);
    }

    if (num_devices > 0) {
        cudaFree(d_row_ptr);
        cudaFree(d_col_ind);
        cudaFree(d_current_frontier);
        cudaFree(d_discovered_edges);
        cudaFree(d_discovered_count);
    }

    MPI_Finalize();
    return 0;
}
