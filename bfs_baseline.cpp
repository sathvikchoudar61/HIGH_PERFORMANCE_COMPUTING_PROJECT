#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <sys/time.h>
#include "graph_gen.h"

double get_time() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int scale = 14; 
    int edge_factor = 16;
    if (argc > 1) scale = atoi(argv[1]);
    if (argc > 2) edge_factor = atoi(argv[2]);

    CSRGraph g = distribute_graph(scale, edge_factor, rank, size, MPI_COMM_WORLD);

    int N = g.num_vertices;
    int root = 0; // BFS starting from node 0

    // Distances
    std::vector<int> dist_local(g.local_num_vertices, -1);
    if (root >= g.local_start_vertex && root < g.local_start_vertex + g.local_num_vertices) {
        dist_local[root - g.local_start_vertex] = 0;
    }

    std::vector<int> current_frontier;
    if (root >= g.local_start_vertex && root < g.local_start_vertex + g.local_num_vertices) {
        current_frontier.push_back(root);
    }

    int current_level = 0;
    long long total_edges_traversed = 0;
    long long global_total_edges = 0;
    long long total_comm_bytes = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = get_time();

    while (true) {
        // Global termination check
        int local_frontier_size = current_frontier.size();
        int global_frontier_size = 0;
        MPI_Allreduce(&local_frontier_size, &global_frontier_size, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        if (global_frontier_size == 0) break;

        // OpenMP + CPU expansion
        std::vector<std::vector<int>> send_buffers(size);

        // We can parallelize processing local frontier using OpenMP
        #pragma omp parallel
        {
            std::vector<std::vector<int>> thread_send_buffers(size);
            
            #pragma omp for schedule(guided)
            for (int i = 0; i < local_frontier_size; ++i) {
                int u = current_frontier[i];
                int local_u = u - g.local_start_vertex;
                
                int start_edge = g.row_ptr[local_u];
                int end_edge = g.row_ptr[local_u + 1];

                for (int e = start_edge; e < end_edge; ++e) {
                    int v = g.col_ind[e];
                    int owner = v / g.local_num_vertices;
                    thread_send_buffers[owner].push_back(v);
                }
            }

            // Merge back to global thread
            #pragma omp critical
            {
                for (int p = 0; p < size; ++p) {
                    send_buffers[p].insert(send_buffers[p].end(), 
                                           thread_send_buffers[p].begin(), 
                                           thread_send_buffers[p].end());
                }
            }
        }

        // Prepare for Alltoallv
        std::vector<int> send_counts(size, 0);
        std::vector<int> send_displs(size, 0);
        std::vector<int> recv_counts(size, 0);
        std::vector<int> recv_displs(size, 0);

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

        // Update distances and build next frontier
        std::vector<int> next_frontier;

        // Process sequentially on receiver to avoid race condition on dist_local array 
        // (alternatively could use atomics, but typically received per-level is fast enough)
        for (int i = 0; i < total_recv; ++i) {
            int v = recv_data[i];
            int local_v = v - g.local_start_vertex;
            if (dist_local[local_v] == -1) {
                dist_local[local_v] = current_level + 1;
                next_frontier.push_back(v);
                
                // Track TEPS contribution (all outgoing edges of v)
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
        std::cout << "--- Baseline BFS (CPU MPI+OpenMP) ---" << std::endl;
        std::cout << "Graph Scale: " << scale << " (N=" << N << ")" << std::endl;
        std::cout << "Levels: " << current_level << std::endl;
        std::cout << "BFS Time: " << total_time << " s" << std::endl;
        std::cout << "Total Edges Traversed: " << global_total_edges << std::endl;
        std::cout << "TEPS: " << (global_total_edges / total_time) << std::endl;
        std::cout << "Total Volume Sent (Bytes): " << global_comm_bytes << std::endl;
        
        // Write distances out (or part of) for verification
        FILE* f = fopen("dist_base.txt", "w");
        if (f) {
            // Rank 0 part
            for(int i=0; i<g.local_num_vertices; i++) {
                fprintf(f, "%d\n", dist_local[i]);
            }
            fclose(f);
        }
    }
    
    if (rank != 0) { // Send dist_local to rank 0 for checking
        MPI_Send(dist_local.data(), g.local_num_vertices, MPI_INT, 0, 99, MPI_COMM_WORLD);
    } else {
        FILE* f = fopen("dist_base.txt", "a");
        for(int p=1; p<size; p++) {
            std::vector<int> r(g.local_num_vertices);
            MPI_Recv(r.data(), g.local_num_vertices, MPI_INT, p, 99, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (f) {
                for(int i=0; i<g.local_num_vertices; i++) fprintf(f, "%d\n", r[i]);
            }
        }
        if (f) fclose(f);
    }

    MPI_Finalize();
    return 0;
}
