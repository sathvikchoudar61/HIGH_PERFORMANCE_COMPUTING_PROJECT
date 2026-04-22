#ifndef GRAPH_GEN_H
#define GRAPH_GEN_H

#include <vector>
#include <random>
#include <algorithm>
#include <iostream>
#include <mpi.h>

// CSR Graph structure for local partition
struct CSRGraph {
    int num_vertices; // Total vertices in the whole graph
    int local_num_vertices; // Vertices owned by this rank
    int local_start_vertex; // Starting ID of local vertices
    int local_num_edges; // Number of edges owned by this rank
    
    std::vector<int> row_ptr; // Size: local_num_vertices + 1
    std::vector<int> col_ind; // Size: local_num_edges
};

// Generates an edge-list using simplified R-MAT
void generate_rmat(int scale, int edge_factor, std::vector<std::pair<int, int>>& edges) {
    int N = 1 << scale;
    int M = N * edge_factor;
    edges.reserve(M * 2); // undirected

    double A = 0.57, B = 0.19, C = 0.19, D = 0.05;
    
    std::mt19937 gen(42); // Deterministic seed for testing
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < M; ++i) {
        int u = 0, v = 0;
        double step = 1.0;
        for (int b = 0; b < scale; ++b) {
            double p = dist(gen);
            int bit_u = 0, bit_v = 0;
            if (p < A) {
                // Top-left
            } else if (p < A + B) {
                // Top-right
                bit_v = 1;
            } else if (p < A + B + C) {
                // Bottom-left
                bit_u = 1;
            } else {
                // Bottom-right
                bit_u = 1;
                bit_v = 1;
            }
            u = (u << 1) | bit_u;
            v = (v << 1) | bit_v;
        }
        if (u != v) {
            edges.push_back({u, v});
            edges.push_back({v, u}); // Undirected
        }
    }
}

// Generates, partitions and distributes graph
CSRGraph distribute_graph(int scale, int edge_factor, int rank, int size, MPI_Comm comm) {
    int N = 1 << scale;
    int local_N = N / size;
    int remainder = N % size;

    // We assume N is divisible by size for simplicity
    if (remainder != 0) {
        if (rank == 0) std::cerr << "Number of vertices N must be divisible by MPI size!" << std::endl;
        MPI_Abort(comm, 1);
    }

    int local_start = rank * local_N;

    std::vector<int> sendcounts(size, 0);
    std::vector<int> displs(size, 0);
    
    std::vector<int> counts_recv(size, 0); // Need to broadcast or send edges
    
    // For simplicity, Rank 0 generates the graph, then sends edges to each rank.
    std::vector<std::vector<int>> all_edges(size); // For each rank, an array of destination nodes
    std::vector<int> row_counts; // Global row counts
    
    if (rank == 0) {
        std::vector<std::pair<int, int>> edges;
        generate_rmat(scale, edge_factor, edges);
        
        // Remove duplicates and self-loops
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

        // Fill all_edges and find row counts
        row_counts.assign(N, 0);
        for (auto e : edges) {
            int u = e.first;
            int v = e.second;
            int owner = u / local_N;
            all_edges[owner].push_back(v);
            row_counts[u]++;
        }
    }

    // Rank 0 needs to tell each rank how many edges it will receive
    int local_num_edges = 0;
    if (rank == 0) {
        for (int i = 0; i < size; ++i) {
            int sz = all_edges[i].size();
            if (i == 0) local_num_edges = sz;
            else MPI_Send(&sz, 1, MPI_INT, i, 0, comm);
        }
    } else {
        MPI_Recv(&local_num_edges, 1, MPI_INT, 0, 0, comm, MPI_STATUS_IGNORE);
    }

    CSRGraph g;
    g.num_vertices = N;
    g.local_num_vertices = local_N;
    g.local_start_vertex = local_start;
    g.local_num_edges = local_num_edges;
    g.row_ptr.resize(local_N + 1, 0);
    g.col_ind.resize(local_num_edges, 0);

    // Send the actual col_ind arrays
    if (rank == 0) {
        for (int i = 1; i < size; ++i) {
            MPI_Send(all_edges[i].data(), all_edges[i].size(), MPI_INT, i, 1, comm);
        }
        g.col_ind = all_edges[0];
    } else {
        MPI_Recv(g.col_ind.data(), local_num_edges, MPI_INT, 0, 1, comm, MPI_STATUS_IGNORE);
    }

    // Now send the row counts to establish row_ptr
    std::vector<int> local_row_counts(local_N, 0);
    if (rank == 0) {
        for (int i = 1; i < size; ++i) {
            MPI_Send(row_counts.data() + i * local_N, local_N, MPI_INT, i, 2, comm);
        }
        for (int i = 0; i < local_N; ++i) {
            local_row_counts[i] = row_counts[i];
        }
    } else {
        MPI_Recv(local_row_counts.data(), local_N, MPI_INT, 0, 2, comm, MPI_STATUS_IGNORE);
    }

    // Build row_ptr
    g.row_ptr[0] = 0;
    for (int i = 0; i < local_N; ++i) {
        g.row_ptr[i+1] = g.row_ptr[i] + local_row_counts[i];
    }

    // Verify row_ptr logic
    if (g.row_ptr[local_N] != local_num_edges) {
        std::cerr << "Error building row_ptr on rank " << rank << std::endl;
        MPI_Abort(comm, 1);
    }

    return g;
}

#endif
