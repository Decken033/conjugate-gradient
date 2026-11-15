#pragma once
#include "mpi/mpi_partition.hpp"
#include <string>
#include <vector>

namespace cg {
struct RankPartitionStats {
    std::vector<std::size_t> rows, nnz, work, send_elements, recv_elements, cross_entries;
    double row_imbalance=0.0, work_imbalance=0.0;
};
struct GraphRankOrdering {
    // new index -> original index. Each rank's new indices are contiguous.
    std::vector<std::size_t> new_to_old, offsets;
    RankPartitionStats baseline, graph;
    std::string backend;
    double build_seconds=0.0, partition_seconds=0.0;
    double balance_target=1.05;
    int seed=42;
    long long objective=0;
};

// Root-side, one-time structural graph partitioning for TWO MPI ranks.
// Vertex constraints: row count and max(1, CSR row nnz). Objective: communication
// volume (not coefficient strength, which is appropriate for SGS blocks).
// Does not change A or require A to have sorted/unique CSR columns.
GraphRankOrdering make_graph_rank_ordering(const CSRMatrix& A);
RankPartitionStats rank_partition_stats(const CSRMatrix& A,
    const std::vector<int>& owners, int ranks=2);
std::vector<int> contiguous_rank_owners(std::size_t n, int ranks=2);
CSRMatrix symmetric_permute(const CSRMatrix& A,
    const std::vector<std::size_t>& new_to_old);
std::vector<double> permute_vector(const std::vector<double>& original,
    const std::vector<std::size_t>& new_to_old);
std::vector<double> restore_vector(const std::vector<double>& reordered,
    const std::vector<std::size_t>& new_to_old);

// Collective. Root supplies A and offsets; all other ranks supply empty inputs.
// Unlike partition_matrix(), this accepts unequal contiguous row counts in the
// NEW numbering. The original partitioner and the iterative solver are unchanged.
MPIPartitionedMatrix partition_matrix_with_offsets(const CSRMatrix& A,
    const std::vector<std::size_t>& root_offsets,
    MPI_Comm comm=MPI_COMM_WORLD);
} // namespace cg
